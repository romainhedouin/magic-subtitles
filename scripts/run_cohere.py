#!/usr/bin/env python3
"""Third transcript from Cohere Transcribe (03-2026) via MLX -- independent of
BOTH Whisper and Canary.

    run_cohere.py <audio.wav> <out.srt> <lang> [target-seconds]

Cohere Transcribe is a 2B Conformer encoder-decoder from a third vendor,
trained on its own data, so its errors correlate with neither Whisper's nor
Canary's. It replaced Qwen3-ASR-1.7B in this slot because it scores better on
every European language the Open ASR Leaderboard tests (French WER 4.03 vs
5.63, Nov 2026 snapshot). It only covers 14 languages, though: for any other
dub language, run `run_qwen3.py` instead and label that source QWN.

Three things this script exists to get right:

1. **Same windowing as `run_canary.py` / `run_qwen3.py`.** Short (~8s),
   silence-aligned windows whose timecodes come from the real cut points.
   Cue boundaries are window boundaries, NOT speech boundaries: this file is a
   *wording* source, never a timing source.

2. **It transcribes non-speech.** Cohere's own model card warns the model is
   eager to turn floor noise into words and recommends a VAD gate, so every
   window is checked with Silero first and a window with no detected speech is
   skipped outright. Windows WITH speech are transcribed whole, not cut down to
   Silero's runs -- trimming at VAD edges clips word onsets. A line Silero
   misses entirely comes out as nothing here: a disagreement with the draft,
   so it still gets flagged, which is the safe direction to fail in.

3. **There is no repetition penalty.** mlx-audio decodes Cohere greedily, so
   `max_tokens` is the only bound on a decoder loop. An 8s window holds far
   fewer than MAX_TOKENS tokens of speech; a window that hits the cap is a
   loop, and is reported as one.

The model has no language detection -- it needs the language tag up front.

Resume-safe: the cut plan is written to <out-dir>/cohere_ck/cuts.txt once and
reused, and each window's text is checkpointed to <out-dir>/cohere_ck/NNNN.txt.

The model repo is gated: accept the terms at
https://huggingface.co/CohereLabs/cohere-transcribe-03-2026 and log in
(`hf auth login`) before the first run.
"""
import os
import re
import subprocess
import sys
import time

import numpy as np

DEFAULT_TARGET = 8.0
MODEL = 'CohereLabs/cohere-transcribe-03-2026'
SR = 16000
MAX_TOKENS = 220           # see docstring -- do not raise without a reason


def ts(sec):
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f'{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}'


def duration(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                          '-of', 'csv=p=0', path], capture_output=True, text=True)
    return float(out.stdout.strip())


def silences(path, noise='-40dB', mind='0.4'):
    r = subprocess.run(
        ['ffmpeg', '-hide_banner', '-i', path, '-af',
         f'silencedetect=noise={noise}:d={mind}', '-f', 'null', '-'],
        capture_output=True, text=True)
    return [float(m) for m in re.findall(r'silence_start:\s*([0-9.]+)', r.stderr)]


def plan_cuts(dur, sil, target):
    """Same planner as chunk_audio.py / run_canary.py / run_qwen3.py."""
    cuts = [0.0]
    while cuts[-1] + target < dur - target / 5:
        want = cuts[-1] + target
        window = target / 6
        cand = [s for s in sil if abs(s - want) < window and s > cuts[-1] + target / 2]
        cuts.append(min(cand, key=lambda s: abs(s - want)) if cand else want)
    cuts.append(dur)
    return cuts


def read_window(path, start, length):
    """Mono 16 kHz float32 samples for one window, straight from ffmpeg."""
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(start), '-t', str(length),
                          '-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    audio, out_srt, lang = sys.argv[1], sys.argv[2], sys.argv[3]
    target = float(sys.argv[4]) if len(sys.argv) > 4 else DEFAULT_TARGET

    from mlx_audio.stt.models.cohere_asr.vad import get_backend
    from mlx_audio.stt.utils import load_model
    model = load_model(MODEL)
    if lang not in model.config.supported_languages:
        sys.exit(f'Cohere Transcribe does not support {lang!r} '
                 f'(supports: {", ".join(sorted(model.config.supported_languages))}). '
                 'Use run_qwen3.py for this dub and label it QWN.')
    vad = get_backend(True)

    ck = os.path.join(os.path.dirname(out_srt) or '.', 'cohere_ck')
    os.makedirs(ck, exist_ok=True)

    cuts_path = os.path.join(ck, 'cuts.txt')
    if os.path.exists(cuts_path):
        cuts = [float(x) for x in open(cuts_path) if x.strip()]
        print(f'reusing {len(cuts) - 1} existing windows from {cuts_path}')
    else:
        dur = duration(audio)
        cuts = plan_cuts(dur, silences(audio), target)
        with open(cuts_path, 'w') as f:
            f.write('\n'.join(f'{c:.3f}' for c in cuts))
    n = len(cuts) - 1
    print(f'{n} windows, target {target:g}s, silence-aligned', flush=True)

    t0 = time.time()
    computed = 0
    computed_audio_s = 0.0
    no_speech = 0
    loops = []
    for i in range(n):
        chk = f'{ck}/{i:04d}.txt'
        if os.path.exists(chk):
            continue
        computed += 1
        computed_audio_s += cuts[i + 1] - cuts[i]
        try:
            wav = read_window(audio, cuts[i], cuts[i + 1] - cuts[i])
            if not vad.detect_speech(wav):
                no_speech += 1
                txt = ''
            else:
                res = model.generate(wav, language=lang, sample_rate=SR,
                                     max_tokens=MAX_TOKENS)
                txt = (res.text or '').strip()
                if res.generation_tokens >= MAX_TOKENS - 1:
                    loops.append(i)
                    print(f'  window {i} ({ts(cuts[i])}) hit the token cap -- decoder loop',
                          flush=True)
        except Exception as exc:                       # one bad window must not kill the run
            txt = ''
            print(f'  window {i} failed: {exc}', flush=True)
        open(chk, 'w', encoding='utf-8').write(txt)
        if i % 20 == 0:
            el = max(time.time() - t0, 1)
            print(f'  {i + 1}/{n} windows, {computed_audio_s / el:.0f}x realtime', flush=True)

    cues = []
    for i in range(n):
        chk = f'{ck}/{i:04d}.txt'
        if not os.path.exists(chk):
            continue
        txt = open(chk, encoding='utf-8').read().strip()
        if txt:
            cues.append((cuts[i], cuts[i + 1], txt))

    with open(out_srt, 'w', encoding='utf-8') as f:
        for k, (s, e, t) in enumerate(cues, 1):
            f.write(f'{k}\n{ts(s)} --> {ts(e)}\n{t}\n\n')
    print(f'wrote {out_srt}: {len(cues)} windows with speech of {n}')
    if computed:
        elapsed = time.time() - t0
        print(f'{elapsed:.0f}s for {computed_audio_s:.0f}s of new audio '
              f'= {computed_audio_s / max(elapsed, 1e-6):.0f}x realtime; '
              f'{no_speech} windows skipped as non-speech, {len(loops)} decoder loops')
    else:
        print('all windows were already checkpointed; nothing recomputed')


if __name__ == '__main__':
    main()
