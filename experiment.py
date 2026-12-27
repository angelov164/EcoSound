"""Сравнение с простым детектором громкости на известной разметке демо."""
import numpy as np

from analysis import FRAME, RATE, ROOT, decode, detect

audio = decode((ROOT / "demo/trail.wav").read_bytes())
frames = audio.reshape(-1, FRAME)
times = (np.arange(len(frames)) + 0.5) * FRAME / RATE
# Размечены вставки целиком, включая короткие паузы синтезатора.
truth = np.zeros(len(times), dtype=bool)
for start, stop in [(12, 14), (21, 25), (30, 39), (42, 45)]:
    truth |= (times >= start) & (times < stop)

for noise in [0, 0.03, 0.1]:
    signal = np.clip(audio + np.random.default_rng(42).normal(0, noise, len(audio)),
                     -1, 1).astype(np.float32)
    rms = np.sqrt(np.mean(signal.reshape(-1, FRAME)**2, axis=1))
    for name, result in [('RMS', rms >= 0.02), ('Silero', np.array(list(detect(signal))))]:
        tp = (truth & result).sum()
        precision = tp / max(result.sum(), 1)
        recall = tp / truth.sum()
        f1 = 2 * tp / (truth.sum() + result.sum())
        print(f'{noise:.2f} {name:7} P={precision:.3f} R={recall:.3f} F1={f1:.3f}')
