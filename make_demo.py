"""Необязательная пересборка синтетического примера на Linux."""
import ctypes as c
from pathlib import Path

import espeakng_loader as engine
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

folder = Path(__file__).parent / "demo"
lib = c.CDLL(str(engine.get_library_path()))
rate = lib.espeak_Initialize(2, 0, str(engine.get_data_path()).encode(), 0)
assert rate > 0
assert lib.espeak_SetVoiceByName(b"ru") == 0
pieces = []


@c.CFUNCTYPE(c.c_int, c.POINTER(c.c_short), c.c_int, c.c_void_p)
def receive(samples, length, events):
    if length:
        pieces.append(np.ctypeslib.as_array(samples, shape=(length,)).copy())
    return 0


lib.espeak_SetSynthCallback(receive)
phrase = "Давайте пройдём по тропе до озера. Посмотрите, какая красивая поляна впереди.".encode()
assert lib.espeak_Synth(phrase, len(phrase)+1, 0, 1, 0, 1, None, None) == 0
voice = resample_poly(np.concatenate(pieces).astype(float), 16000, rate)
rng = np.random.default_rng(42)
track = rng.normal(0, 90, 60*16000)
for start, duration in [(12, 2), (21, 4), (30, 5), (35, 4), (42, 3)]:
    part = voice[:duration*16000]
    track[start*16000:start*16000+len(part)] += part
wavfile.write(folder/"trail.wav", 16000, track.clip(-32768, 32767).astype("int16"))
(folder/"counts.csv").write_text("second,count\n0,0\n10,1\n20,3\n30,6\n40,0\n50,1\n")
