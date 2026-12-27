"""Локальная обработка аудио и синхронизированных показаний счётчика."""
import csv
import io
import math
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
RATE, FRAME, STEP = 16000, 512, 10
options = ort.SessionOptions()
options.intra_op_num_threads = 1
model = ort.InferenceSession(str(ROOT / "model/silero_vad.onnx"), options,
                             providers=["CPUExecutionProvider"])


def decode(raw):
    """Проверяем формат до чтения массива. Стерео сводим в моно."""
    try:
        with wave.open(io.BytesIO(raw)) as src:
            rate, width, channels, frames = (src.getframerate(), src.getsampwidth(),
                                             src.getnchannels(), src.getnframes())
            if width != 2 or channels not in (1, 2) or rate not in (8000, 16000, 22050, 32000, 44100, 48000):
                raise ValueError("Нужен WAV PCM 16 бит, моно или стерео с поддерживаемой частотой.")
            if not rate <= frames <= 600 * rate:
                raise ValueError("Допустимая длительность от 1 до 600 секунд.")
            data = src.readframes(frames)
            if len(data) != frames * channels * width:
                raise ValueError("Запись обрывается раньше указанной длины.")
    except (wave.Error, EOFError):
        raise ValueError("Не удалось прочитать WAV PCM.") from None
    mono = np.frombuffer(data, "<i2").reshape(-1, channels).mean(axis=1) / 32768
    return resample_poly(mono, RATE, rate).astype(np.float32)


def read_counts(raw, size):
    if raw is None:
        return {}
    try:
        rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        if next(rows) != ["second", "count"]:
            raise ValueError
        result = {}
        for row in rows:
            second, count = map(int, row)
            if second not in range(0, size, STEP) or second in result or not 0 <= count <= 100000:
                raise ValueError
            result[second] = count
        if not result:
            raise ValueError
        return result
    except (StopIteration, ValueError, csv.Error):
        raise ValueError("Проверьте CSV. Нужны second,count и уникальные отметки 0, 10, 20… в пределах записи с целым числом проходов от 0 до 100000.") from None


def detect(audio):
    """Отдельное состояние Silero на каждый файл. Контекст равен 64 отсчётам."""
    state = np.zeros((2, 1, 128), dtype=np.float32)
    padded = np.pad(audio, (64, -len(audio) % FRAME))
    for i in range(0, len(audio), FRAME):
        probability, state = model.run(None, {
            "input": padded[None, i:i+64+FRAME], "state": state,
            "sr": np.array(RATE, dtype=np.int64)})
        yield float(probability.item()) >= 0.5


def analyze(raw, sensor=None, threshold=30):
    audio = decode(raw)
    length = len(audio)
    block = STEP * RATE
    counts = read_counts(sensor, math.ceil(length / RATE))
    # Обрезаем дополнение последнего кадра. Граница окна может пересекать кадр.
    mask = np.repeat(np.fromiter(detect(audio), dtype=bool), FRAME)[:length]
    rows = []
    for start in range(0, length, block):
        section = mask[start:start+block]
        second = start // RATE
        count = counts.get(second)
        share = 100 * section.mean()
        # Частичное окно показываем отдельно и не используем для тревог.
        status = "short" if len(section) < block else "normal"
        if status == "normal" and share >= threshold:
            status = "high" if count is not None and count >= 3 else "check"
        rows.append(dict(start=second, end=min(start+block, length)/RATE,
                         share=round(float(share), 2), count=count, status=status))
    return dict(duration=round(length/RATE, 3), speech=round(float(mask.sum()/RATE), 2),
                share=round(float(mask.mean()*100), 2), rows=rows, threshold=threshold)
