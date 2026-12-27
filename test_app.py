"""Интеграционные проверки с настоящей моделью ONNX."""
import io
import unittest

import numpy as np
from scipy.io import wavfile

from app import app, ROOT


class MonitoringTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def upload(self, audio, csv=None):
        data = {"audio": (io.BytesIO(audio), "audio.wav")}
        if csv is not None:
            data["sensor"] = (io.BytesIO(csv), "counter.csv")
        response = self.client.post("/analyze", data=data)
        response.request.close()
        response.request.environ["wsgi.input"].close()
        return response

    def test_demo(self):
        result = self.client.post("/analyze", data={"demo": "1"}).json
        self.assertEqual([r["start"] for r in result["rows"] if r["status"] == "high"], [20, 30])
        self.assertAlmostEqual(result["speech"], 15.87, delta=0.2)

    def test_missing_sensor(self):
        result = self.upload((ROOT / "demo/trail.wav").read_bytes()).json
        self.assertEqual(result["rows"][3]["status"], "check")
        self.assertIsNone(result["rows"][3]["count"])

    def test_stereo_silence(self):
        buf = io.BytesIO()
        wavfile.write(buf, 44100, np.zeros((44100*11, 2), dtype="int16"))
        result = self.upload(buf.getvalue()).json
        self.assertEqual(result["speech"], 0)
        self.assertEqual(result["rows"][-1]["status"], "short")

    def test_invalid_audio(self):
        self.assertEqual(self.upload(b"broken").status_code, 400)

    def test_invalid_sensor(self):
        for rows in [b"0,-1", b"0,1\n0,2", b"60,1", b"5,3"]:
            response = self.upload((ROOT / "demo/trail.wav").read_bytes(), b"second,count\n"+rows)
            self.assertEqual(response.status_code, 400)

    def test_threshold(self):
        data = {"demo": "1", "threshold": "90"}
        result = self.client.post("/analyze", data=data).json
        self.assertTrue(all(r["status"] == "normal" for r in result["rows"]))
