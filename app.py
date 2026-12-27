"""Веб-интерфейс работает только на локальном компьютере."""
import webbrowser
from threading import Timer

from flask import Flask, render_template, request

from analysis import ROOT, analyze

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 115 * 1024**2


@app.get("/")
def index():
    return render_template("index.html")


@app.errorhandler(413)
def too_large(error):
    return {"error": "Общий размер файлов превышает 115 МиБ."}, 413


@app.post("/analyze")
def run_analysis():
    threshold = request.form.get("threshold", 30, type=int)
    if not 5 <= threshold <= 95:
        return {"error": "Выберите порог от 5 до 95 %."}, 400
    if request.form.get("demo") == "1":
        audio = (ROOT / "demo/trail.wav").read_bytes()
        sensor = (ROOT / "demo/counts.csv").read_bytes()
    else:
        if not request.files.get("audio"):
            return {"error": "Выберите WAV."}, 400
        audio = request.files["audio"].read()
        counter = request.files.get("sensor")
        sensor = counter.read(65537) if counter else None
        if sensor and len(sensor) > 65536:
            return {"error": "CSV превышает 64 КиБ."}, 400
    try:
        return analyze(audio, sensor, threshold)
    except ValueError as exc:
        return {"error": str(exc)}, 400


if __name__ == "__main__":
    Timer(1, webbrowser.open, args=["http://127.0.0.1:5050"]).start()
    app.run(host="127.0.0.1", port=5050)
