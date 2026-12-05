"""Urban Traffic Congestion system: Flask API serving the trained model + dashboard."""
import os, json, joblib, numpy as np, pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from model_core import features, level, train, LEVELS, HOL, WX

B = os.path.dirname(os.path.abspath(__file__)); MP, JP, CSV = (os.path.join(B, "model.joblib"), os.path.join(B, "meta.json"), os.path.join(B, "data", "urban_traffic_interstate_eda.csv"))
try: MODEL, META = joblib.load(MP), json.load(open(JP))
except Exception:                       # missing or incompatible model file -> retrain (takes ~1 minute)
    print("Training model..."); META = train(CSV, MP, JP); MODEL = joblib.load(MP)
app = Flask(__name__, static_folder=os.path.join(B, "static"))

def build(rows):
    df = pd.DataFrame(rows); df["date_time"] = pd.to_datetime(df["date_time"])
    return np.clip(MODEL.predict(features(df)), 0, None).round().astype(int)

def params(j):
    w = j.get("weather", "Clear")
    if w not in WX: raise ValueError("unknown weather")
    num = lambda k, lo, hi, dflt: min(max(float(j.get(k, dflt)), lo), hi)
    return dict(weather_main=w, temp=num("temp_c", -40, 45, 10) + 273.15, rain_1h=num("rain", 0, 60, 0), snow_1h=num("snow", 0, 5, 0), clouds_all=num("clouds", 0, 100, 40))

def out(v): return dict(volume=int(v), level=LEVELS[level(v, META)])

@app.get("/")
@app.get("/index.html")
def home(): return send_from_directory(app.static_folder, "index.html")          # landing page
@app.get("/dashboard.html")
def dashboard(): return send_from_directory(app.static_folder, "dashboard.html")   # interactive dashboard
@app.get("/api/meta")
def meta(): return jsonify(META)

@app.post("/api/predict")
def predict():
    try:
        j = request.get_json(force=True); p = params(j); t = pd.Timestamp(j["date"]) + pd.Timedelta(hours=int(j["hour"]))
        v = build([dict(date_time=t, **p)])[0]
        return jsonify(out(v) | dict(holiday=bool(t.normalize() in HOL), model=META["best"]))
    except Exception as e: return jsonify(error=str(e)), 400

@app.post("/api/day")
def day():
    try:
        j = request.get_json(force=True); p = params(j); t0 = pd.Timestamp(j["date"])
        v = build([dict(date_time=t0 + pd.Timedelta(hours=h), **p) for h in range(24)])
        return jsonify(volumes=v.tolist(), levels=[LEVELS[level(x, META)] for x in v], holiday=bool(t0 in HOL))
    except Exception as e: return jsonify(error=str(e)), 400

@app.post("/api/heatmap")
def heatmap():
    try:
        j = request.get_json(force=True); p = params(j); m = int(j.get("month", 6)); rows = []
        for dow in range(7):
            d0 = pd.Timestamp(2017, m, 1); d0 += pd.Timedelta(days=(dow - d0.dayofweek) % 7)
            while d0 in HOL: d0 += pd.Timedelta(days=7)   # skip public holidays
            rows += [dict(date_time=d0 + pd.Timedelta(hours=h), **p) for h in range(24)]
        return jsonify(z=build(rows).reshape(7, 24).tolist())
    except Exception as e: return jsonify(error=str(e)), 400

if __name__ == "__main__":
    print("Open http://127.0.0.1:5000  (dashboard at /dashboard)"); app.run(host="127.0.0.1", port=5000, debug=False)