"""Urban Traffic Congestion system: Flask API serving the trained model + dashboard, with CSV upload and retraining."""
import os, json, threading, joblib, numpy as np, pandas as pd
from flask import Flask, request, jsonify, send_from_directory, Response
from model_core import read_dataset, features, level, train, LEVELS, HOLS
B = os.path.dirname(os.path.abspath(__file__)); MP, JP, CSV = (os.path.join(B, "model.joblib"), os.path.join(B, "meta.json"), os.path.join(B, "data", "urban_traffic_interstate_eda.csv"))
DEFAULT_NAME = "I-94, Minneapolis–Saint Paul (UCI Metro Interstate Traffic Volume)"
DEFAULT_NOTE = "One road in Minnesota, USA, not Rwanda; findings describe this location only. Upload Rwandan data to retrain."
def default_model():
    d, log = read_dataset(CSV, "K"); return train(d, log, DEFAULT_NAME, "us", DEFAULT_NOTE, 2016, False, MP, JP)
try:
    _m, _meta = joblib.load(MP), json.load(open(JP)); assert "weather" in _meta and "country" in _meta
except Exception:                       # missing or incompatible model file -> retrain (about a minute)
    print("Training default model..."); _m, _meta = default_model()
S = dict(cur=(_m, _meta), default=(_m, _meta), state="idle", message="")
app = Flask(__name__, static_folder=os.path.join(B, "static")); app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024

def build(rows):
    model, meta = S["cur"]; df = pd.DataFrame(rows); df["date_time"] = pd.to_datetime(df["date_time"])
    return np.clip(model.predict(features(df, meta["weather"], meta["country"])), 0, None).round().astype(int)
def params(j):
    w = j.get("weather", S["cur"][1]["weather"][0])
    if w not in S["cur"][1]["weather"]: raise ValueError("unknown weather")
    num = lambda k, lo, hi, dflt: min(max(float(j.get(k, dflt)), lo), hi)
    return dict(weather_main=w, temp=num("temp_c", -40, 45, 10) + 273.15, rain_1h=num("rain", 0, 60, 0), snow_1h=num("snow", 0, 5, 0), clouds_all=num("clouds", 0, 100, 40))
def out(v): return dict(volume=int(v), level=LEVELS[level(v, S["cur"][1])])
def hol(t): return t.normalize() in HOLS[S["cur"][1]["country"]]

@app.errorhandler(413)
def too_big(e): return jsonify(error="File too large (limit 15 MB)."), 413
@app.get("/")
def home(): return send_from_directory(app.static_folder, "index.html")
@app.get("/<page>.html")
def page(page):
    if page in ("index", "dashboard"): return send_from_directory(app.static_folder, page + ".html")
    return jsonify(error="Not found"), 404
@app.get("/api/meta")
def meta(): return jsonify(dict(S["cur"][1], state=S["state"], message=S["message"]))
@app.get("/api/status")
def status(): return jsonify(state=S["state"], message=S["message"])
@app.get("/api/template")
def template():
    t = "date_time,traffic_volume,temp,rain_1h,snow_1h,clouds_all,weather_main\n2024-03-04 06:00:00,2100,18.5,0,0,30,Clear\n2024-03-04 07:00:00,3400,19.0,0,0,40,Clouds\n2024-03-04 08:00:00,4100,20.5,1.2,0,80,Rain\n"
    return Response(t, mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=traffic_template.csv"})

def _work(d, log, name, country):
    try:
        S["cur"] = train(d, log, name, country, f"Findings describe the uploaded dataset only ({name}); it has not been validated against other roads.", None, True)
        S.update(state="idle", message="Done")
    except Exception as e: S.update(state="error", message=str(e))

@app.post("/api/upload")
def upload():
    if S["state"] == "training": return jsonify(error="A model is already training. Please wait."), 409
    f = request.files.get("file")
    if not f or not (f.filename or "").lower().endswith(".csv"): return jsonify(error="Choose a .csv file."), 400
    country = request.form.get("country", "none"); country = country if country in HOLS else "none"
    unit = request.form.get("temp_unit", "C"); unit = unit if unit in ("C", "K") else "C"
    name = (request.form.get("name") or f.filename)[:80]
    try: d, log = read_dataset(f.stream, unit)
    except ValueError as e: return jsonify(error=str(e)), 400
    S.update(state="training", message="Training on your data...")
    threading.Thread(target=_work, args=(d, log, name, country), daemon=True).start()
    return jsonify(ok=True, rows=len(d), cleaning=log), 202
@app.post("/api/reset")
def reset():
    if S["state"] == "training": return jsonify(error="Training in progress."), 409
    S.update(cur=S["default"], state="idle", message=""); return jsonify(ok=True)

@app.post("/api/predict")
def predict():
    try:
        j = request.get_json(force=True); p = params(j); t = pd.Timestamp(j["date"]) + pd.Timedelta(hours=int(j["hour"])); v = build([dict(date_time=t, **p)])[0]
        um = S["cur"][1]["country"] == "rw" and t.dayofweek == 5 and t.day + 7 > t.days_in_month
        return jsonify(out(v) | dict(holiday=bool(hol(t)), umuganda=bool(um), model=S["cur"][1]["best"], covered=t.hour in S["cur"][1].get("hours", range(24))))
    except Exception as e: return jsonify(error=str(e)), 400
@app.post("/api/day")
def day():
    try:
        j = request.get_json(force=True); p = params(j); t0 = pd.Timestamp(j["date"])
        v = build([dict(date_time=t0 + pd.Timedelta(hours=h), **p) for h in range(24)]); meta_ = S["cur"][1]
        return jsonify(volumes=v.tolist(), levels=[LEVELS[level(x, meta_)] for x in v], holiday=bool(hol(t0)), uncovered=[h for h in range(24) if h not in meta_.get("hours", range(24))])
    except Exception as e: return jsonify(error=str(e)), 400
@app.post("/api/heatmap")
def heatmap():
    try:
        j = request.get_json(force=True); p = params(j); m = int(j.get("month", 6)); rows = []
        for dow in range(7):
            d0 = pd.Timestamp(2017, m, 1); d0 += pd.Timedelta(days=(dow - d0.dayofweek) % 7)
            while hol(d0): d0 += pd.Timedelta(days=7)
            rows += [dict(date_time=d0 + pd.Timedelta(hours=h), **p) for h in range(24)]
        return jsonify(z=build(rows).reshape(7, 24).tolist())
    except Exception as e: return jsonify(error=str(e)), 400

if __name__ == "__main__":
    print("Open http://127.0.0.1:5000"); app.run(host="127.0.0.1", port=5000, debug=False)
