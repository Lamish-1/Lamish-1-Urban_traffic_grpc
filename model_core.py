"""Shared data cleaning, features and training for the Urban Traffic system."""
import json, warnings, numpy as np, pandas as pd, joblib
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score, confusion_matrix
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
WX = ["Clear","Clouds","Drizzle","Fog","Haze","Mist","Rain","Smoke","Snow","Squall","Thunderstorm"]
HOL = USFederalHolidayCalendar().holidays("2010-01-01", "2035-12-31")
LEVELS = ["Low", "Medium", "High"]

def load_clean(path):
    """Cleaning log: drop duplicate-hour rows, fix 0 K temperatures, fill missing rain."""
    df = pd.read_csv(path, parse_dates=["date_time"])
    df = df.drop_duplicates("date_time").reset_index(drop=True)
    df["temp"] = df["temp"].replace(0, np.nan).fillna(df["temp"].replace(0, np.nan).median())
    df["rain_1h"] = df["rain_1h"].fillna(0)
    return df

def features(df):
    dt = df["date_time"].dt
    X = pd.DataFrame({"hour": dt.hour, "dow": dt.dayofweek, "weekend": (dt.dayofweek >= 5).astype(int),
        "month": dt.month, "holiday": dt.normalize().isin(HOL).astype(int), "temp": df["temp"],
        "rain_1h": df["rain_1h"], "snow_1h": df["snow_1h"], "clouds_all": df["clouds_all"]})
    X["rush_weekday"] = (((X.hour.between(6, 9)) | (X.hour.between(15, 18))) & (X.weekend == 0)).astype(int)
    for w in WX: X["wx_" + w] = (df["weather_main"] == w).astype(int)
    return X

def _lin_features(df):  # original baseline style: cyclic time + one-hot
    dt = df["date_time"].dt
    X = pd.DataFrame({"ms": np.sin(2*np.pi*dt.month/12), "mc": np.cos(2*np.pi*dt.month/12), "weekend": (dt.dayofweek >= 5).astype(int),
        "hs": np.sin(2*np.pi*dt.hour/24), "hc": np.cos(2*np.pi*dt.hour/24), "temp": df["temp"], "rain_1h": df["rain_1h"],
        "snow_1h": df["snow_1h"], "clouds_all": df["clouds_all"]})
    for w in WX: X["wx_" + w] = (df["weather_main"] == w).astype(int)
    for k in range(7): X[f"dow{k}"] = (dt.dayofweek == k).astype(int)
    return X

def level(v, meta): return 0 if v <= meta["p40"] else (1 if v <= meta["p80"] else 2)

def train(csv, model_path="model.joblib", meta_path="meta.json"):
    d = load_clean(csv); y = d["traffic_volume"]
    tr = (d.date_time.dt.year <= 2016).values; te = ~tr           # chronological split
    p40, p80 = [float(v) for v in np.percentile(y[tr], [40, 80])]  # levels from training years only
    lv = lambda a: np.where(a <= p40, 0, np.where(a <= p80, 1, 2))
    X = features(d); XL = _lin_features(d)
    gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=.06, random_state=42).fit(X[tr], y[tr])
    rf = RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=42).fit(X[tr], y[tr])
    lr = LinearRegression().fit(XL[tr], y[tr])
    preds = {"Linear Regression": lr.predict(XL[te]), "Random Forest": rf.predict(X[te]), "Gradient Boosting": gb.predict(X[te])}
    models = []
    for k, p in preds.items():
        p = np.clip(p, 0, None); a, b = lv(y[te].values), lv(p)
        models.append(dict(model=k, MAE=round(mean_absolute_error(y[te], p), 1), R2=round(r2_score(y[te], p), 4),
                           accuracy=round(accuracy_score(a, b), 4), macroF1=round(f1_score(a, b, average="macro"), 4)))
    gbp = np.clip(preds["Gradient Boosting"], 0, None)
    cm = confusion_matrix(lv(y[te].values), lv(gbp), labels=[0, 1, 2]).tolist()
    pi = permutation_importance(gb, X[te], y[te], n_repeats=5, random_state=42, n_jobs=-1, scoring="neg_mean_absolute_error")
    imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False).head(8)
    names = {"hour":"Hour of day","dow":"Day of week","rush_weekday":"Weekday rush-hour flag","holiday":"US holiday","temp":"Temperature","month":"Month","clouds_all":"Cloud cover","rain_1h":"Rain","snow_1h":"Snow","wx_Clouds":"Weather: clouds"}
    h = d.assign(h=d.date_time.dt.hour, wk=d.date_time.dt.dayofweek >= 5)
    tt = d[te].set_index("date_time"); pr = pd.Series(gbp, index=tt.index); wk = None
    for s in pd.date_range("2017-03-06", "2018-09-24", freq="7D"):
        idx = pd.date_range(s, periods=168, freq="h")
        if idx.isin(tt.index).all(): wk = idx; break
    meta = dict(p40=p40, p80=p80, n=len(d), ntr=int(tr.sum()), nte=int(te.sum()), models=models, cm=cm,
        imp={"n": [names.get(i, i) for i in imp.index], "v": [round(float(v), 1) for v in imp.values]},
        dist=[int(v) for v in np.bincount(lv(y.values), minlength=3)],
        hour={"wd": h[~h.wk].groupby("h").traffic_volume.mean().round().astype(int).tolist(), "we": h[h.wk].groupby("h").traffic_volume.mean().round().astype(int).tolist()},
        week={"x": [str(i) for i in wk], "a": tt.loc[wk, "traffic_volume"].tolist(), "p": np.round(pr.loc[wk]).astype(int).tolist()},
        best="Gradient Boosting", weather=WX)
    joblib.dump(gb, model_path); json.dump(meta, open(meta_path, "w"))
    return meta
