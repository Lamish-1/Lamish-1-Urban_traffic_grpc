"""Cleaning, features and training for the Urban Traffic system (default I-94 data or any uploaded CSV)."""
import json, warnings, numpy as np, pandas as pd, joblib
from dateutil.easter import easter
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score, confusion_matrix
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
LEVELS = ["Low", "Medium", "High"]

def _rw():  # approximate Rwanda public holidays (fixed dates + Good Friday/Easter Monday; Eid dates not included)
    days = []
    for y in range(2000, 2041):
        days += [pd.Timestamp(y, m, d) for m, d in [(1,1),(2,1),(4,7),(5,1),(7,1),(7,4),(8,15),(12,25),(12,26)]]
        e = pd.Timestamp(easter(y)); days += [e - pd.Timedelta(days=2), e + pd.Timedelta(days=1)]
    return pd.DatetimeIndex(sorted(days))
HOLS = {"us": USFederalHolidayCalendar().holidays("2000-01-01", "2040-12-31"), "rw": _rw(), "none": pd.DatetimeIndex([])}
SYN = {"dt": ["date_time", "datetime", "timestamp"], "vol": ["traffic_volume", "volume", "vehicle_count", "vehicles", "count"],
       "temp": ["temp", "temperature"], "rain": ["rain_1h", "rain"], "snow": ["snow_1h", "snow"], "cl": ["clouds_all", "clouds", "cloud_cover"], "wx": ["weather_main", "weather"]}

def read_dataset(src, temp_unit="K"):
    """Read and clean a CSV. Returns (clean dataframe, cleaning log). Raises ValueError with a readable message."""
    try: df = pd.read_csv(src, encoding_errors="replace")
    except Exception: raise ValueError("Could not read the file as a CSV.")
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    pick = lambda k: next((c for c in SYN[k] if c in df.columns), None)
    dc, vc = pick("dt"), pick("vol")
    if dc is None and {"date", "hour"} <= set(df.columns):
        df["date_time"] = pd.to_datetime(df["date"], errors="coerce") + pd.to_timedelta(pd.to_numeric(df["hour"], errors="coerce"), unit="h"); dc = "date_time"
    if dc is None or vc is None:
        raise ValueError("Required columns not found. The file needs a date/time column (date_time) and a traffic count column (traffic_volume). Download the template for the format.")
    log, n0 = [], len(df)
    d = pd.DataFrame({"date_time": pd.to_datetime(df[dc], errors="coerce"), "traffic_volume": pd.to_numeric(df[vc], errors="coerce")})
    for k, dflt in [("temp", np.nan), ("rain", 0.0), ("snow", 0.0), ("cl", 0.0)]:
        c = pick(k); d[{"temp": "temp", "rain": "rain_1h", "snow": "snow_1h", "cl": "clouds_all"}[k]] = pd.to_numeric(df[c], errors="coerce") if c else dflt
    wc = pick("wx"); d["weather_main"] = df[wc].astype(str).str.replace(r"[^\w \-]", "", regex=True).str.strip().str.title() if wc else "Unknown"
    bad = d["date_time"].isna() | d["traffic_volume"].isna() | (d["traffic_volume"] < 0)
    if bad.sum(): log.append(f"{int(bad.sum()):,} rows removed (unreadable date, missing or negative traffic count)")
    d = d[~bad]; dup = int(d.duplicated("date_time").sum())
    if dup: log.append(f"{dup:,} duplicate-timestamp rows removed")
    d = d.drop_duplicates("date_time").sort_values("date_time").reset_index(drop=True)
    if pick("temp"):
        if temp_unit == "C": d["temp"] = d["temp"] + 273.15
        badt = d["temp"].isna() | (d["temp"] < 173.15) | (d["temp"] > 333.15)
        if badt.sum(): log.append(f"{int(badt.sum()):,} missing or impossible temperatures replaced with the median")
        d["temp"] = d["temp"].where(~badt).fillna(d["temp"].where(~badt).median())
    else: d["temp"] = 283.15; log.append("No temperature column: temperature has no effect on predictions")
    for c in ["rain_1h", "snow_1h", "clouds_all"]: d[c] = d[c].fillna(0)
    d["clouds_all"] = d["clouds_all"].clip(0, 100)
    d["weather_main"] = d["weather_main"].replace({"Nan": "Unknown", "": "Unknown"})
    keep = d["weather_main"].value_counts().index[:12]; d.loc[~d["weather_main"].isin(keep), "weather_main"] = "Other"
    if len(d) < 500: raise ValueError(f"Only {len(d):,} usable rows after cleaning; at least 500 are needed.")
    if d["date_time"].nunique() < 200 or d["traffic_volume"].nunique() < 10: raise ValueError("The data has too little variation to train a model.")
    log.insert(0, f"{n0:,} rows read, {len(d):,} kept after cleaning")
    return d, log

def features(df, weather, country="us"):
    dt = df["date_time"].dt
    X = pd.DataFrame({"hour": dt.hour, "dow": dt.dayofweek, "weekend": (dt.dayofweek >= 5).astype(int), "month": dt.month,
        "holiday": dt.normalize().isin(HOLS[country]).astype(int), "temp": df["temp"], "rain_1h": df["rain_1h"], "snow_1h": df["snow_1h"], "clouds_all": df["clouds_all"]})
    X["rush_weekday"] = (((X.hour.between(6, 9)) | (X.hour.between(15, 18))) & (X.weekend == 0)).astype(int)
    X["umuganda"] = int(country == "rw") * ((dt.dayofweek == 5) & (dt.day + 7 > dt.days_in_month)).astype(int)
    for w in weather: X["wx_" + w] = (df["weather_main"] == w).astype(int)
    return X

def _lin(df, weather):  # baseline: cyclic time + one-hot
    dt = df["date_time"].dt
    X = pd.DataFrame({"ms": np.sin(2*np.pi*dt.month/12), "mc": np.cos(2*np.pi*dt.month/12), "weekend": (dt.dayofweek >= 5).astype(int), "hs": np.sin(2*np.pi*dt.hour/24),
        "hc": np.cos(2*np.pi*dt.hour/24), "temp": df["temp"], "rain_1h": df["rain_1h"], "snow_1h": df["snow_1h"], "clouds_all": df["clouds_all"]})
    for w in weather: X["wx_" + w] = (df["weather_main"] == w).astype(int)
    for k in range(7): X[f"dow{k}"] = (dt.dayofweek == k).astype(int)
    return X

def level(v, meta): return 0 if v <= meta["p40"] else (1 if v <= meta["p80"] else 2)

def train(d, log, name, country="us", note="", year_split=None, fast=False, model_path=None, meta_path=None):
    """Train on cleaned data. Chronological split: years <= year_split, else the first 75% of the timeline."""
    y = d["traffic_volume"]; weather = sorted(d["weather_main"].unique())
    tr = (d.date_time.dt.year <= year_split).values if year_split else (d.date_time <= d.date_time.quantile(.75)).values; te = ~tr
    if tr.sum() < 300 or te.sum() < 100: raise ValueError("Not enough data on either side of the time split; provide a longer period.")
    p40, p80 = [float(v) for v in np.percentile(y[tr], [40, 80])]
    if p40 >= p80: raise ValueError("Traffic counts are too uniform to define Low/Medium/High levels.")
    lv = lambda a: np.where(a <= p40, 0, np.where(a <= p80, 1, 2))
    X, XL = features(d, weather, country), _lin(d, weather)
    gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=.06, random_state=42).fit(X[tr], y[tr])
    rf = RandomForestRegressor(100 if fast else 300, min_samples_leaf=3, n_jobs=-1, random_state=42).fit(X[tr], y[tr])
    lr = LinearRegression().fit(XL[tr], y[tr])
    preds = {"Linear Regression": lr.predict(XL[te]), "Random Forest": rf.predict(X[te]), "Gradient Boosting": gb.predict(X[te])}
    models = []
    for k, p in preds.items():
        p = np.clip(p, 0, None); a, b = lv(y[te].values), lv(p)
        models.append(dict(model=k, MAE=round(mean_absolute_error(y[te], p), 1), R2=round(r2_score(y[te], p), 4), accuracy=round(accuracy_score(a, b), 4), macroF1=round(f1_score(a, b, average="macro"), 4)))
    gbp = np.clip(preds["Gradient Boosting"], 0, None)
    cm = confusion_matrix(lv(y[te].values), lv(gbp), labels=[0, 1, 2]).tolist()
    ix = np.random.RandomState(0).permutation(te.sum())[:3000]
    pi = permutation_importance(gb, X[te].iloc[ix], y[te].iloc[ix], n_repeats=3, random_state=42, n_jobs=-1, scoring="neg_mean_absolute_error")
    imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False).head(8)
    nm = {"hour": "Hour of day", "dow": "Day of week", "rush_weekday": "Weekday rush-hour flag", "holiday": "Public holiday", "temp": "Temperature", "month": "Month", "clouds_all": "Cloud cover", "rain_1h": "Rain", "snow_1h": "Snow", "umuganda": "Umuganda"}
    h = d.assign(h=d.date_time.dt.hour, wk=d.date_time.dt.dayofweek >= 5); hp = lambda m: [None if pd.isna(v) else int(v) for v in h[m].groupby("h").traffic_volume.mean().reindex(range(24)).round()]
    tt = d[te].set_index("date_time"); pr = pd.Series(gbp, index=tt.index); wk = tt.groupby(tt.index.to_period("W")).size().idxmax()
    sel = tt.index[tt.index.to_period("W") == wk]; f = lambda t: f"{t:%b %Y}"
    tdt = d.date_time[tr]; edt = d.date_time[te]
    meta = dict(name=name, country=country, note=note, cleaning=log, weather=weather, p40=p40, p80=p80, n=len(d), ntr=int(tr.sum()), nte=int(te.sum()), models=models, cm=cm,
        split=f"Trained on {f(tdt.min())}–{f(tdt.max())} ({int(tr.sum()):,} h), tested on {f(edt.min())}–{f(edt.max())} ({int(te.sum()):,} h).",
        imp={"n": [nm.get(i, i.replace("wx_", "Weather: ")) for i in imp.index], "v": [round(float(v), 1) for v in imp.values]},
        dist=[int(v) for v in np.bincount(lv(y.values), minlength=3)], hour={"wd": hp(~h.wk), "we": hp(h.wk)},
        week={"x": [str(i) for i in sel], "a": tt.loc[sel, "traffic_volume"].tolist(), "p": np.round(pr.loc[sel]).astype(int).tolist()}, best="Gradient Boosting", hours=sorted(int(x) for x in d.date_time.dt.hour.unique()))
    if model_path: joblib.dump(gb, model_path)
    if meta_path: json.dump(meta, open(meta_path, "w"))
    return gb, meta
