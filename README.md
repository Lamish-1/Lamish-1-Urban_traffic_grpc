# Urban Traffic Congestion System (Group C, INSY 8413)

A small system: **dashboard (browser) → Flask API → trained Gradient Boosting model**.
Every prediction, 24-hour forecast and heatmap cell on the dashboard is computed by the model when you change an input.

## Run on Windows
1. Install Python 3.10+ and open a terminal in this folder.
2. Double-click `run.bat`, or run:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   python app.py
   ```
3. Open http://127.0.0.1:5000 (works offline; Plotly is bundled).
If `model.joblib` fails to load (different scikit-learn version) the app retrains automatically (about a minute), or run `python train.py`.

## Files
- `model_core.py` cleaning, features, training and evaluation (shared by train and app)
- `train.py` retrains and writes `model.joblib` and `meta.json`
- `app.py` Flask server and API: `GET /api/meta`, `POST /api/predict`, `POST /api/day`, `POST /api/heatmap`
- `static/index.html` the interactive Plotly dashboard
- `data/` UCI Metro Interstate Traffic Volume (source: archive.ics.uci.edu/dataset/492)

## Method (for the report)
- Cleaning: removed 7,629 duplicate-hour rows (40,575 remain), fixed 10 impossible 0 K temperatures, filled 1 missing rain value.
- Target: hourly traffic volume. Congestion level: Low / Medium / High at the 40th and 80th percentiles of the training years (relative to this road).
- Split: chronological, train 2012–2016, test 2017–2018.
- Models: Linear Regression (baseline), Random Forest, Gradient Boosting (served).
- Limits: one road in Minnesota, not Rwanda; two test years; no incident or lag data.

## Upload your own dataset
On the dashboard, use the **Dataset** card: choose a CSV, optionally name it, pick holidays (None, Rwanda, United States) and the temperature unit, then **Upload and retrain**.
- Required columns: `date_time`, `traffic_volume` (use **Download template** for the format). Optional: `temp`, `rain_1h`, `snow_1h`, `clouds_all`, `weather_main`. Use one row per hour, at least 500 rows, maximum 15 MB.
- The file is cleaned (cleaning log shown), split by time (first 75% train, last 25% test), and Linear Regression, Random Forest and Gradient Boosting are retrained. Congestion levels are recalculated from the new data. Every card, the predictor and the heatmap then use the new model.
- **Reset to I-94** restores the original model. The upload applies to everyone using the running app, and on a free host it is forgotten when the app restarts.
- Rwanda holidays are approximate (fixed dates, Good Friday, Easter Monday; Eid not included). Umuganda (last Saturday of the month) is a model feature when Rwanda is selected.

## Put it online for free (Render)
1. Create a free GitHub account and a new repository; upload everything in this folder (drag and drop works).
2. Create a free account at render.com and connect GitHub.
3. New > Blueprint, choose the repository (it reads `render.yaml`), then Apply. Or New > Web Service with Build `pip install -r requirements.txt`, Start `gunicorn app:app --workers 1 --threads 4 --timeout 120`, instance type Free.
4. After the build, Render gives a link like https://urban-traffic-group-c.onrender.com. Share it with your team and lecturer.
Note: a free service sleeps after 15 minutes without visitors and takes about a minute to wake, so open the link a few minutes before presenting. Every `git push` redeploys automatically.
