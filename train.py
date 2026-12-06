from model_core import read_dataset, train
d, log = read_dataset("data/urban_traffic_interstate_eda.csv", "K")
_, m = train(d, log, "I-94, Minneapolis–Saint Paul (UCI Metro Interstate Traffic Volume)", "us",
             "One road in Minnesota, USA, not Rwanda; findings describe this location only. Upload Rwandan data to retrain.", 2016, False, "model.joblib", "meta.json")
for r in m["models"]: print(r)
print(m["split"]); print(m["cleaning"]); print("Saved model.joblib and meta.json")
