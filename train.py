from model_core import train
m = train("data/urban_traffic_interstate_eda.csv")
for r in m["models"]: print(r)
print("Saved model.joblib and meta.json")
