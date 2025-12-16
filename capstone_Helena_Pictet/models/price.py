import pickle

with open("/files/capstone_Helena_Pictet/models/price_model.pkl", "rb") as f:
    model = pickle.load(f)

print(model)