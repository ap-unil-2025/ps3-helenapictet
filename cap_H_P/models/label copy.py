import pickle

with open("/files/capstone_Helena_Pictet/models/label_encoders.pkl", "rb") as f:
    model = pickle.load(f)

print(model)

for col, encoder in model.items():
    print(f"\n {col} classes:")
    print(list(encoder.classes_))
