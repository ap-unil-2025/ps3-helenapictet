import pickle

with open("/files/capstone_Helena_Pictet/models/label_encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

print(encoders)

for col, encoder in encoders.items():
    print(f"\n{col} classes:")
    print(list(encoder.classes_))
