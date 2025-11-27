import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Base directory = folder where this file is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ✅ Path to data (go two levels up to reach root/data/)
data_path = os.path.join(BASE_DIR, "../../data/saliva_dummy.csv")
data = pd.read_csv(os.path.abspath(data_path))

# ✅ Add dummy labels if missing
if "disease" not in data.columns:
    data["disease"] = ["Healthy", "Diabetes", "Healthy", "Diabetes", "Diabetes", "Healthy"]

# ✅ Features and target
X = data[["geneA", "geneB", "geneC"]]
y = data["disease"]

# ✅ Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ✅ Train the model
model = RandomForestClassifier(n_estimators=10, random_state=42)
model.fit(X_train, y_train)

# ✅ Save the trained model in the root/models folder
model_dir = os.path.join(BASE_DIR, "../../models")
os.makedirs(model_dir, exist_ok=True)
joblib.dump(model, os.path.join(model_dir, "saliva_model.pkl"))

print("✅ Model trained and saved successfully at ../../models/saliva_model.pkl")
