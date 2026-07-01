import requests
import pandas as pd

# Ambil 1 data dari dataset preprocessing
df = pd.read_csv("adult_preprocessed.csv")

# Hilangkan kolom target
X = df.drop(columns=["income"])

# Ambil 1 baris pertama
sample = X.iloc[:1]

# Format JSON untuk MLflow
payload = {
    "dataframe_split": sample.to_dict(orient="split")
}

url = "http://127.0.0.1:5000/invocations"

response = requests.post(
    url,
    json=payload,
    headers={"Content-Type": "application/json"}
)

print("Status Code :", response.status_code)
print("Prediction  :", response.json())