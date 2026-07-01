from flask import Flask
from prometheus_client import Counter, Histogram, generate_latest
import requests
import time

app = Flask(__name__)

REQUEST_COUNT = Counter(
    "ml_requests_total",
    "Total inference requests"
)

REQUEST_SUCCESS = Counter(
    "ml_success_total",
    "Successful inference requests"
)

REQUEST_TIME = Histogram(
    "ml_request_duration_seconds",
    "Inference response time"
)

MODEL_URL = "http://127.0.0.1:5000/invocations"

@app.route("/metrics")
def metrics():
    return generate_latest(), 200, {"Content-Type": "text/plain"}

@app.route("/predict")
def predict():
    payload = {
        "dataframe_split": {
            "columns": [
                "age","workclass","fnlwgt","education","education_num",
                "marital_status","occupation","relationship","race","sex",
                "capital_gain","capital_loss","hours_per_week","native_country"
            ],
            "data": [[
                0.03,2.62,-1.06,-0.4,1.13,
                0.1,-0.5,0.7,-0.3,1,
                0,0,-0.03,0.26
            ]]
        }
    }

    start = time.time()

    r = requests.post(MODEL_URL, json=payload)

    REQUEST_COUNT.inc()

    if r.status_code == 200:
        REQUEST_SUCCESS.inc()

    REQUEST_TIME.observe(time.time() - start)

    return r.text

if __name__ == "__main__":
    app.run(port=8000)