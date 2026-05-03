import json
from datetime import datetime
import os

from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib

app = FastAPI()

model = joblib.load("models/best_model.pkl")

class JobInput(BaseModel):
    gpu_memory_gb: int = Field(..., ge=8, le=80)
    batch_size: int = Field(..., ge=8, le=256)
    model_params_millions: int = Field(..., ge=10, le=7000)
    queue_depth: int = Field(..., ge=1, le=20)

@app.get("/status")
def status():
    return {
        "status": "running",
        "model": "best_model",
        "version": "1.0"
    }

@app.post("/estimate")
def estimate(input: JobInput):
    data = [[
        input.gpu_memory_gb,
        input.batch_size,
        input.model_params_millions,
        input.queue_depth
    ]]

    prediction = model.predict(data)[0]

    log_entry = {
        "timestamp": str(datetime.now()),
        "input": {
            "gpu_memory_gb": input.gpu_memory_gb,
            "batch_size": input.batch_size,
            "model_params_millions": input.model_params_millions,
            "queue_depth": input.queue_depth
        },
        "prediction": float(prediction)
    }

    os.makedirs("logs", exist_ok=True)
    with open("logs/predictions.json", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return {"prediction": float(prediction)}
