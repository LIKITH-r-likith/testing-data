import json
import numpy as np

# Read logs
gpu_values = []

with open("logs/predictions.json", "r") as f:
    for line in f:
        entry = json.loads(line)
        gpu_values.append(entry["input"]["gpu_memory_gb"])

gpu_values = np.array(gpu_values)

# Simple drift logic
mean_val = np.mean(gpu_values)

drift_detected = bool(mean_val > 50)

result = {
    "mean_gpu_memory": float(mean_val),
    "drift_detected": drift_detected
}

# Save result
with open("results/step3_monitoring.json", "w") as f:
    json.dump(result, f, indent=4)

print("Task 3 Done")
