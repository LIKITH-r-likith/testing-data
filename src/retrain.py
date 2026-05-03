import json

# Load monitoring result
with open("results/step3_monitoring.json", "r") as f:
    data = json.load(f)

# Decision logic
if data["drift_detected"]:
    decision = "retrain"
else:
    decision = "no_retrain"

result = {
    "decision": decision
}

# Save result
with open("results/step4_retraining.json", "w") as f:
    json.dump(result, f, indent=4)

print("Task 4 Done")
