
def generate_recommendation(
    predicted_fault: str,
    anomaly_rate: float,
    mean_anomaly_score: float
):
    fault = predicted_fault.lower()

    if fault == "normal" and anomaly_rate < 0.2:
        return {
            "priority": "low",
            "actions": [
                "Continue routine machine monitoring",
                "Maintain scheduled preventive maintenance"
            ]
        }

    if anomaly_rate >= 0.8 or fault != "normal":
        return {
            "priority": "high",
            "actions": [
                f"Inspect the machine for {fault} fault indicators",
                "Schedule a bearing condition inspection",
                "Monitor vibration levels closely"
            ]
        }

    if anomaly_rate >= 0.4 or mean_anomaly_score >= 0.5:
        return {
            "priority": "medium",
            "actions": [
                "Investigate abnormal vibration patterns",
                "Check bearing mounting and alignment",
                "Schedule a follow-up inspection"
            ]
        }

    return {
        "priority": "low",
        "actions": [
            "Continue routine vibration monitoring"
        ]
    }
