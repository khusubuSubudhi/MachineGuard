"""
Maintenance recommendation module for MachinaGuard.
Maps predicted bearing conditions to practical inspection recommendations.
"""

RECOMMENDATIONS = {
    "normal": {
        "severity": "Low",
        "action": "Continue routine monitoring. No specific bearing fault detected.",
        "checks": [
            "Monitor vibration trends regularly.",
            "Maintain scheduled lubrication.",
            "Check mounting and alignment during routine inspection."
        ]
    },

    "inner_race": {
        "severity": "High",
        "action": "Inspect the bearing inner race and plan maintenance.",
        "checks": [
            "Inspect the inner race for wear or surface damage.",
            "Check lubrication condition.",
            "Verify shaft alignment and bearing fit.",
            "Schedule a detailed bearing inspection."
        ]
    },

    "ball": {
        "severity": "High",
        "action": "Inspect rolling elements and bearing lubrication.",
        "checks": [
            "Inspect balls for cracks, wear or surface damage.",
            "Check for contamination inside the bearing.",
            "Verify lubrication quality and quantity.",
            "Schedule a detailed bearing inspection."
        ]
    },

    "outer_race": {
        "severity": "High",
        "action": "Inspect the bearing outer race and housing.",
        "checks": [
            "Inspect the outer race for pitting or damage.",
            "Check bearing housing and mounting condition.",
            "Verify alignment and lubrication.",
            "Schedule a detailed bearing inspection."
        ]
    }
}


def get_maintenance_recommendation(predicted_fault):
    """
    Return maintenance recommendations for a predicted fault class.
    """

    fault = str(predicted_fault).strip().lower()

    if fault not in RECOMMENDATIONS:
        return {
            "severity": "Unknown",
            "action": "Unable to generate a recommendation.",
            "checks": ["Verify the predicted fault label."]
        }

    return {
        "fault_type": fault,
        **RECOMMENDATIONS[fault]
    }


if __name__ == "__main__":

    print("MACHINAGUARD - MAINTENANCE RECOMMENDATIONS")

    for fault in RECOMMENDATIONS:
        result = get_maintenance_recommendation(fault)

        print("\nFault:", result["fault_type"])
        print("Severity:", result["severity"])
        print("Action:", result["action"])

        for check in result["checks"]:
            print("-", check)