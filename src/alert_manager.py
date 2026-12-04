
from datetime import datetime

# PPE required for each worker
REQUIRED_PPE = [
    "helmet",
    "safety-vest",
    "gloves",
    "glasses"
]

def check_missing_ppe(associations):
    alerts = []

    for worker_id, data in associations.items():

        detected_ppe = {
            item["class"] for item in data["ppe"]
        }

        for ppe_name in REQUIRED_PPE:

            if ppe_name not in detected_ppe:

                alerts.append({
                    "timestamp": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "worker_id": worker_id,
                    "missing_ppe": ppe_name,
                    "alert_type": "Needs Human Review",
                    "status": "Pending Review"
                })

    return alerts
