import json
import os

path = r"C:\Users\colli\Desktop\Biometrics\bloodgroup_detector_django_ui\models\labels.json"

labels = {
    "0": "A+",
    "1": "A-",
    "2": "AB+",
    "3": "AB-",
    "4": "B+",
    "5": "B-",
    "6": "O+",
    "7": "O-"
}

with open(path, "w") as f:
    json.dump(labels, f, indent=4)

print("labels.json created at:", path)

