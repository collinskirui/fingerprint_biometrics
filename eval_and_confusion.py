import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# PATHS
# ----------------------------
BASE_DIR = os.path.abspath(".")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.keras")
LABELS_PATH = os.path.join(BASE_DIR, "models", "labels.json")
CONF_MATRIX_OUT = os.path.join(BASE_DIR, "models", "confusion_matrix.png")

IMG_SIZE = 224
BATCH_SIZE = 32

# ----------------------------
# LOAD MODEL & LABELS
# ----------------------------
print("Loading model:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH)

with open(LABELS_PATH, "r") as f:
    label_map = json.load(f)

# Convert to int→label array
idx_to_class = [label_map[str(i)] for i in range(len(label_map))]
print("Classes:", idx_to_class)

# ----------------------------
# LOAD FULL DATASET
# ----------------------------
dataset = image_dataset_from_directory(
    DATASET_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False  # IMPORTANT — keeps labels aligned with predictions
)

# ----------------------------
# PREDICT
# ----------------------------
y_true = []
y_pred = []

for batch_images, batch_labels in dataset:
    preds = model.predict(batch_images)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(batch_labels.numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# ----------------------------
# CLASSIFICATION REPORT
# ----------------------------
print("\nCLASSIFICATION REPORT\n")
print(classification_report(
    y_true,
    y_pred,
    target_names=idx_to_class
))

# ----------------------------
# CONFUSION MATRIX
# ----------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=idx_to_class,
    yticklabels=idx_to_class
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")

plt.tight_layout()
plt.savefig(CONF_MATRIX_OUT)
print("\nSaved confusion matrix to:", CONF_MATRIX_OUT)
