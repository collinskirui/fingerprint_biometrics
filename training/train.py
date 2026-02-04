import tensorflow as tf
import os, json
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# ---------------------------------------
# FIXED PATHS
# ---------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  
# BASE_DIR = bloodgroup_detector_django_ui

DATA_DIR = os.path.join(BASE_DIR, "data")  
# data folder is here: bloodgroup_detector_django_ui/data

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.keras")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.json")

IMG_SIZE = (224, 224)
BATCH = 16

def load_dataset():
    datagen = ImageDataGenerator(
        rescale=1/255.0,
        validation_split=0.2,
        rotation_range=10,
        zoom_range=0.05,
        horizontal_flip=False
    )

    train = datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        class_mode="categorical",
        subset="training",
        batch_size=BATCH
    )

    val = datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        class_mode="categorical",
        subset="validation",
        batch_size=BATCH
    )

    return train, val


def build_model(num_classes):
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        input_shape=(224, 224, 3),
        weights="imagenet"
    )

    # ❗KEEP BASE FROZEN (fast, stable)
    base.trainable = False

    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    output = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=base.input, outputs=output)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():
    train, val = load_dataset()
    model = build_model(train.num_classes)

    # Save labels for Django
    with open(LABELS_PATH, "w") as f:
        json.dump(train.class_indices, f, indent=2)

    print("Training model...")

    model.fit(
        train,
        epochs=8,     # FAST training
        validation_data=val
    )

    model.save(MODEL_PATH)

    print("\nTraining complete!")
    print("Saved model:", MODEL_PATH)
    print("Saved labels:", LABELS_PATH)


if __name__ == "__main__":
    main()
