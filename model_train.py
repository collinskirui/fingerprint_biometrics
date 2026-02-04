# model_train.py - reference training script using MobileNetV2
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, callbacks
import json

DATA_DIR = 'data'
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = (224,224)
BATCH = 32
EPOCHS = 50

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2,
    rotation_range=15, width_shift_range=0.1, height_shift_range=0.1, zoom_range=0.1)

train_gen = datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH, subset='training', class_mode='categorical')
val_gen = datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH, subset='validation', class_mode='categorical')

base = MobileNetV2(include_top=False, input_shape=(*IMG_SIZE,3), weights='imagenet')
base.trainable = False
inp = layers.Input(shape=(*IMG_SIZE,3))
x = base(inp, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
out = layers.Dense(train_gen.num_classes, activation='softmax')(x)
model = models.Model(inp, out)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

ckpt = callbacks.ModelCheckpoint(os.path.join(MODEL_DIR, 'best_model.h5'), monitor='val_accuracy', save_best_only=True)
early = callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)

history = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, callbacks=[ckpt, early])
model.save(os.path.join(MODEL_DIR, 'final_model.h5'))
# save labels
with open(os.path.join(MODEL_DIR, 'labels.json'),'w') as f:
    json.dump(train_gen.class_indices, f)
print('Training complete. Models stored in models/')
