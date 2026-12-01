"""Train the small CNN that separates real and fake face images.

Expected folder layout (not included in the repo, see README):
    data/deepfake/real_and_fake_face/<one sub-folder per class, e.g. training_real, training_fake>/*.jpg
"""
import json

from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATA_DIR = "data/deepfake/real_and_fake_face"
IMG_SIZE = (224, 224)
EPOCHS = 5  # raise this for better results

datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
train = datagen.flow_from_directory(
    DATA_DIR, target_size=IMG_SIZE, batch_size=32, class_mode="binary", subset="training"
)
val = datagen.flow_from_directory(
    DATA_DIR, target_size=IMG_SIZE, batch_size=32, class_mode="binary",
    subset="validation", shuffle=False,
)
print("Class mapping:", train.class_indices)

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(224, 224, 3)),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=EPOCHS)

val_loss, val_acc = model.evaluate(val, verbose=0)
print("Validation accuracy: %.4f" % val_acc)

model.save("deepfake_model.h5")
with open("deepfake_classes.json", "w") as f:
    json.dump(train.class_indices, f)
with open("deepfake_metrics.json", "w") as f:
    json.dump({"validation_accuracy": round(float(val_acc), 4), "epochs": EPOCHS}, f)
print("Saved deepfake_model.h5, deepfake_classes.json and deepfake_metrics.json")
