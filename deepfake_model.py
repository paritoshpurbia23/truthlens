import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

model = load_model("deepfake_model.h5")

def predict_image(img_path):
    try:
        img = image.load_img(img_path, target_size=(224,224))
        img = image.img_to_array(img)
        img = np.expand_dims(img, axis=0) / 255.0

        pred = model.predict(img)[0][0]

        if pred > 0.5:
            return "Fake ❌", round(pred*100,2)
        else:
            return "Real ✅", round((1-pred)*100,2)

    except Exception as e:
        return "ERROR: " + str(e), 0