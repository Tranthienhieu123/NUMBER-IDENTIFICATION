import os
import warnings


os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import tensorflow as tf


model = tf.keras.models.load_model("digit_recognition_strong.h5")


img = cv2.imread("anh8.jpg", cv2.IMREAD_GRAYSCALE)
if img is None:
    print(" loi")
    exit()

# 3. Resize
img = cv2.resize(img, (28, 28))


img = cv2.bitwise_not(img)


img = img.astype("float32") / 255.0

img = np.expand_dims(img, axis=-1)
img = np.expand_dims(img, axis=0)


prediction = model.predict(img)
digit = np.argmax(prediction)
print("Anh nay la so: ", digit)
