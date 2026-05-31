import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization


st.title("Brain Tumor MRI Classification")

st.write(
    "This application classifies brain MRI images into four categories: "
    "glioma, meningioma, no tumor, and pituitary."
)

st.warning(
    "This project is for educational purposes only and should not be used for medical diagnosis."
)


model = Sequential()

model.add(Conv2D(32, (3,3), activation="relu", input_shape=(128,128,3)))
model.add(BatchNormalization())
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(64, (3,3), activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(128, (3,3), activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(256, (3,3), activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D((2,2)))

model.add(Flatten())

model.add(Dense(256, activation="relu"))
model.add(Dropout(0.4))

model.add(Dense(128, activation="relu"))
model.add(Dropout(0.3))

model.add(Dense(4, activation="softmax"))

model.load_weights("brain_tumor_cnn_weights.weights.h5")


class_names = ["glioma", "meningioma", "notumor", "pituitary"]


uploaded_file = st.file_uploader(
    "Upload a brain MRI image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")

    st.image(img, caption="Uploaded MRI Image", use_container_width=True)

    img = img.resize((128, 128))

    img_array = np.array(img) / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    predicted_index = np.argmax(prediction)

    predicted_class = class_names[predicted_index]

    confidence = prediction[0][predicted_index]

    st.success(f"Predicted Class: {predicted_class}")

    st.write("Confidence:", round(float(confidence), 4))

    st.write("Class Probabilities:")

    for i, class_name in enumerate(class_names):
        st.write(class_name, ":", round(float(prediction[0][i]), 4))