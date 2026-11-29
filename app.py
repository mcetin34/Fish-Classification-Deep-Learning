import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(page_title="Fish Classification", page_icon="🐟")

st.title("🐟 Balık Türü Sınıflandırma")
st.write("Balık fotoğrafı yükleyerek türünü öğrenebilirsiniz.")

# Model seçimi
model_name = st.radio("Model Seçiniz", ["CNN", "MobileNetV2"], horizontal=True)

# Seçilen modelin yüklenmesi
@st.cache_resource
def load_model(model_name):
    if model_name == "CNN":
        return tf.keras.models.load_model("fish_cnn.keras", compile=False)
    else:
        return tf.keras.models.load_model("fish_mobilenetv2.keras", compile=False)

model = load_model(model_name)

# Sınıf isimlerinin yüklenmesi
with open("classes.json", "r") as f:
    classes = json.load(f)

# Görüntü yükleme
uploaded_file = st.file_uploader("Balık fotoğrafı yükleyiniz", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, width=400)

    if st.button("Balık Türünü Tahmin Et"):

        img = img.resize((128, 128))
        img_array = np.array(img)
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)

        class_id = np.argmax(prediction[0])
        confidence = np.max(prediction[0])

        st.success(f"Tahmin: {classes[class_id]}")
        st.metric("Model Güven Skoru", f"%{confidence * 100:.2f}")