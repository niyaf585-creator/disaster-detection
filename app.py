import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
import cv2
from pyimagesearch import config

# load model
@st.cache_resource
def load_my_model():
    return load_model(config.MODEL_PATH)

model = load_my_model()

st.title("🌍 Natural Disaster Detection")
st.write("Upload an image to predict the disaster type")

# upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # preprocess
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img.astype("float32")

    # prediction
    preds = model.predict(np.expand_dims(img, axis=0))[0]
    i = np.argmax(preds)
    label = config.CLASSES[i]
    confidence = preds[i]

    # result
    st.subheader(f"Prediction: {label}")
    st.write(f"Confidence: {confidence:.2f}")