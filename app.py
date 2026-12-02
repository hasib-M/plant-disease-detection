import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿")
st.title("🌿 Plant Disease Detection")
st.caption("Tomato, Potato ও Bell Pepper পাতার রোগ শনাক্তকরণ (CNN)")

IMG_SIZE = (128, 128)

@st.cache_resource
def load():
    model = tf.keras.models.load_model("baseline_model.keras")
    with open("class_names.json") as f:
        names = json.load(f)
    return model, names

model, class_names = load()

def pretty(name):
    return name.replace("___", " - ").replace("_", " ")

file = st.file_uploader("পাতার ছবি আপলোড করুন", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    arr = np.expand_dims(np.array(img.resize(IMG_SIZE), dtype="float32"), axis=0)
    probs = model.predict(arr, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]

    conf = probs[top[0]] * 100
    st.success(f"Prediction: **{pretty(class_names[top[0]])}** ({conf:.1f}%)")
    if conf < 60:
        st.warning("Confidence কম। পরিষ্কার, একটা পাতার ছবি দিলে ফল ভালো হয়।")

    st.subheader("Top 3 predictions")
    for i in top:
        st.write(pretty(class_names[i]))
        st.progress(float(probs[i]))

st.markdown("---")
st.caption("Limitation: মডেল শুধু ট্রেনিং-এর ১৫টা class চিনতে পারে।")