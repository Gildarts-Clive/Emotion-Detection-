import streamlit as st

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load model and settings
model = load_model('models/emotion_model.h5')
emotion_labels = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

st.set_page_config(page_title="Emotion Detection", page_icon="😊")
st.title("😊 Human Emotion Detection")
st.write("Detect emotions from face images or webcam in real-time.")

# Sidebar for mode selection
mode = st.sidebar.radio("Choose mode:", ["📷 Webcam", "🖼️ Upload Image"])

def predict_emotion(face):
    face = cv2.resize(face, (48,48))
    face = face.astype('float32') / 255.0
    face = np.expand_dims(face, axis=0)
    face = np.expand_dims(face, axis=-1)
    prediction = model.predict(face)
    return emotion_labels[np.argmax(prediction)]

# IMAGE UPLOAD MODE
if mode == "🖼️ Upload Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        image = np.array(image)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            emotion = predict_emotion(roi_gray)
            cv2.rectangle(image, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(image, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        st.image(image, caption="Detected Emotions", use_container_width=True)

# WEBCAM MODE
elif mode == "📷 Webcam":
    st.info("Click 'Start' to begin webcam emotion detection.")
    run = st.checkbox("Start")

    frame_placeholder = st.empty()
    camera = cv2.VideoCapture(0)

    while run:
        ret, frame = camera.read()
        if not ret:
            st.error("Camera not accessible.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            emotion = predict_emotion(roi_gray)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame)

    camera.release()
    st.success("Webcam stopped.")

st.markdown("---")
st.caption("Developed by Ambar Kumar — Emotion Detection using Deep Learning")
