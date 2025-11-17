import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

st.title("😊 Human Emotion Detection")
st.write("Upload an image to detect emotion")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])
model = load_model('models/emotion_model.h5')
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48,48))
        face = np.expand_dims(face, axis=0)
        face = np.expand_dims(face, axis=-1)
        face = face / 255.0
        prediction = model.predict(face)
        emotion = emotion_labels[np.argmax(prediction)]
        cv2.rectangle(image, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(image, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
