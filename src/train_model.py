import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("C:/Users/ambar/Downloads/emotion-detection/data/fer2013.csv")

# Prepare data
X = []
y = []

for i in range(len(data)):
    pixels = np.array(data['pixels'][i].split(), dtype='float32')
    X.append(pixels)
    y.append(data['emotion'][i])

X = np.array(X)
y = np.array(y)

X = X.reshape(-1, 48, 48, 1) / 255.0
y = to_categorical(y, num_classes=7)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = Sequential([
    Conv2D(64, (3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=30, batch_size=64, validation_data=(X_test, y_test))
model.save('models/emotion_model.h5')

print("✅ Model trained and saved successfully!")
