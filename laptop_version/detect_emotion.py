import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model(r'C:\Users\hithe\FER_Project\model\best_model.h5')

emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

medical_messages = {
    'Happy':   'Patient is happy - Condition is stable',
    'Sad':     'Patient is sad - Needs attention',
    'Angry':   'Patient is agitated - Medical staff required',
    'Fear':    'Patient is fearful - Needs reassurance',
    'Neutral': 'Patient is calm - Monitoring continues',
    'Disgust': 'Patient is uncomfortable - Check environment',
    'Surprise':'Patient is startled - Check surroundings'
}

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (48, 48))
        roi = roi.astype('float32') / 255.0
        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)

        prediction = model.predict(roi, verbose=0)
        emotion_label = emotions[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        message = medical_messages[emotion_label]

        # Emotion label above box
        label = f'{emotion_label} ({confidence:.1f}%)'
        cv2.putText(frame, label, (x, y-35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        # Medical message below emotion label
        cv2.putText(frame, message, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    cv2.imshow('Hospital Emotion Monitor', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
