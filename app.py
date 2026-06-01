import cv2
import mediapipe as mp
import joblib
import numpy as np
import time
import os
import subprocess

MODEL_FILE = "model/sign_model.pkl"

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError("Model not found. Run train_model.py first.")

model = joblib.load(MODEL_FILE)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

last_spoken = ""
last_spoken_time = 0
SPEAK_DELAY = 1.5


def extract_landmarks(hand_landmarks):
    landmarks = []

    wrist_x = hand_landmarks.landmark[0].x
    wrist_y = hand_landmarks.landmark[0].y
    wrist_z = hand_landmarks.landmark[0].z

    for lm in hand_landmarks.landmark:
        landmarks.extend([
            lm.x - wrist_x,
            lm.y - wrist_y,
            lm.z - wrist_z
        ])

    return landmarks


def speak_phrase(phrase):
    global last_spoken, last_spoken_time

    current_time = time.time()

    if phrase != last_spoken and current_time - last_spoken_time > SPEAK_DELAY:
        subprocess.Popen(["say", phrase])
        last_spoken = phrase
        last_spoken_time = current_time


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        print("Camera could not be opened. Check camera permissions in System Settings.")
        return

    predicted_phrase = "No hand detected"
    confidence_text = ""

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

                    landmarks = extract_landmarks(hand_landmarks)
                    input_data = np.array(landmarks).reshape(1, -1)

                    prediction = model.predict(input_data)[0]

                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(input_data)[0]
                        confidence = max(probabilities)
                    else:
                        confidence = 1.0

                    if confidence >= 0.60:
                        predicted_phrase = prediction
                        confidence_text = f"Confidence: {confidence:.2f}"
                        speak_phrase(predicted_phrase)
                    else:
                        predicted_phrase = "Unknown sign"
                        confidence_text = f"Confidence: {confidence:.2f}"

            else:
                predicted_phrase = "No hand detected"
                confidence_text = ""

            cv2.rectangle(frame, (0, 0), (700, 120), (0, 0, 0), -1)

            cv2.putText(
                frame,
                f"Detected: {predicted_phrase}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                3
            )

            cv2.putText(
                frame,
                confidence_text,
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Press Q or ESC to quit",
                (20, 460),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("Sign Language Prototype", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == ord("Q") or key == 27:
                break

            if cv2.getWindowProperty("Sign Language Prototype", cv2.WND_PROP_VISIBLE) < 1:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()