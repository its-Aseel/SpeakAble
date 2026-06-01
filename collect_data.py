# This file uses webcam and saves landmark data for each phrase

import cv2
import mediapipe as mp
import csv
import os
from collections import Counter

DATA_DIR = "data"
CSV_FILE = os.path.join(DATA_DIR, "sign_data.csv")

PHRASES = ["Hello", "Yes", "No", "Thank you"]

os.makedirs(DATA_DIR, exist_ok=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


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


def load_sample_counts():
    counts = Counter()

    if not os.path.exists(CSV_FILE):
        return counts

    with open(CSV_FILE, mode="r", newline="") as file:
        reader = csv.reader(file)
        next(reader, None)  # skip header

        for row in reader:
            if row:
                label = row[0]
                counts[label] += 1

    return counts


def save_sample(label, landmarks):
    file_exists = os.path.isfile(CSV_FILE)

    with open(CSV_FILE, mode="a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            header = ["label"] + [f"point_{i}" for i in range(63)]
            writer.writerow(header)

        writer.writerow([label] + landmarks)


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        print("Camera could not be opened. Check camera permissions in System Settings.")
        return

    current_label_index = 0
    current_label = PHRASES[current_label_index]

    sample_counts = load_sample_counts()

    print("Controls:")
    print("Press 1, 2, 3, or 4 to choose phrase.")
    print("Press S to save a sample.")
    print("Press Q to quit.")
    print()
    print("Phrases:")
    for i, phrase in enumerate(PHRASES):
        print(f"{i + 1}: {phrase}")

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

            landmarks = None

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )
                    landmarks = extract_landmarks(hand_landmarks)

            current_count = sample_counts[current_label]

            cv2.putText(
                frame,
                f"Current phrase: {current_label}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Total samples for {current_label}: {current_count}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Press S to save | 1-4 to change phrase | Q to quit",
                (20, 450),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("Collect Sign Data", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key in [ord("1"), ord("2"), ord("3"), ord("4")]:
                current_label_index = int(chr(key)) - 1
                current_label = PHRASES[current_label_index]
                print(f"Selected phrase: {current_label}")
                print(f"Current total samples: {sample_counts[current_label]}")

            elif key == ord("s"):
                if landmarks is not None:
                    save_sample(current_label, landmarks)
                    sample_counts[current_label] += 1
                    print(f"Saved sample for {current_label}. Total: {sample_counts[current_label]}")
                else:
                    print("No hand detected. Try again.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()