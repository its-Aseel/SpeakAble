# SpeakAble - Sign Language Detection Prototype

SpeakAble is a simple computer vision prototype that uses a webcam to detect basic sign language gestures and convert them into text and speech.

The current version detects four phrases:

1. Hello
2. Yes
3. No
4. Thank you

---

## How the Program Works

1. `collect_data.py` collects hand landmark data from the webcam.
2. The collected data is saved in `data/sign_data.csv`.
3. `train_model.py` trains a machine learning model using the saved data.
4. The trained model is saved in `model/sign_model.pkl`.
5. `app.py` uses the webcam to detect signs in real time.
6. The detected sign is displayed as text and spoken aloud.

---

## Technologies Used

- Python
- OpenCV
- MediaPipe
- scikit-learn
- pandas
- NumPy
- joblib
- macOS `say` command

---

## Project Structure

```text
SpeakAble/
│
├── collect_data.py
├── train_model.py
├── app.py
│
├── data/
│   └── sign_data.csv
│
└── model/
    └── sign_model.pkl
```

---

## Setup

### 1. Open the Project Folder

```bash
cd SpeakAble
```

### 2. Install Required Packages

```bash
python3 -m pip install opencv-python mediapipe scikit-learn pandas numpy joblib
```

---

## Step 1: Collect Training Data

Run:

```bash
python3 collect_data.py
```

Controls:

```text
1 = Hello
2 = Yes
3 = No
4 = Thank you
S = Save sample
Q = Quit
```

For each phrase:

1. Press the number for the phrase.
2. Show the gesture to the camera.
3. Press `S` to save a sample.
4. Move your hand slightly and save more samples.
5. Collect about 80-120 samples for each phrase.

The data will be saved in:

```text
data/sign_data.csv
```

---

## Step 2: Train the Model

Run:

```bash
python3 train_model.py
```

This trains the model and saves it in:

```text
model/sign_model.pkl
```

---

## Step 3: Run the Application

Run:

```bash
python3 app.py
```

The application will:

- Open the webcam
- Detect your hand
- Predict the sign
- Display the detected phrase
- Speak the detected phrase aloud

To quit, press:

```text
Q
```

or:

```text
ESC
```

---

## Demo Instructions

1. Run the app:

```bash
python3 app.py
```

2. Show one of the trained gestures to the camera.
3. The detected phrase will appear on the screen.
4. The computer will say the detected phrase out loud.
5. Repeat with the other gestures.

---

## Notes

This project is a prototype. It recognizes custom hand gestures using hand landmark positions. It does not fully translate sign language.

For best results:

- Use good lighting
- Keep your hand clearly visible
- Use a plain background
- Collect similar amounts of data for each phrase
- Make the gestures different from each other

---

## Supported Phrases

| Number | Phrase |
|---|---|
| 1 | Hello |
| 2 | Yes |
| 3 | No |
| 4 | Thank you |