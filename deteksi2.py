import cv2
import mediapipe as mp
import pyttsx3
import time

engine = pyttsx3.init()
engine.setProperty('rate', 165)  # kecepatan bicara

voices = engine.getProperty('voices')
for v in voices:
    if "indones" in v.name.lower():
        engine.setProperty('voice', v.id)

def speak(text):
    engine.stop()         
    engine.say(text)
    engine.runAndWait()

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
face_mesh = mp_face.FaceMesh(refine_landmarks=True, max_num_faces=1)

cap = cv2.VideoCapture(0)

last_eye_speak = 0
last_finger_speak = 0

def eye_ratio(landmarks):
    # Mata kiri
    top = (landmarks[159].y + landmarks[145].y) / 2
    bottom = (landmarks[23].y + landmarks[24].y) / 2
    left = landmarks[130].y
    right = landmarks[243].y

    return abs(top - bottom) / abs(left - right)

while True:
    ret, img = cap.read()
    if not ret:
        break

    img = cv2.flip(img, 1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    face_result = face_mesh.process(rgb)
    hand_result = hands.process(rgb)

    now = time.time()

    # ---------------- MATA ----------------
    if face_result.multi_face_landmarks:
        face = face_result.multi_face_landmarks[0]
        landmarks = face.landmark

        ratio = eye_ratio(landmarks)

        # threshold lebih besar -> lebih akurat
        if ratio < 0.035:  
            if now - last_eye_speak > 3:
                speak("Kamu sedang menutup mata, sepertinya kamu ketiduran")
                last_eye_speak = now

        mp_draw.draw_landmarks(img, face, mp_face.FACEMESH_CONTOURS)

    # ---------------- TANGAN ----------------
    if hand_result.multi_hand_landmarks:
        for hand, handedness in zip(hand_result.multi_hand_landmarks,
                                    hand_result.multi_handedness):

            landmarks = hand.landmark
            fingers = 0
            finger_tips = [8, 12, 16, 20]

            label = handedness.classification[0].label

            # jempol
            if label == "Right":
                if landmarks[4].x > landmarks[3].x:
                    fingers += 1
            else:
                if landmarks[4].x < landmarks[3].x:
                    fingers += 1

            for tip in finger_tips:
                if landmarks[tip].y < landmarks[tip - 2].y:
                    fingers += 1

            cv2.putText(img, f"Jari: {fingers}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 2)

            if fingers == 5 and now - last_finger_speak > 3:
                speak("Hai, apa kabar kamu?")
                last_finger_speak = now

            mp_draw.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Deteksi Mata & Tangan", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
