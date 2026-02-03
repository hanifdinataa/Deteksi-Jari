import cv2
import mediapipe as mp
import pyttsx3

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
engine = pyttsx3.init()

cap = cv2.VideoCapture(0)
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
last_count = -1

while True:
    success, img = cap.read()
    if not success:
        print("Kamera tidak terdeteksi.")
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = hand_landmarks.landmark
            finger_tips = [8, 12, 16, 20]
            finger_count = 0

            # Tentukan apakah tangan kanan atau kiri
            hand_label = handedness.classification[0].label  # 'Left' atau 'Right'

            # --- Logika jempol ---
            if hand_label == 'Right':
                if landmarks[4].x > landmarks[3].x:
                    finger_count += 1
            else:  # tangan kiri
                if landmarks[4].x < landmarks[3].x:
                    finger_count += 1

            # --- Logika empat jari lainnya ---
            for tip in finger_tips:
                if landmarks[tip].y < landmarks[tip - 2].y:
                    finger_count += 1

            # Tampilkan hasil
            cv2.putText(img, f'Jari: {finger_count}', (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)

            # --- Pesan suara berdasarkan jari ---
            if finger_count != last_count:
                if finger_count == 1:
                    engine.say("Hello")
                elif finger_count == 2:
                    engine.say("My name is Hanif Dinata")
                else:
                    engine.say(str(finger_count))
                engine.runAndWait()
                last_count = finger_count

    cv2.imshow("Deteksi Tangan", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
