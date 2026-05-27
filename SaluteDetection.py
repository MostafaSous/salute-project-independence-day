import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)

def distance(p1, p2):
    return math.dist((p1.x, p1.y), (p2.x, p2.y))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            # Key landmarks
            wrist = handLms.landmark[0]
            index_mcp = handLms.landmark[5]     # base of index finger
            middle_mcp = handLms.landmark[9]
            pinky_mcp = handLms.landmark[17]
            index_tip = handLms.landmark[8]
            pinky_tip = handLms.landmark[20]

            # --- SALUTE CONDITIONS ---
            
            # 1. Hand raised (wrist lower than fingertips)
            raised = wrist.y > index_tip.y and wrist.y > pinky_tip.y

            # 2. Fingers straight (tip far from MCP)
            index_straight = distance(index_tip, index_mcp) > 0.12
            pinky_straight = distance(pinky_tip, pinky_mcp) > 0.12

            # 3. Fingers together (index tip close to middle)
            fingers_together = distance(index_tip, pinky_tip) < 0.25

            # 4. Hand near forehead (roughly top-left region)
            near_head = index_tip.y < 0.40  # upper screen area

            if raised and index_straight and pinky_straight and fingers_together and near_head:
                cv2.putText(frame, "SALUTE!", (50, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)
                print("SALUTE detected!")

    cv2.imshow("Salute Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()