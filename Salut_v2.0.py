import time
import os
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp

# ---------- Serial / Arduino (optional) -----------------------------------
try:
    import serial
    from serial.tools import list_ports
    HAVE_SERIAL = True
except Exception:
    HAVE_SERIAL = False
    serial = None
    list_ports = None

# ---------- Configuration --------------------------------------------------
CAM_INDEX = 0
FRAME_W, FRAME_H = 1920, 1080  # big window

ARDUINO_PORT = "/dev/cu.usbserial-210"  # <- update if needed
ARDUINO_BAUDRATE = 115200
arduino_connected = False
arduino_serial = None

CAPTURE_DIR = "captures"

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Capture button UI
BTN_W, BTN_H = 200, 60
BTN_MARGIN = 20
BTN_COLOR = (30, 30, 30)
BTN_BORDER = (200, 200, 200)
BTN_TEXT = "Capture"
BTN_TEXT_COLOR = (255, 255, 255)

# Globals used in main
button_rect = None       # (x1, y1, x2, y2)
capture_request = False  # set to True when button clicked or 'c' pressed

# ---------- MediaPipe setup -----------------------------------------------
mp_face = mp.solutions.face_detection
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


# ---------- Arduino helpers -----------------------------------------------
def list_serial_ports():
    if not HAVE_SERIAL:
        return []
    return [p.device for p in list_ports.comports()]

def connect_arduino():
    global arduino_connected, arduino_serial
    if not HAVE_SERIAL:
        print("⚠️ pyserial not installed, running without Arduino.")
        return False
    try:
        arduino_serial = serial.Serial(ARDUINO_PORT, ARDUINO_BAUDRATE, timeout=1)
        time.sleep(2)
        arduino_connected = True
        print(f"✅ Connected to Arduino on {ARDUINO_PORT}")
        return True
    except Exception as e:
        print(f"❌ Failed to connect to Arduino: {e}")
        print("Available ports:")
        for p in list_serial_ports():
            print(" ", p)
        arduino_connected = False
        arduino_serial = None
        return False

def send_led_state(on: bool):
    """Send LED_ON / LED_OFF to Arduino (if connected)."""
    if not (arduino_connected and arduino_serial):
        return
    try:
        if on:
            arduino_serial.write(b"LED_ON\n")
        else:
            arduino_serial.write(b"LED_OFF\n")
    except Exception as e:
        print("❌ Serial send error:", e)


# ---------- Helper functions ----------------------------------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def save_capture(img_bgr):
    """Save current frame to captures/ with timestamp name."""
    ensure_dir(CAPTURE_DIR)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = os.path.join(CAPTURE_DIR, f"{ts}.jpg")
    ok = cv2.imwrite(fname, img_bgr)
    if ok:
        print("💾 Saved capture to", fname)
    else:
        print("❌ Failed to save capture")

def mediapipe_box_to_pixels(rel_box, frame_w, frame_h):
    x_min = int(rel_box.xmin * frame_w)
    y_min = int(rel_box.ymin * frame_h)
    w = int(rel_box.width * frame_w)
    h = int(rel_box.height * frame_h)
    x_max = x_min + w
    y_max = y_min + h
    return x_min, y_min, x_max, y_max

def get_hand_anchor_point(landmarks, frame_w, frame_h):
    """Use index MCP (landmark 5) as hand position."""
    lm = landmarks[5]
    x = int(lm.x * frame_w)
    y = int(lm.y * frame_h)
    return x, y

def is_hand_saluting_face(hand_point, face_box, frame_w, frame_h):
    """
    More accurate salute heuristic:
    - Hand must be in a *narrow band* around the top of the head:
      from a bit above the forehead down to just below the top of the face.
    - This avoids detecting low cheek / chin positions.
    """
    hx, hy = hand_point
    fx_min, fy_min, fx_max, fy_max = face_box

    face_w = fx_max - fx_min
    face_h = fy_max - fy_min

    # Horizontal band: slightly wider than the face
    ex_min = int(fx_min - 0.15 * face_w)
    ex_max = int(fx_max + 0.15 * face_w)

    # Vertical band: around the top of the head / forehead area
    # from a bit ABOVE the top of the face to ~30% down the face height
    ex_y_min = int(fy_min - 0.30 * face_h)  # above head
    ex_y_max = int(fy_min + 0.30 * face_h)  # upper forehead

    # clamp to frame
    ex_min = max(0, ex_min)
    ex_max = min(frame_w, ex_max)
    ex_y_min = max(0, ex_y_min)
    ex_y_max = min(frame_h, ex_y_max)

    return (ex_min <= hx <= ex_max) and (ex_y_min <= hy <= ex_y_max)

# ---------- Gesture helpers (thumbs + heart) ------------------------------
def get_landmark_distance(a, b):
    return np.hypot(a.x - b.x, a.y - b.y)

def is_finger_extended(lm, tip_id, mcp_id, pip_id):
    dist_tip_to_mcp = get_landmark_distance(lm[tip_id], lm[mcp_id])
    dist_pip_to_mcp = get_landmark_distance(lm[pip_id], lm[mcp_id])
    if tip_id == 4:  # thumb
        return dist_tip_to_mcp > dist_pip_to_mcp * 1.0
    else:
        return dist_tip_to_mcp > dist_pip_to_mcp * 1.6

def fingers_extended(lm):
    thumb  = is_finger_extended(lm, 4,  2,  3)
    index  = is_finger_extended(lm, 8,  5,  6)
    middle = is_finger_extended(lm, 12, 9, 10)
    ring   = is_finger_extended(lm, 16, 13, 14)
    pinky  = is_finger_extended(lm, 20, 17, 18)
    return thumb, index, middle, ring, pinky

def _angle_wrt_vertical(ax, ay, bx, by):
    vx, vy = (bx - ax), (by - ay)
    dot = (vx * 0) + (vy * -1)   # vertical up (0,-1)
    mag = np.hypot(vx, vy) + 1e-6
    cosang = np.clip(dot / mag, -1.0, 1.0)
    return np.degrees(np.arccos(cosang))  # 0 up, 90 horizontal

def thumbs_up_confident(lm):
    """Very strict thumbs up to avoid random triggers."""
    t, i, m, r, p = fingers_extended(lm)
    # only thumb extended
    if not (t and not (i or m or r or p)):
        return False

    # index should not be too extended
    if get_landmark_distance(lm[8], lm[6]) > 0.05:
        return False

    tip = lm[4]
    mcp = lm[2]
    wrist = lm[0]

    ang = _angle_wrt_vertical(mcp.x, mcp.y, tip.x, tip.y)
    if ang > 30.0:
        return False

    # thumb pointing upward
    if not (tip.y < mcp.y and tip.y < wrist.y):
        return False

    dx = abs(tip.x - mcp.x)
    dy = abs(tip.y - mcp.y) + 1e-6
    if dx > 0.6 * dy:
        return False

    return True

def two_hand_heart_confident(L, R):
    """Two-hand heart shape detection (rough, but strict)."""
    tL, iL, mL, rL, pL = fingers_extended(L)
    tR, iR, mR, rR, pR = fingers_extended(R)

    # We want basically thumbs+index, not all fingers
    if (mL or rL or pL) or (mR or rR or pR):
        return False

    # enforce left hand really on left, right on right
    if L[0].x >= R[0].x:
        return False

    # similar vertical level
    if abs(L[0].y - R[0].y) > 0.08:
        return False

    cxL = np.mean([pt.x for pt in L])
    cxR = np.mean([pt.x for pt in R])
    if (cxR - cxL) > 0.40:
        return False

    idx_d = np.linalg.norm([L[8].x - R[8].x, L[8].y - R[8].y])
    th_d  = np.linalg.norm([L[4].x - R[4].x, L[4].y - R[4].y])
    if not (idx_d < 0.045 and th_d < 0.045):
        return False

    return True


# ---------- Simple text helpers ------------------------------------------
def put_center_top_text(img, text, y, scale=1.4, color=(255, 255, 255), thick=3):
    h, w = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
    x = (w - tw) // 2
    y = int(y + th)
    # light shadow
    cv2.putText(img, text, (x + 2, y + 2), FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)

def put_bottom_text(img, text, y_offset=10, scale=0.8, color=(255, 255, 255), thick=2):
    h, _ = img.shape[:2]
    y = h - y_offset
    cv2.putText(img, text, (20, y), FONT, scale, color, thick, cv2.LINE_AA)


# ---------- Capture button helpers ---------------------------------------
def draw_capture_button(img):
    """Draws bottom-right capture button and updates global button_rect."""
    global button_rect
    h, w = img.shape[:2]

    x2 = w - BTN_MARGIN
    y2 = h - BTN_MARGIN
    x1 = x2 - BTN_W
    y1 = y2 - BTN_H

    button_rect = (x1, y1, x2, y2)

    # background + border
    cv2.rectangle(img, (x1, y1), (x2, y2), BTN_COLOR, thickness=-1, lineType=cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1), (x2, y2), BTN_BORDER, thickness=2, lineType=cv2.LINE_AA)

    # simple camera icon (circle + rectangle)
    cx = x1 + 25
    cy = y1 + BTN_H // 2
    cv2.circle(img, (cx, cy), 12, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    cv2.rectangle(img, (cx - 10, cy - 6), (cx + 10, cy + 6), (255, 255, 255), 2, lineType=cv2.LINE_AA)

    # text
    (tw, th), _ = cv2.getTextSize(BTN_TEXT, FONT, 0.8, 2)
    tx = x1 + 50
    ty = y1 + (BTN_H + th) // 2 - 3
    cv2.putText(img, BTN_TEXT, (tx, ty), FONT, 0.8, BTN_TEXT_COLOR, 2, cv2.LINE_AA)

def on_mouse(event, mx, my, flags, userdata):
    """Mouse callback to detect clicks on capture button."""
    global capture_request
    if event == cv2.EVENT_LBUTTONDOWN and button_rect is not None:
        x1, y1, x2, y2 = button_rect
        if x1 <= mx <= x2 and y1 <= my <= y2:
            capture_request = True


# ---------- Main ----------------------------------------------------------
def main():
    global arduino_serial, capture_request

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        print("❌ Could not open camera")
        return

    print("🎥 Camera initialized successfully")
    if not connect_arduino():
        print("⚠️ Running without Arduino connection")

    saluting = False
    raw_salute = False
    raw_change_time = 0.0
    STATE_COOLDOWN = 0.3  # seconds to confirm salute

    # thumbs / heart UI timers
    like_until = 0.0
    heart_until = 0.0
    like_streak = 0
    heart_streak = 0

    window_name = "Salute Mode"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    with mp_face.FaceDetection(
        model_selection=0,
        min_detection_confidence=0.6
    ) as face_detection, mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=4,   # detect multiple hands
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    ) as hands:

        print("▶ Salute mode running:")
        print("   - Detects multiple FACES and HANDS")
        print("   - Salute (hand near forehead) = LEDs ON + 'Happy Independence Day' + auto capture")
        print("   - Thumbs up → 'Thumbs up received'")
        print("   - Two-hand heart → 'RMC loves you too!'")
        print("   - Press 'c' to capture manually, 'q' to quit")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame grab failed")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # --- Detect faces (multiple) ---
            face_results = face_detection.process(rgb)
            faces = []
            if face_results.detections:
                for i, detection in enumerate(face_results.detections):
                    rel_box = detection.location_data.relative_bounding_box
                    fx_min, fy_min, fx_max, fy_max = mediapipe_box_to_pixels(rel_box, w, h)
                    faces.append((fx_min, fy_min, fx_max, fy_max))
                    cv2.rectangle(frame, (fx_min, fy_min), (fx_max, fy_max), (0, 255, 255), 2)
                    cv2.putText(frame, f"FACE {i+1}", (fx_min, fy_min - 10),
                                FONT, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

            # --- Detect hands (multi) ---
            hand_results = hands.process(rgb)
            multi_hands = hand_results.multi_hand_landmarks or []
            hand_saluting_now = False

            # ---------- thumbs up / heart detection ----------
            now = time.time()

            if len(multi_hands) == 1:
                lms = multi_hands[0].landmark
                if thumbs_up_confident(lms):
                    like_streak += 1
                    if like_streak >= 4:
                        like_until = now + 1.2
                        like_streak = 0
                else:
                    like_streak = 0
                heart_streak = 0

            elif len(multi_hands) >= 2:
                # pick two hands: left & right by x-center
                centers = [(np.mean([p.x for p in hl.landmark]), idx)
                           for idx, hl in enumerate(multi_hands)]
                centers.sort(key=lambda t: t[0])
                L = multi_hands[centers[0][1]].landmark
                R = multi_hands[centers[1][1]].landmark

                if two_hand_heart_confident(L, R):
                    heart_streak += 1
                    if heart_streak >= 6:
                        heart_until = now + 1.6
                        heart_streak = 0
                else:
                    heart_streak = 0
                like_streak = 0
            else:
                like_streak = 0
                heart_streak = 0

            # ---------- Salute detection per hand ----------
            for hand_landmarks in multi_hands:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                ax, ay = get_hand_anchor_point(hand_landmarks.landmark, w, h)
                cv2.circle(frame, (ax, ay), 6, (0, 255, 0), -1)

                if faces:
                    # choose the closest face horizontally to this hand
                    best_face = min(
                        faces,
                        key=lambda fb: abs(ax - (fb[0] + fb[2]) // 2)
                    )
                    if is_hand_saluting_face((ax, ay), best_face, w, h):
                        hand_saluting_now = True
                        fx_min, fy_min, fx_max, fy_max = best_face
                        face_cx = (fx_min + fx_max) // 2
                        face_cy = (fy_min + fy_max) // 2
                        cv2.line(frame, (face_cx, face_cy), (ax, ay), (0, 255, 0), 2)
                        cv2.putText(frame,
                                    "SALUTE POSITION",
                                    (int(fx_min), int(fy_max) + 25),
                                    FONT, 0.7,
                                    (0, 255, 0),
                                    2,
                                    cv2.LINE_AA)

            # --- Debounce salute state ---
            if hand_saluting_now != raw_salute:
                raw_salute = hand_saluting_now
                raw_change_time = now

            if now - raw_change_time > STATE_COOLDOWN:
                if saluting != raw_salute:
                    saluting = raw_salute
                    send_led_state(saluting)
                    if saluting:
                        # auto capture when salute confirmed
                        save_capture(frame)

            # ---------- UI Text ----------
            if saluting:
                put_center_top_text(
                    frame,
                    "HAPPY INDEPENDENCE DAY",
                    y=30,
                    scale=2.0,
                    color=(0, 0, 200),
                    thick=4
                )
            else:
                put_center_top_text(
                    frame,
                    "SALUTE TO LIGHT THE FLAG",
                    y=30,
                    scale=1.6,
                    color=(255, 255, 255),
                    thick=3
                )

            # thumbs up / heart overlays
            if now < like_until:
                put_center_top_text(
                    frame,
                    "Thumbs up received",
                    y=150,
                    scale=1.2,
                    color=(0, 255, 255),
                    thick=3
                )
            if now < heart_until:
                put_center_top_text(
                    frame,
                    "RMC loves you too!",
                    y=210,
                    scale=1.2,
                    color=(0, 0, 255),
                    thick=3
                )

            # hint
            if not faces:
                hint = "Show your FACE to the camera"
            else:
                hint = "Raise your hand to the UPPER SIDE of your head to salute"
            put_bottom_text(frame, hint, y_offset=40, scale=0.9, color=(255, 255, 255))

            # stats line
            stats = f"Faces: {len(faces)}   Hands: {len(multi_hands)}"
            cv2.putText(frame, stats, (20, 40), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

            status = "Arduino: connected" if arduino_connected else "Arduino: not connected"
            put_bottom_text(
                frame,
                status,
                y_offset=10,
                scale=0.7,
                color=(0, 255, 0) if arduino_connected else (200, 200, 200)
            )

            # Draw capture button (bottom-right)
            draw_capture_button(frame)

            # If capture requested (button click or 'c')
            if capture_request:
                save_capture(frame)
                capture_request = False

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("c"):
                capture_request = True

    # Cleanup
    if arduino_serial:
        try:
            arduino_serial.close()
        except Exception:
            pass
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()