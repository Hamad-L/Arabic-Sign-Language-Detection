import threading
import time
import collections
import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, jsonify, render_template

from inference_utils import ARSLPredictor

MODEL_PATH        = "models/arsl_cnn.pth"
HOST              = "0.0.0.0"
PORT              = 5000
MIN_DET_CONF      = 0.7
MIN_TRACK_CONF    = 0.6
HAND_PAD          = 30
MIN_CROP_SIZE     = 60
SMOOTH_N          = 15
CONFIDENCE_THRESH = 0.70
STABLE_FRAMES     = 8
COOLDOWN_SEC      = 0.5

ARABIC_LABELS = {
    "ain":   "ع", "al":    "ال", "aleff": "ا", "bb":    "ب",
    "dal":   "د", "dhad":  "ض", "dhal":  "ذ", "fa":    "ف",
    "gaaf":  "ق", "ghain": "غ", "ha":    "ح", "haa":   "ه",
    "jeem":  "ج", "kaaf":  "ك", "khaa":  "خ", "la":    "لا",
    "laam":  "ل", "meem":  "م", "nun":   "ن", "ra":    "ر",
    "saad":  "ص", "seen":  "س", "sheen": "ش", "ta":    "ط",
    "taa":   "ت", "thaa":  "ث", "thal":  "ظ", "toot":  "ت",
    "waw":   "و", "ya":    "ي", "yaa":   "ي", "zay":   "ز",
}

state_lock    = threading.Lock()
current_state = {"label": "", "arabic": "", "conf": 0.0, "hand": False}
latest_frame  = None
frame_lock    = threading.Lock()

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/current_letter")
def current_letter():
    with state_lock:
        return jsonify(dict(current_state))


def get_hand_bbox(hand_landmarks, frame_h, frame_w):
    xs = [lm.x * frame_w for lm in hand_landmarks.landmark]
    ys = [lm.y * frame_h for lm in hand_landmarks.landmark]
    x1 = max(0,       int(min(xs)) - HAND_PAD)
    y1 = max(0,       int(min(ys)) - HAND_PAD)
    x2 = min(frame_w, int(max(xs)) + HAND_PAD)
    y2 = min(frame_h, int(max(ys)) + HAND_PAD)
    return x1, y1, x2, y2


def predict_best(arsl, crop):
    label_orig, conf_orig = arsl.predict(crop)
    label_flip, conf_flip = arsl.predict(cv2.flip(crop, 1))
    return (label_orig, conf_orig) if conf_orig >= conf_flip else (label_flip, conf_flip)


def detection_loop():
    global latest_frame

    arsl        = ARSLPredictor(MODEL_PATH)
    mp_hands    = mp.solutions.hands
    mp_drawing  = mp.solutions.drawing_utils
    hands_model = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=MIN_DET_CONF,
        min_tracking_confidence=MIN_TRACK_CONF,
    )

    pred_buffer      = collections.deque(maxlen=SMOOTH_N)
    conf_buffer      = collections.deque(maxlen=SMOOTH_N)
    confirmed_label  = ""
    confirmed_arabic = ""
    confirmed_conf   = 0.0
    last_update_time = 0.0

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    print(f"[Detection] Running. Open http://localhost:{PORT} in your browser.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame     = cv2.flip(frame, 1)
        h, w, _   = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results   = hands_model.process(rgb_frame)

        hand_detected = False

        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 220, 120), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(180, 0, 255), thickness=2),
                )

                x1, y1, x2, y2 = get_hand_bbox(hand_lms, h, w)
                crop = frame[y1:y2, x1:x2]

                if crop.shape[0] < MIN_CROP_SIZE or crop.shape[1] < MIN_CROP_SIZE:
                    continue

                hand_detected = True
                label, conf = predict_best(arsl, crop)

                if conf >= CONFIDENCE_THRESH:
                    pred_buffer.append(label)
                    conf_buffer.append(conf)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 120), 2)

        now = time.time()
        if (len(pred_buffer) >= STABLE_FRAMES and now - last_update_time >= COOLDOWN_SEC):
            candidate = max(set(pred_buffer), key=list(pred_buffer).count)
            votes     = list(pred_buffer).count(candidate)
            if votes >= STABLE_FRAMES:
                avg_conf = sum(c for l, c in zip(pred_buffer, conf_buffer)
                               if l == candidate) / max(votes, 1)
                confirmed_label  = candidate
                confirmed_arabic = ARABIC_LABELS.get(candidate, candidate)
                confirmed_conf   = avg_conf
                last_update_time = now

        if not hand_detected:
            pred_buffer.clear()
            conf_buffer.clear()
            confirmed_label = ""

        with state_lock:
            current_state["label"]  = confirmed_label
            current_state["arabic"] = confirmed_arabic
            current_state["conf"]   = round(confirmed_conf, 3)
            current_state["hand"]   = hand_detected

        with frame_lock:
            latest_frame = frame.copy()


def generate_frames():
    while True:
        with frame_lock:
            frame = latest_frame
        if frame is None:
            time.sleep(0.03)
            continue
        ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        time.sleep(0.03)


if __name__ == "__main__":
    t = threading.Thread(target=detection_loop, daemon=True)
    t.start()
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
