import argparse
import collections
import time
import os

import cv2
import mediapipe as mp
import numpy as np
from PIL import ImageFont, ImageDraw, Image
import arabic_reshaper
from bidi.algorithm import get_display

from inference_utils import ARSLPredictor

WINDOW_NAME              = "Arabic Sign Language - Hand Tracking"
FONT_CV                  = cv2.FONT_HERSHEY_SIMPLEX
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE  = 0.6
HAND_PAD                 = 30
MIN_CROP_SIZE            = 60

SMOOTH_N          = 15
CONFIDENCE_THRESH = 0.70
STABLE_FRAMES     = 8
COOLDOWN_SEC      = 0.5

ARABIC_FONT_PATH = os.path.join("fonts", "arabic.ttf")
ARABIC_FONT_SIZE = 64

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


def load_arabic_font(size=ARABIC_FONT_SIZE):
    if os.path.exists(ARABIC_FONT_PATH):
        return ImageFont.truetype(ARABIC_FONT_PATH, size)
    for path in ["C:/Windows/Fonts/tahoma.ttf",
                 "C:/Windows/Fonts/arial.ttf",
                 "C:/Windows/Fonts/arialbd.ttf"]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()

ARABIC_FONT = load_arabic_font()


def put_arabic_text(frame, text, x, y, font_color=(0, 255, 0), font=None):
    if font is None:
        font = ARABIC_FONT
    reshaped  = arabic_reshaper.reshape(text)
    bidi_text = get_display(reshaped)
    pil_img   = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw      = ImageDraw.Draw(pil_img)
    rgb_color = (font_color[2], font_color[1], font_color[0])
    draw.text((x, y), bidi_text, font=font, fill=rgb_color)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def draw_label_bar(frame, english, arabic, conf):
    h, w = frame.shape[:2]
    bar_y = h - 90
    cv2.rectangle(frame, (0, bar_y), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, f"{english}  {conf:.0%}",
                (15, h - 15), FONT_CV, 1.1, (200, 200, 200), 2)
    frame = put_arabic_text(frame, arabic, x=w - 120, y=bar_y + 5, font_color=(0, 255, 0))
    return frame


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


def draw_fps(frame, fps):
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), FONT_CV, 0.7, (255, 255, 0), 2)


def main(model_path: str):
    mp_hands    = mp.solutions.hands
    mp_drawing  = mp.solutions.drawing_utils
    hands_model = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )

    arsl        = ARSLPredictor(model_path)
    pred_buffer = collections.deque(maxlen=SMOOTH_N)
    conf_buffer = collections.deque(maxlen=SMOOTH_N)

    confirmed_label  = ""
    confirmed_arabic = ""
    confirmed_conf   = 0.0
    last_update_time = 0.0

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    prev_time = time.time()
    print("Running - press q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _   = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results   = hands_model.process(rgb_frame)

        hand_detected = False

        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0),   thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(255, 0, 255), thickness=2),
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

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{conf:.0%}", (x1, y2 + 20), FONT_CV, 0.6, (200, 200, 200), 1)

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

        if confirmed_label:
            frame = draw_label_bar(frame, confirmed_label, confirmed_arabic, confirmed_conf)

        now2 = time.time()
        draw_fps(frame, 1.0 / (now2 - prev_time + 1e-9))
        prev_time = now2

        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/arsl_cnn.pth")
    args = parser.parse_args()
    main(args.model)
