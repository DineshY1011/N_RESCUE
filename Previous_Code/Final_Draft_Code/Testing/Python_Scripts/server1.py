import cv2
import base64
import threading
import time
from flask import Flask, Response, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import requests

RADAR_URL = "http://192.168.4.3/get"  # ESP8266 IP

consecutive_hits = 0
radar_distance = 400.0

# ============ CONFIG ============
ESP32_STREAM = "http://192.168.4.1:81/stream"
FLASK_PORT   = 5000

# ============ GLOBALS ============
app = Flask(__name__)
CORS(app)

model = YOLO("yolov8n.pt")

latest_frame_jpg  = None
latest_frame_b64  = ""
latest_confidence = 0.0
detection_log     = []
lock = threading.Lock()

# ============ HELPERS ============
RADAR_MAX = 300.0   # sensor max range in cm

W_YOLO  = 0.6
W_RADAR = 0.4

# Distance → radar confidence score (0.0–1.0)
# < 75 cm  : score = 1.0  (VERY HIGH — human very close)
# 76–120   : HIGH
# 121–180  : MODERATE
# 181–250  : LOW
# > 250    : NO PRESENCE
def radar_conf_from_distance(dist):
    if dist < 75:
        return 1.0
    elif dist <= 120:
        # 120 → 0.70,  76 → ~0.99  (linear within HIGH band)
        return 0.70 + 0.29 * (1 - (dist - 75) / (120 - 75))
    elif dist <= 180:
        # 180 → 0.50,  121 → ~0.69
        return 0.50 + 0.20 * (1 - (dist - 120) / (180 - 120))
    elif dist <= 250:
        # 250 → 0.30,  181 → ~0.49
        return 0.30 + 0.20 * (1 - (dist - 180) / (250 - 180))
    else:
        # 250–300 → 0.00–0.29  (NO PRESENCE zone)
        return max(0.0, 0.30 * (1 - (dist - 250) / (RADAR_MAX - 250)))

def fused_score_from(yolo_conf, dist):
    return min(1.0, (W_YOLO * yolo_conf) + (W_RADAR * radar_conf_from_distance(dist)))

def classify_presence(score):
    # Thresholds calibrated for W_YOLO=0.6, W_RADAR=0.4, RADAR_MAX=300 cm
    # < 75 cm radar always yields radar_conf=1.0 (VERY HIGH zone when yolo confirms)
    if score < 0.10:
        return "NO HUMAN PRESENCE"
    elif score < 0.22:
        return "LOW HUMAN PRESENCE"
    elif score < 0.38:
        return "MODERATE HUMAN PRESENCE"
    elif score < 0.58:
        return "HIGH HUMAN PRESENCE"
    else:
        return "VERY HIGH HUMAN PRESENCE"

# ============ RADAR THREAD ============
def radar_loop():
    global radar_distance
    while True:
        try:
            r = requests.get(RADAR_URL, timeout=0.1)
            radar_distance = float(r.text)
        except:
            radar_distance = 400.0
        time.sleep(0.05)  # 20 Hz polling

# ============ DETECTION THREAD ============
def detection_loop():
    global latest_frame_jpg, latest_frame_b64
    global latest_confidence, detection_log
    global consecutive_hits

    cap = cv2.VideoCapture(ESP32_STREAM, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print("[ERROR] Cannot open ESP32 stream")
        return

    print("[INFO] Stream opened. YOLOv8n running...")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame not received...")
            time.sleep(0.1)
            continue

        # Detect only PERSON (class 0)
        results = model(frame, imgsz=320, classes=[0], verbose=False)
        annotated = results[0].plot()

        boxes = results[0].boxes
        confidences = []
        log_entries = []

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                conf = float(box.conf[0])
                confidences.append(conf)
                log_entries.append(
                    f"[{time.strftime('%H:%M:%S')}] PERSON — conf: {conf:.2f}"
                )

        avg_conf        = max(confidences) if confidences else 0.0
        current_radar   = radar_distance
        score           = fused_score_from(avg_conf, current_radar)

        # Temporal filtering
        THRESHOLD        = 0.75
        REQUIRED_FRAMES  = 3
        if score > THRESHOLD:
            consecutive_hits += 1
        else:
            consecutive_hits = 0

        human_detected  = consecutive_hits >= REQUIRED_FRAMES
        presence_level  = classify_presence(score)
        if human_detected:
            presence_level = "CONFIRMED — " + presence_level

        print(
            "YOLO:", round(avg_conf, 2),
            "| Radar(cm):", current_radar,
            "| RadarConf:", round(radar_conf_from_distance(current_radar), 2),
            "| Fused:", round(score, 2),
            "| Presence:", presence_level,
            "| Confirmed:", human_detected
        )

        # Encode frame
        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        jpg_bytes = buf.tobytes()
        b64 = base64.b64encode(jpg_bytes).decode("utf-8")

        with lock:
            latest_frame_jpg  = jpg_bytes
            latest_frame_b64  = b64
            latest_confidence = avg_conf
            if log_entries:
                detection_log = (log_entries + detection_log)[:100]

# ============ ROUTES ============

@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            with lock:
                frame = latest_frame_jpg
            if frame:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.03)
    return Response(generate(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/events")
def events():
    def stream():
        while True:
            with lock:
                dist  = radar_distance
                conf  = latest_confidence
                score = fused_score_from(conf, dist)
                data  = {
                    "frame":          latest_frame_b64,
                    "confidence":     round(conf * 100, 1),
                    "radar_distance": round(dist, 1),
                    "fused_score":    round(score, 3),
                    "presence_level": classify_presence(score),
                    "log":            detection_log[:20]
                }
            import json
            yield f"data: {json.dumps(data)}\n\n"
            time.sleep(0.1)
    return Response(stream(),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache"})

@app.route("/stats")
def stats():
    with lock:
        dist  = radar_distance
        conf  = latest_confidence
        score = fused_score_from(conf, dist)
        return jsonify({
            "confidence":     round(conf * 100, 1),          # 0–100 for YOLO overlay
            "radar_distance": round(dist, 1),                 # cm  → feeds RADAR waveform/gauge
            "fused_score":    round(score, 3),                # 0–1 → feeds Human Presence figure
            "presence_level": classify_presence(score),       # label string
            "log":            detection_log[:20]
        })

@app.route("/status")
def status():
    return jsonify({"status": "running"})

# ============ MAIN ============
if __name__ == "__main__":
    threading.Thread(target=radar_loop, daemon=True).start()
    threading.Thread(target=detection_loop, daemon=True).start()

    print(f"[INFO] Backend running at http://localhost:{FLASK_PORT}")
    app.run(host="0.0.0.0", port=FLASK_PORT, threaded=True)