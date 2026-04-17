import cv2
import base64
import threading
import time
from flask import Flask, Response, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import requests

RADAR_URL    = "http://192.168.4.3/get"
ESP32_STREAM = "http://192.168.4.1:81/stream"
FLASK_PORT   = 5000

app = Flask(__name__)
CORS(app)
model = YOLO("yolov8n.pt")

latest_frame_jpg  = None
latest_frame_b64  = ""
latest_confidence = 0.0
latest_fused      = 0.0
latest_presence   = "NO HUMAN PRESENCE"
detection_log     = []
lock              = threading.Lock()
consecutive_hits  = 0
radar_distance    = 400.0

def classify_presence(score):
    if score < 0.15: return "NO HUMAN PRESENCE"
    if score < 0.30: return "LOW HUMAN PRESENCE"
    if score < 0.50: return "MODERATE HUMAN PRESENCE"
    if score < 0.70: return "HIGH HUMAN PRESENCE"
    return "VERY HIGH HUMAN PRESENCE"

def radar_loop():
    global radar_distance
    while True:
        try:
            r = requests.get(RADAR_URL, timeout=0.1)
            radar_distance = float(r.text)
        except:
            radar_distance = 400.0
        time.sleep(0.05)

def detection_loop():
    global latest_frame_jpg, latest_frame_b64, latest_confidence
    global latest_fused, latest_presence, detection_log, consecutive_hits

    cap = cv2.VideoCapture(ESP32_STREAM, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print("[ERROR] Cannot open ESP32 stream"); return
    print("[INFO] Stream opened. YOLOv8n running...")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1); continue

        results   = model(frame, imgsz=320, classes=[0], verbose=False)
        annotated = results[0].plot()
        boxes     = results[0].boxes
        confidences, log_entries = [], []

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                conf = float(box.conf[0])
                confidences.append(conf)
                log_entries.append(f"[{time.strftime('%H:%M:%S')}] PERSON — conf: {conf:.2f}")

        avg_conf    = max(confidences) if confidences else 0.0
        radar_conf  = max(0.0, min(1.0, 1.0 - (radar_distance / 400.0)))
        fused_score = (0.6 * avg_conf) + (0.4 * radar_conf)

        if fused_score > 0.75:
            consecutive_hits += 1
        else:
            consecutive_hits = 0

        human_confirmed = consecutive_hits >= 3
        presence_level  = classify_presence(fused_score)
        if human_confirmed:
            presence_level = "CONFIRMED — " + presence_level

        print(f"YOLO:{avg_conf:.2f} | Radar:{radar_distance}cm | Fused:{fused_score:.2f} | {presence_level}")

        _, buf    = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        jpg_bytes = buf.tobytes()

        with lock:
            latest_frame_jpg  = jpg_bytes
            latest_frame_b64  = base64.b64encode(jpg_bytes).decode("utf-8")
            latest_confidence = avg_conf
            latest_fused      = fused_score        # <-- exposed
            latest_presence   = presence_level     # <-- exposed
            if log_entries:
                detection_log = (log_entries + detection_log)[:100]

@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            with lock: frame = latest_frame_jpg
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.03)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/stats")
def stats():
    with lock:
        return jsonify({
            "confidence":     round(latest_confidence * 100, 1),
            "fused_score":    round(latest_fused, 4),       # <-- NEW
            "presence_level": latest_presence,              # <-- NEW
            "log":            detection_log[:20],
        })

@app.route("/events")
def events():
    def stream():
        import json
        while True:
            with lock:
                data = {
                    "frame": latest_frame_b64,
                    "confidence": round(latest_confidence * 100, 1),
                    "fused_score": round(latest_fused, 4),
                    "presence_level": latest_presence,
                    "log": detection_log[:20],
                }
            yield f"data: {json.dumps(data)}\n\n"
            time.sleep(0.1)
    return Response(stream(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})

@app.route("/status")
def status():
    return jsonify({"status": "running"})

if __name__ == "__main__":
    threading.Thread(target=radar_loop,     daemon=True).start()
    threading.Thread(target=detection_loop, daemon=True).start()
    print(f"[INFO] Backend running at http://localhost:{FLASK_PORT}")
    app.run(host="0.0.0.0", port=FLASK_PORT, threaded=True)