import cv2
import base64
import threading
import time
from flask import Flask, Response, jsonify
from flask_cors import CORS
from ultralytics import YOLO

# ============ CONFIG ============
ESP32_STREAM = "http://192.168.4.1:81/stream"
FLASK_PORT   = 5000

# ============ GLOBALS ============
app   = Flask(__name__)
CORS(app)
model = YOLO("yolov8n-pose.pt")

latest_frame_jpg  = None   # annotated JPEG bytes
latest_frame_b64  = ""     # base64 string for SSE
detection_log     = []     # list of log strings
latest_confidence = 0.0
lock = threading.Lock()

# ============ CAPTURE + DETECT THREAD ============
def detection_loop():
    global latest_frame_jpg, latest_frame_b64, latest_confidence, detection_log

    cap = cv2.VideoCapture(ESP32_STREAM, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print("[ERROR] Cannot open ESP32-CAM stream")
        return

    print("[INFO] Stream opened, detection running...")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame not received, retrying...")
            time.sleep(0.1)
            continue

        results = model(frame, imgsz=320, verbose=False)
        annotated = results[0].plot()

        # Collect confidence scores
        boxes = results[0].boxes
        confidences = []
        log_entries = []

        if boxes is not None and len(boxes) > 0:
            for i, box in enumerate(boxes):
                conf = float(box.conf[0])
                cls  = int(box.cls[0])
                name = model.names[cls]
                confidences.append(conf)
                log_entries.append(
                    f"[{time.strftime('%H:%M:%S')}] {name} — conf: {conf:.2f}"
                )

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

        # Encode frame to JPEG → base64
        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        jpg_bytes = buf.tobytes()
        b64 = base64.b64encode(jpg_bytes).decode("utf-8")

        with lock:
            latest_frame_jpg  = jpg_bytes
            latest_frame_b64  = b64
            latest_confidence = avg_conf
            if log_entries:
                detection_log = (log_entries + detection_log)[:100]  # keep last 100


# ============ ROUTES ============

# MJPEG stream (optional, for <img> tag use)
@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            with lock:
                frame = latest_frame_jpg
            if frame:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.033)
    return Response(generate(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

# Server-Sent Events — pushes frame + stats to dashboard
@app.route("/events")
def events():
    def stream():
        while True:
            with lock:
                b64   = latest_frame_b64
                conf  = latest_confidence
                logs  = list(detection_log[:20])

            data = {
                "frame": b64,
                "confidence": round(conf * 100, 1),
                "log": logs
            }
            import json
            yield f"data: {json.dumps(data)}\n\n"
            time.sleep(0.1)   # ~10 fps to dashboard

    return Response(stream(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})
    
# Stats endpoint — confidence + log for dashboard
@app.route("/stats")
def stats():
    with lock:
        conf = latest_confidence
        logs = list(detection_log[:20])
    return jsonify({"confidence": round(conf * 100, 1), "log": logs})

# Status endpoint
@app.route("/status")
def status():
    return jsonify({"status": "running"})


# ============ MAIN ============
if __name__ == "__main__":
    t = threading.Thread(target=detection_loop, daemon=True)
    t.start()
    print(f"[INFO] Dashboard backend running at http://localhost:{FLASK_PORT}")
    app.run(host="0.0.0.0", port=FLASK_PORT, threaded=True)