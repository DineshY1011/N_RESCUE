"""
N-RESCUE FINAL UNIFIED BACKEND
================================
Flask (Video + SSE + Stats)
WebSocket (Joystick + AUTO + Threshold)
Serial (Radar + GPS)
YOLOv8n Detection
Advanced Sensor Fusion
InfluxDB Logging
"""

import asyncio
import threading
import serial
import json
import time
import base64
import cv2
from flask import Flask, Response, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import websockets
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

# ───────────────────────── CONFIG ─────────────────────────
ws_loop = None

SERIAL_PORT = "COM8"
BAUD_RATE   = 115200

ESP32_STREAM = "http://192.168.4.1:81/stream"

FLASK_PORT = 5000
WS_PORT    = 8765

# InfluxDB
INFLUX_URL    = "http://localhost:8086"
INFLUX_TOKEN  = "iUsReFSyvMYw8TaNvw5-GDRYfsanHyQLep_tk51_Y6JQqQnkaJzyKeUDOMDvYkfAf_gWN6dgNfM3UyCHH7XJag=="
INFLUX_ORG    = "N_Rescue"
INFLUX_BUCKET = "N_RESCUE_Data"

# Fusion Weights
W_YOLO  = 0.6
W_RADAR = 0.4
RADAR_MAX = 300.0

FUSION_THRESHOLD = 0.75
REQUIRED_FRAMES  = 3

# ───────────────────────── GLOBAL STATE ─────────────────────────

app = Flask(__name__)
CORS(app)

connected_clients = set()
clients_lock = threading.Lock()
lock = threading.Lock()

latest_frame_jpg = None
latest_frame_b64 = ""
latest_yolo_conf = 0.0
last_dist = 400.0
fusion_score = 0.0
presence_level = "NO HUMAN PRESENCE"
detection_log = []

threshold = 75  # live adjustable
auto_mode = False
hit_counter = 0

ser_instance = None

# ───────────────────────── INFLUXDB ─────────────────────────

influx_client = InfluxDBClient(
    url=INFLUX_URL,
    token=INFLUX_TOKEN,
    org=INFLUX_ORG
)
write_api = influx_client.write_api(write_options=SYNCHRONOUS)

# ───────────────────────── RADAR CONFIDENCE (ADVANCED) ─────────────────────────

def radar_conf_from_distance(dist):
    if dist < 75:
        return 1.0
    elif dist <= 120:
        return 0.70 + 0.29 * (1 - (dist - 75) / (120 - 75))
    elif dist <= 180:
        return 0.50 + 0.20 * (1 - (dist - 120) / (180 - 120))
    elif dist <= 250:
        return 0.30 + 0.20 * (1 - (dist - 180) / (250 - 180))
    else:
        return max(0.0, 0.30 * (1 - (dist - 250) / (RADAR_MAX - 250)))

def compute_fusion():
    global fusion_score, presence_level, hit_counter

    radar_conf = radar_conf_from_distance(last_dist)
    fusion_score = min(1.0, (W_YOLO * latest_yolo_conf) + (W_RADAR * radar_conf))

    if fusion_score > FUSION_THRESHOLD:
        hit_counter += 1
    else:
        hit_counter = 0

    confirmed = hit_counter >= REQUIRED_FRAMES

    if fusion_score < 0.10:
        level = "NO HUMAN PRESENCE"
    elif fusion_score < 0.22:
        level = "LOW HUMAN PRESENCE"
    elif fusion_score < 0.38:
        level = "MODERATE HUMAN PRESENCE"
    elif fusion_score < 0.58:
        level = "HIGH HUMAN PRESENCE"
    else:
        level = "VERY HIGH HUMAN PRESENCE"

    if confirmed:
        level = "CONFIRMED — " + level

    presence_level = level
    return confirmed

# ───────────────────────── YOLO THREAD ─────────────────────────

def yolo_loop():
    global latest_frame_jpg, latest_frame_b64, latest_yolo_conf, detection_log

    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(ESP32_STREAM, cv2.CAP_FFMPEG)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        results = model(frame, imgsz=320, classes=[0], verbose=False)
        annotated = results[0].plot()
        boxes = results[0].boxes

        conf_list = []
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                conf = float(box.conf[0])
                conf_list.append(conf)
                detection_log.insert(
                    0,
                    f"[{time.strftime('%H:%M:%S')}] PERSON — conf: {conf:.2f}"
                )
        detection_log[:] = detection_log[:100]

        latest_yolo_conf = max(conf_list) if conf_list else 0.0
        compute_fusion()

        _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        jpg_bytes = buffer.tobytes()
        b64 = base64.b64encode(jpg_bytes).decode()

        with lock:
            latest_frame_jpg = jpg_bytes
            latest_frame_b64 = b64

        time.sleep(0.03)

# ───────────────────────── SERIAL THREAD ─────────────────────────

def serial_loop():
    global last_dist

    while True:
        if ser_instance.in_waiting > 0:
            line = ser_instance.readline().decode(errors="ignore").strip()

            if line.startswith("DIST:"):
                try:
                    last_dist = float(line[5:])
                except:
                    pass

            confirmed = compute_fusion()

            # Influx logging using FUSION + threshold
            if line.startswith("GPS:") and confirmed and last_dist <= threshold:
                try:
                    lat, lon = map(float, line[4:].split(","))
                    point = (
                        Point("detections")
                        .tag("rover", "NRESCUE_01")
                        .field("lat", lat)
                        .field("lon", lon)
                        .field("distance", last_dist)
                        .field("yolo_conf", latest_yolo_conf)
                        .field("fusion_score", fusion_score)
                        .time(time.time_ns(), WritePrecision.NS)
                    )
                    write_api.write(
                        bucket=INFLUX_BUCKET,
                        org=INFLUX_ORG,
                        record=point
                    )
                except:
                    pass

            # Thread-safe WebSocket broadcast
            with clients_lock:
                has_clients = len(connected_clients) > 0

            if ws_loop is not None and has_clients:
                asyncio.run_coroutine_threadsafe(
                    broadcast_ws({"raw": line}),
                    ws_loop
                )

        time.sleep(0.01)

# ───────────────────────── WEBSOCKET ─────────────────────────

async def broadcast_ws(data):
    with clients_lock:
        clients = list(connected_clients)

    if clients:
        message = json.dumps(data)
        await asyncio.gather(
            *[c.send(message) for c in clients],
            return_exceptions=True
        )

async def ws_handler(websocket):
    global threshold, auto_mode

    with clients_lock:
        connected_clients.add(websocket)

    try:
        async for message in websocket:
            if message.startswith("THRESHOLD:"):
                threshold = int(message.split(":")[1])
            elif message.startswith("AUTO:"):
                auto_mode = bool(int(message.split(":")[1]))
                ser_instance.write((message + "\n").encode())
            else:
                ser_instance.write((message + "\n").encode())
    finally:
        with clients_lock:
            connected_clients.discard(websocket)

def start_ws():
    global ws_loop
    ws_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(ws_loop)

    async def ws_main():
        async with websockets.serve(ws_handler, "localhost", WS_PORT):
            print(f"WebSocket running → ws://localhost:{WS_PORT}")
            await asyncio.Future()

    ws_loop.run_until_complete(ws_main())

# ───────────────────────── FLASK ROUTES ─────────────────────────

@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            with lock:
                frame = latest_frame_jpg
            if frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.03)
    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/events")
def events():
    def stream():
        while True:
            with lock:
                data = {
                    "frame": latest_frame_b64,
                    "confidence": round(latest_yolo_conf * 100, 1),
                    "radar_distance": round(last_dist, 1),
                    "fusion_score": round(fusion_score, 3),
                    "presence_level": presence_level,
                    "log": detection_log[:20]
                }
            yield f"data: {json.dumps(data)}\n\n"
            time.sleep(0.1)
    return Response(stream(),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache"})

@app.route("/stats")
def stats():
    return jsonify({
        "confidence": round(latest_yolo_conf * 100, 1),
        "radar_distance": round(last_dist, 1),
        "fusion_score": round(fusion_score, 3),
        "presence_level": presence_level,
        "threshold": threshold,
        "auto_mode": auto_mode
    })

@app.route("/status")
def status():
    return jsonify({"status": "running"})

# ───────────────────────── MAIN ─────────────────────────

if __name__ == "__main__":
    ser_instance = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)

    threading.Thread(target=yolo_loop, daemon=True).start()
    threading.Thread(target=serial_loop, daemon=True).start()
    threading.Thread(target=start_ws, daemon=True).start()

    print(f"Flask running → http://localhost:{FLASK_PORT}")
    print(f"WebSocket → ws://localhost:{WS_PORT}")

    app.run(host="0.0.0.0", port=FLASK_PORT, threaded=True)