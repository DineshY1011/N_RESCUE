"""
N-RESCUE FINAL UNIFIED BACKEND
================================
Flask (Video + SSE + Stats)
WebSocket (Joystick + AUTO + Threshold)
Serial (Radar + GPS)
YOLOv8n Detection
Advanced Sensor Fusion
InfluxDB Logging (FIXED + Status Logging)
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
INFLUX_TOKEN  = "zpkqiif7ohrbMiuhMKLToTP8Z7FzL2biRw1tAT2-2alhKX_Kwv5ig75n9Xieod7e71ASESccDIy_oAM0zWpSew=="
INFLUX_ORG    = "NRESCUE"
INFLUX_BUCKET = "fusiondata"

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

latest_frame_jpg  = None
latest_frame_b64  = ""
latest_yolo_conf  = 0.0
last_dist         = 400.0
fusion_score      = 0.0
presence_level    = "NO HUMAN PRESENCE"
detection_log     = []

threshold  = 75    # live adjustable
auto_mode  = False
hit_counter = 0

# GPS state (FIX: stored separately so it persists across serial lines)
latest_gps = None  # (lat, lon) or None

# InfluxDB write counters
influx_write_count = 0
influx_fail_count  = 0

ser_instance = None

# ───────────────────────── INFLUXDB INIT ─────────────────────────

influx_client = InfluxDBClient(
    url=INFLUX_URL,
    token=INFLUX_TOKEN,
    org=INFLUX_ORG
)
write_api = influx_client.write_api(write_options=SYNCHRONOUS)

# ───────────────────────── INFLUXDB CONNECTION TEST ─────────────────────────

def test_influx_connection():
    """Call at startup to verify InfluxDB is reachable and writable."""
    print("\n========== InfluxDB Connection Test ==========")
    try:
        health = influx_client.health()
        print(f"[INFLUX] Status     : {health.status}")
        print(f"[INFLUX] Message    : {health.message}")
    except Exception as e:
        print(f"[INFLUX] Health check FAILED: {e}")
        print("==============================================\n")
        return False

    try:
        test_point = (
            Point("connection_test")
            .tag("rover", "NRESCUE_01")
            .field("test", 1)
            .time(time.time_ns(), WritePrecision.NS)
        )
        write_api.write(bucket=INFLUX_BUCKET, org=INFLUX_ORG, record=test_point)
        print(f"[INFLUX] Test write : ✅ SUCCESS")
        print(f"[INFLUX] Bucket     : {INFLUX_BUCKET}")
        print(f"[INFLUX] Org        : {INFLUX_ORG}")
        print(f"[INFLUX] URL        : {INFLUX_URL}")
        print("==============================================\n")
        return True
    except Exception as e:
        print(f"[INFLUX] Test write : ❌ FAILED → {e}")
        print("==============================================\n")
        return False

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

    radar_conf   = radar_conf_from_distance(last_dist)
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

    print("[YOLO] Loading YOLOv8n model...")
    model = YOLO("yolov8n.pt")
    print("[YOLO] Model loaded. Connecting to ESP32 stream...")

    cap = cv2.VideoCapture(ESP32_STREAM, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print(f"[YOLO] ⚠️  WARNING: Could not open stream at {ESP32_STREAM}")
    else:
        print(f"[YOLO] ✅ Stream connected: {ESP32_STREAM}")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        results   = model(frame, imgsz=320, classes=[0], verbose=False)
        annotated = results[0].plot()
        boxes     = results[0].boxes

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
        b64       = base64.b64encode(jpg_bytes).decode()

        with lock:
            latest_frame_jpg = jpg_bytes
            latest_frame_b64 = b64

        time.sleep(0.03)

# ───────────────────────── SERIAL THREAD (FIXED) ─────────────────────────

def serial_loop():
    global last_dist, latest_gps, influx_write_count, influx_fail_count

    print(f"[SERIAL] Listening on {SERIAL_PORT} @ {BAUD_RATE} baud...")

    while True:
        if ser_instance.in_waiting > 0:
            line = ser_instance.readline().decode(errors="ignore").strip()

            # ── Parse DIST ──
            if line.startswith("DIST:"):
                try:
                    last_dist = float(line[5:])
                    print(f"[SERIAL] DIST = {last_dist:.1f} cm")
                except ValueError as e:
                    print(f"[SERIAL] ⚠️  Bad DIST line: '{line}' → {e}")

            # ── Parse GPS ──
            elif line.startswith("GPS:"):
                try:
                    lat, lon   = map(float, line[4:].split(","))
                    latest_gps = (lat, lon)
                    print(f"[SERIAL] GPS  = ({lat:.6f}, {lon:.6f})")
                except ValueError as e:
                    print(f"[SERIAL] ⚠️  Bad GPS line: '{line}' → {e}")

            # ── Recompute fusion on every new reading ──
            confirmed = compute_fusion()

            print(
                f"[FUSION] score={fusion_score:.3f} | dist={last_dist:.1f} cm | "
                f"yolo={latest_yolo_conf:.2f} | hits={hit_counter}/{REQUIRED_FRAMES} | "
                f"confirmed={confirmed} | level={presence_level}"
            )

            # ── InfluxDB Write Decision ──
            # FIX: GPS, DIST arrive as separate lines — we store both and write
            # when ALL conditions are satisfied on any incoming line, not just GPS lines.
            if latest_gps is not None and confirmed and last_dist <= threshold:
                lat, lon = latest_gps
                try:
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
                    write_api.write(bucket=INFLUX_BUCKET, org=INFLUX_ORG, record=point)
                    influx_write_count += 1
                    print(
                        f"[INFLUX] ✅ Write #{influx_write_count} SUCCESS | "
                        f"lat={lat:.6f}, lon={lon:.6f}, "
                        f"dist={last_dist:.1f}, fusion={fusion_score:.3f}, "
                        f"yolo={latest_yolo_conf:.2f}"
                    )
                    # Reset GPS so the same fix isn't double-written
                    latest_gps = None

                except Exception as e:
                    influx_fail_count += 1
                    print(f"[INFLUX] ❌ Write FAILED (total failures={influx_fail_count}): {e}")

            else:
                # Print exactly WHY the write was skipped — helps debugging
                if latest_gps is None:
                    print("[INFLUX] ⏭  Skip — waiting for GPS fix")
                elif not confirmed:
                    print(
                        f"[INFLUX] ⏭  Skip — fusion not confirmed "
                        f"(hits={hit_counter}/{REQUIRED_FRAMES}, score={fusion_score:.3f})"
                    )
                elif last_dist > threshold:
                    print(
                        f"[INFLUX] ⏭  Skip — distance {last_dist:.1f} cm "
                        f"> threshold {threshold} cm"
                    )

            # ── WebSocket broadcast ──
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

    print(f"[WS] Client connected: {websocket.remote_address}")

    try:
        async for message in websocket:
            print(f"[WS] Received: {message}")
            if message.startswith("THRESHOLD:"):
                try:
                    threshold = int(message.split(":")[1])
                    print(f"[WS] Threshold updated → {threshold} cm")
                except ValueError:
                    print(f"[WS] ⚠️  Invalid THRESHOLD value: {message}")
            elif message.startswith("AUTO:"):
                try:
                    auto_mode = bool(int(message.split(":")[1]))
                    print(f"[WS] Auto mode → {auto_mode}")
                    ser_instance.write((message + "\n").encode())
                except ValueError:
                    print(f"[WS] ⚠️  Invalid AUTO value: {message}")
            else:
                ser_instance.write((message + "\n").encode())
    finally:
        with clients_lock:
            connected_clients.discard(websocket)
        print(f"[WS] Client disconnected: {websocket.remote_address}")

def start_ws():
    global ws_loop
    ws_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(ws_loop)

    async def ws_main():
        async with websockets.serve(ws_handler, "localhost", WS_PORT):
            print(f"[WS] WebSocket running → ws://localhost:{WS_PORT}")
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
                    "frame":          latest_frame_b64,
                    "confidence":     round(latest_yolo_conf * 100, 1),
                    "radar_distance": round(last_dist, 1),
                    "fusion_score":   round(fusion_score, 3),
                    "presence_level": presence_level,
                    "log":            detection_log[:20]
                }
            yield f"data: {json.dumps(data)}\n\n"
            time.sleep(0.1)
    return Response(stream(),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache"})

@app.route("/stats")
def stats():
    return jsonify({
        "confidence":      round(latest_yolo_conf * 100, 1),
        "radar_distance":  round(last_dist, 1),
        "fusion_score":    round(fusion_score, 3),
        "presence_level":  presence_level,
        "threshold":       threshold,
        "auto_mode":       auto_mode,
        "influx_writes":   influx_write_count,   # total successful writes
        "influx_failures": influx_fail_count,    # total failed writes
        "gps_available":   latest_gps is not None,
    })

@app.route("/influx_status")
def influx_status():
    """Dedicated endpoint to check InfluxDB health and write stats."""
    try:
        health = influx_client.health()
        return jsonify({
            "influx_connected":  True,
            "influx_status":     health.status,
            "influx_message":    health.message,
            "influx_url":        INFLUX_URL,
            "influx_bucket":     INFLUX_BUCKET,
            "influx_org":        INFLUX_ORG,
            "total_writes":      influx_write_count,
            "total_failures":    influx_fail_count,
        })
    except Exception as e:
        return jsonify({
            "influx_connected":  False,
            "error":             str(e),
            "influx_url":        INFLUX_URL,
            "total_writes":      influx_write_count,
            "total_failures":    influx_fail_count,
        }), 500

@app.route("/status")
def status():
    return jsonify({"status": "running"})

# ───────────────────────── MAIN ─────────────────────────

if __name__ == "__main__":
    print("\n╔══════════════════════════════════════╗")
    print("║       N-RESCUE BACKEND STARTING      ║")
    print("╚══════════════════════════════════════╝\n")

    # 1. Test InfluxDB before anything else
    influx_ok = test_influx_connection()
    if not influx_ok:
        print("[MAIN] ⚠️  WARNING: InfluxDB not reachable — data will NOT be stored!")
        print("[MAIN]    Check: URL, Token, Org, Bucket name, and that InfluxDB is running.\n")

    # 2. Open serial port
    try:
        ser_instance = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
        print(f"[SERIAL] ✅ Opened {SERIAL_PORT} @ {BAUD_RATE} baud")
    except serial.SerialException as e:
        print(f"[SERIAL] ❌ Failed to open {SERIAL_PORT}: {e}")
        exit(1)

    # 3. Start threads
    threading.Thread(target=yolo_loop,   daemon=True).start()
    threading.Thread(target=serial_loop, daemon=True).start()
    threading.Thread(target=start_ws,    daemon=True).start()

    print(f"\n[FLASK] Running → http://localhost:{FLASK_PORT}")
    print(f"[WS]    Running → ws://localhost:{WS_PORT}")
    print(f"[FLASK] InfluxDB status → http://localhost:{FLASK_PORT}/influx_status\n")

    app.run(host="0.0.0.0", port=FLASK_PORT, threaded=True)