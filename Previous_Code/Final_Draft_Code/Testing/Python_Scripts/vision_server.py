import cv2
import base64
from ultralytics import YOLO
from fastapi import FastAPI, WebSocket
import asyncio

app = FastAPI()

model = YOLO("yolov8n-pose.pt")

ESP32_STREAM = "http://192.168.4.1:81/stream"

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    cap = cv2.VideoCapture(ESP32_STREAM, cv2.CAP_FFMPEG)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        results = model(frame, imgsz=320)

        annotated_frame = results[0].plot()

        # Extract confidence (if human detected)
        confidence = 0
        for box in results[0].boxes:
            confidence = float(box.conf[0])

        # Encode frame
        _, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_base64 = base64.b64encode(buffer).decode()

        await websocket.send_json({
            "image": frame_base64,
            "confidence": confidence
        })

        await asyncio.sleep(0.03)