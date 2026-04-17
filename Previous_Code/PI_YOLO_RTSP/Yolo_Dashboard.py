from flask import Flask, Response
import threading
import cv2
from ultralytics import YOLO

print("Loading YOLO model...")
model = YOLO("yolov8n-pose.pt")
print("Model loaded")
app = Flask(__name__)
output_frame = None
lock = threading.Lock()

rtsp_url = "rtsp://10.12.58.181:8554/live"
print("Opening RTSP stream:", rtsp_url)

cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("ERROR: RTSP stream NOT opened by OpenCV")
    exit()

print("RTSP stream opened successfully")

cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

frame_skip = 2
count = 0

def generate_mjpeg():
    global output_frame
    while True:
        with lock:
            if output_frame is None:
                continue
            ret, jpeg = cv2.imencode('.jpg', output_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if not ret:
                continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        
@app.route('/video')
def video_feed():
    return Response(generate_mjpeg(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

def start_server():
    app.run(host="0.0.0.0", port=5000, threaded=True)

threading.Thread(target=start_server, daemon=True).start()

print("MJPEG stream available at http://10.12.58.1:5000/video")


while True:
    cap.grab()
    ret, frame = cap.read()

    if not ret:
        print("Frame not received")
        continue

    count += 1
    if count % frame_skip != 0:
        continue

    results = model(frame, imgsz=480, conf=0.35)
    annotated = results[0].plot()
    with lock:
        output_frame = annotated.copy()

    cv2.imshow("LIVE Human Pose Detection", annotated)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()