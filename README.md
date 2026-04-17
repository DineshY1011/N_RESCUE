# N-RESCUE
### Next-Generation Rover for Emergency Sensing, Communication and Unseen Entity Detection

> A semi-autonomous, fully offline rescue rover combining mmWave radar life detection, YOLOv8 human verification, and Mamdani fuzzy logic navigation — built on ESP32 and edge AI.

---

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Hardware](#hardware)
- [Software Stack](#software-stack)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Module Details](#module-details)
- [Performance Results](#performance-results)
- [Demo](#demo)
- [Future Enhancements](#future-enhancements)
- [Contributors](#contributors)

---

## Overview

N-RESCUE is an intelligent disaster-response rover designed to operate in **fully offline, infrastructure-damaged environments** — earthquakes, building collapses, landslides, and similar scenarios where traditional rescue methods fail.

The system fuses three independent sensing modalities:
- **24 GHz mmWave radar** — detects human breathing and micro-movements through debris, no line-of-sight needed
- **YOLOv8n vision AI** — real-time human bounding-box detection from an onboard ESP32-CAM
- **Mamdani Fuzzy Logic** — smooth, adaptive obstacle avoidance using four ultrasonic sensors

A weighted sensor fusion engine combines radar and vision outputs into a five-level presence confidence score, streamed live to a web-based mission dashboard — with zero internet dependency.

---

## Features

| Feature | Details |
|---|---|
| Life Detection | 24 GHz mmWave radar (breathing & micro-movement through debris) |
| AI Verification | YOLOv8n bounding-box detection, confidence scoring |
| Sensor Fusion | Weighted score + temporal confirmation (3-frame window) |
| Navigation | Mamdani fuzzy logic, 4-direction ultrasonic sensing |
| Communication | ESP-NOW (motor control) + local Wi-Fi AP (video/dashboard) |
| Dashboard | Real-time web UI — video feed, GPS map, radar waveform, joystick |
| Offline-First | No internet required; OpenStreetMap tiles cached in IndexedDB |
| Data Logging | InfluxDB time-series logging for confirmed Very High detections |
| Dual Mode | Autonomous (fuzzy nav) + Manual (joystick override) |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        ROVER UNIT                       │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐ │
│  │ 24 GHz mmWave│  │ 4× Ultrasonic│  │  ESP32-CAM    │ │
│  │ Radar (HMMD) │  │   Sensors    │  │ (MJPEG @ 81)  │ │
│  └──────┬───────┘  └──────┬───────┘  └──────┬────────┘ │
│         │                 │                  │          │
│  ┌──────▼─────────────────▼──────────────────┼────────┐ │
│  │         ESP32 Rover Controller (ACN)       │        │ │
│  │   HMMD UART · Fuzzy Nav · Motor PWM        │ Wi-Fi  │ │
│  │   ESP-NOW TX ──────────────────────────────┤  AP    │ │
│  └──────────────────────────────────────────┬─┘        │ │
└──────────────────────────────────────────────┼──────────┘
                                               │ ESP-NOW
┌──────────────────────────────────────────────▼──────────┐
│                     GATEWAY NODE (CGN)                  │
│              ESP32 Gateway → UART → Laptop              │
└──────────────────────────────────────────────┬──────────┘
                                               │ Serial
┌──────────────────────────────────────────────▼──────────┐
│               EDGE PROCESSOR / COMMAND CENTER            │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────┐ │
│  │ YOLOv8n  │  │  Sensor  │  │  Flask   │  │InfluxDB │ │
│  │Inference │  │  Fusion  │  │ SSE + WS │  │Logging  │ │
│  └──────────┘  └──────────┘  └──────────┘  └─────────┘ │
│                        ↓                                │
│                  Web Dashboard                          │
│        (GPS Map · Video · Joystick · Alerts)            │
└─────────────────────────────────────────────────────────┘
```

**Four functional nodes:**
- **VNH** — Vision/Network Hub (ESP32-CAM)
- **ACN** — Autonomous Controller Node (ESP32 Rover Controller)
- **CGN** — Communication Gateway Node (ESP32 Gateway)
- **EPC** — Edge Processing / Command Center (Laptop)

---

## Hardware

### Rover
| Component | Purpose |
|---|---|
| ESP32 (Rover Controller) | Radar UART, fuzzy nav, motor PWM, ESP-NOW TX |
| ESP32-CAM | MJPEG video stream, Wi-Fi AP |
| ESP32 (Gateway) | Serial bridge between rover and laptop |
| 24 GHz mmWave Radar (HMMD) | Non-contact life detection via UART |
| HC-SR04 × 4 | Front / Left / Right / Back ultrasonic ranging |
| TB6612FNG Motor Driver | Dual DC motor control via PWM |
| DC Gear Motors × 4 | Differential drive locomotion |
| 11.1V Li-Po 2200mAh | Main power supply |
| Voltage Regulator | 5V / 3.3V rails for embedded electronics |

### Pin Mapping (Rover Controller)
```
STBY      → GPIO 15      STATUS_LED → GPIO 14
PWMA/AIN  → 1, 0, 6     PWMB/BIN   → 9, 7, 8
HMMD RX   → GPIO 4       HMMD TX    → GPIO 5
TRIG[F,L,R,B] → 18,17,2,20
ECHO[F,L,R,B] → 15,16,3,19
```

---

## Software Stack

### Embedded (Arduino / C++)
| File | Role |
|---|---|
| `new_code.ino` | Main rover firmware — ESP-NOW, fuzzy nav, HMMD sensor, telemetry |
| `FuzzyNav.h` | Mamdani fuzzy logic library with EMA sensor + output smoothing |
| `HMMDSensor.h` | Non-blocking UART driver for HMMD mmWave distance sensor |

### Backend (Python)
| Library | Use |
|---|---|
| Flask + Flask-CORS | HTTP server, MJPEG `/video_feed`, SSE `/events`, REST `/stats` |
| Ultralytics YOLOv8n | Real-time human detection (`yolov8n.pt`, imgsz=320, class 0) |
| OpenCV | Frame capture from ESP32-CAM MJPEG stream |
| websockets | WebSocket server (port 8765) for joystick, AUTO/STOP, telemetry |
| PySerial | UART bridge to ESP32 Gateway node |
| influxdb-client | Time-series logging of confirmed detections |

### Frontend
| Technology | Use |
|---|---|
| HTML5 / CSS3 / Vanilla JS | Single-page dashboard (1393 lines) |
| Leaflet.js + IndexedDB | Offline GPS map with pre-cached OpenStreetMap tiles |
| NippleJS | Virtual joystick for manual rover control |
| Canvas 2D API | Scrolling radar distance waveform |

---

## Repository Structure

```
n-rescue/
├── firmware/
│   ├── new_code.ino          # ESP32 Rover Controller main firmware
│   ├── FuzzyNav.h            # Mamdani fuzzy navigation library
│   └── HMMDSensor.h          # HMMD distance sensor UART driver
│
├── backend/
│   └── main.py               # Flask + YOLO + WebSocket + InfluxDB backend
│
├── frontend/
│   └── Dashboard.html  # Web dashboard (single-page app)
│
└── README.md
```

---

## Getting Started

### 1. Flash the Rover Firmware

Open `firmware/new_code.ino` in Arduino IDE. Install dependencies:
```
ESP32 Board Package (Espressif)
```
Set the target board to **ESP32-S3** (or your specific variant), then flash.

Configure the Board B MAC address to match your gateway ESP32:
```cpp
uint8_t boardB_Address[] = {0x54, 0x32, 0x04, 0x2D, 0xDF, 0xC0};
```

### 2. Set Up the Python Backend

```bash
pip install flask flask-cors ultralytics opencv-python pyserial websockets influxdb-client
```

Edit `backend/main.py` and update:
```python
CFG = dict(
    SERIAL   = "COM8",                    # ← your gateway serial port
    STREAM   = "http://192.168.4.1:81/stream",  # ← ESP32-CAM stream URL
    IURL     = "http://localhost:8086",   # ← InfluxDB URL
    ITOKEN   = "<your-token>",
    IORG     = "NRESCUE",
    IBUCKET  = "fusiondata",
)
```

Run the backend:
```bash
python backend/main.py
```

### 3. Open the Dashboard

Open `frontend/new_light_theme.html` in a browser (Chrome recommended).

Click **Connect** and enter `http://localhost:5000` as the backend URL.

### 4. Pre-cache Offline Map Tiles (optional)

Navigate to your deployment area on the GPS map panel, then click **Cache Tiles**. Tiles at zoom levels 10–16 will be stored in IndexedDB for fully offline use.

---

## Module Details

### Sensor Fusion Formula

```
Fusion_Score = (0.6 × Y_conf) + (0.4 × R_conf)
```

Where `R_conf` is derived from the radar distance via piecewise linear mapping:

| Distance | R_conf |
|---|---|
| < 75 cm | 1.00 (maximum) |
| 75–120 cm | 0.70–0.99 |
| 120–180 cm | 0.50–0.70 |
| 180–250 cm | 0.30–0.50 |
| > 250 cm | 0.0–0.30 |

### Presence Levels

| Fusion Score | Level | Dashboard |
|---|---|---|
| < 0.10 | No Human Presence | Grey |
| 0.10–0.22 | Low | Blue |
| 0.22–0.38 | Moderate | Yellow |
| 0.38–0.58 | High | Orange |
| > 0.58 (confirmed) | **Very High** | Red + InfluxDB log |

**Temporal Confirmation:** A detection is marked `CONFIRMED` only when `Fusion_Score > 0.75` for **3 consecutive frames** — eliminating transient false alerts.

### FuzzyNav Smoothing

The `FuzzyNav.h` library applies three smoothing layers:

1. **Sensor EMA** (`α = 0.30`) — filters noisy ultrasonic readings before the rule engine
2. **Output EMA** — `α = 0.25` (accelerating) / `α = 0.55` (braking) for smooth motor ramp
3. **Deadband** (`± 0.07`) — clamps near-zero commands to prevent motor chatter

### Fuzzy Rule Highlights

| Condition | Action |
|---|---|
| Front NEAR | Reverse both motors |
| Front NEAR + Left FAR | Spin left |
| Front NEAR + Right FAR | Spin right |
| All FAR | Full speed ahead |
| Front FAR + Left NEAR | Drift right |
| All sides NEAR | Stop + reverse spin |

---

## Performance Results

Tested across 25 trials (visible, partially occluded, and low-light human positions):

| Mode | Recall | Precision | F1 |
|---|---|---|---|
| YOLO Only | 68% | 74% | 71% |
| Radar Only | 80% | 83% | 82% |
| **N-RESCUE Fusion** | **92%** | **96%** | **94%** |

False positives across 5 non-human scenarios: **1 total** (vs 15 for YOLO-only, 7 for radar-only).

| Metric | Result |
|---|---|
| Motor latency (ESP-NOW) | **49 ms avg** (84% better than Wi-Fi-only) |
| Dashboard update latency | **≤ 200 ms** at all tested ranges (0–30 m) |
| ESP-NOW Packet Delivery Rate | **97% avg** across 5–30 m without internet |

---

## Demo

> **No live app link is available.** N-RESCUE is a fully offline, hardware-dependent system — it operates over a local Wi-Fi access point created by the rover itself and requires physical ESP32 hardware, mmWave radar, and motors to run. There is no hosted or browser-only version.

**Demo Video** — Watch the rover in action: autonomous navigation, real-time human detection, and the live mission dashboard.

>  *https://drive.google.com/file/d/15xCeAhc7RVItyzVBIjUuOznPoTCwDAnz/view?usp=sharing*

The demo covers:
- Autonomous obstacle avoidance using Mamdani fuzzy logic
- mmWave radar detecting a person through a debris barrier
- YOLOv8n vision confirming presence with bounding-box overlay
- Sensor fusion upgrading the alert level to **Very High** 
- Manual joystick override from the web dashboard

---

## Future Enhancements

- Advanced radar ML classification for multi-subject environments
- Infrared / thermal camera for zero-light vision
- Quantized on-device AI (eliminate laptop dependency)
- Rocker-bogie suspension for extreme rubble traversal
- Multi-rover swarm coordination
- SLAM-based indoor localization (GPS-denied environments)
- Smart battery monitoring and power management
- Optional cloud sync for centralized rescue command

---

## Contributors

| Name | GitHub Link|
|---|---|
| **Dinesh Y** | https://github.com/DineshY1011 |
| **Moheshwar S** | https://github.com/mohesh-coder |

---

> *"The first hours after a disaster are the most critical. N-RESCUE exists to make those hours count."*