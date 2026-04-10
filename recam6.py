import sys
import cv2
import numpy as np
import os
from PyQt6.QtWidgets import (QApplication, QWidget, QLabel, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QFrame)
from PyQt6.QtGui import QImage, QPixmap, QFont
from PyQt6.QtCore import QTimer, Qt

# Force TCP for RTSP stability
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

class ReCameraAISystem(QWidget):
    def __init__(self):
        super().__init__()
        # --- Configuration ---
        self.camera_ip = "192.168.42.1"
        self.rtsp_url = f"rtsp://admin:123456@{self.camera_ip}:554/live"
        
        # --- Distance Calibration ---
        self.KNOWN_WIDTH = 15.0  # Real width of tablet in cm
        self.FOCAL_LENGTH = 700.0 # Adjust this if distance is inaccurate
        
        # --- AI Tracking State ---
        self.is_streaming = False
        self.tracker = None
        self.tracking_box = None # (x, y, w, h)

        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("reCamera Pro: AI Tracker & Distance Monitor")
        self.resize(1200, 900)
        self.setStyleSheet("background-color: #1e1e1e; color: white;")

        layout = QVBoxLayout()

        # Main Video Screen
        self.video_label = QLabel("Initializing Camera...")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setFrameShape(QFrame.Shape.Box)
        self.video_label.setStyleSheet("border: 2px solid #333; background: black;")
        layout.addWidget(self.video_label)

        # Bottom Controls
        controls = QHBoxLayout()
        
        self.btn_start = QPushButton("START STREAM")
        self.btn_start.setFixedHeight(50)
        self.btn_start.setStyleSheet("background-color: #2e7d32; font-weight: bold; border-radius: 5px;")
        self.btn_start.clicked.connect(self.toggle_stream)
        
        self.btn_reset = QPushButton("RESET TRACKING")
        self.btn_reset.setFixedHeight(50)
        self.btn_reset.setStyleSheet("background-color: #c62828; font-weight: bold; border-radius: 5px;")
        self.btn_reset.clicked.connect(self.reset_tracker)

        controls.addWidget(self.btn_start)
        controls.addWidget(self.btn_reset)
        layout.addLayout(controls)

        self.setLayout(layout)

        # Setup Refresh Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.process_frame)

    def toggle_stream(self):
        if not self.is_streaming:
            self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            if self.cap.isOpened():
                self.is_streaming = True
                self.timer.start(20) # ~50 FPS
                self.btn_start.setText("STOP STREAM")
        else:
            self.is_streaming = False
            self.timer.stop()
            self.cap.release()
            self.btn_start.setText("START STREAM")

    def reset_tracker(self):
        self.tracker = None
        self.tracking_box = None

    def process_frame(self):
        ret, frame = self.cap.read()
        if not ret: return

        h, w, _ = frame.shape

        if self.tracker is not None:
            # AI: Update position of the tablet
            success, box = self.tracker.update(frame)
            
            if success:
                x, y, tw, th = [int(v) for v in box]
                
                # 1. Distance Calculation (Triangle Similarity)
                distance = (self.KNOWN_WIDTH * self.FOCAL_LENGTH) / max(tw, 1)
                
                # 2. PiP Zoom (Top Left)
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(w, x + tw), min(h, y + th)
                roi = frame[y1:y2, x1:x2]
                
                if roi.size > 0:
                    pip_size = (280, 180)
                    pip = cv2.resize(roi, pip_size)
                    cv2.rectangle(pip, (0,0), (pip_size[0]-1, pip_size[1]-1), (0, 255, 0), 6)
                    # Overlay on main frame
                    frame[15:15+pip_size[1], 15:15+pip_size[0]] = pip

                # 3. Draw On Main Screen
                cv2.rectangle(frame, (x, y), (x+tw, y+th), (0, 255, 0), 2)
                label = f"DIST: {distance:.1f} cm"
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "TRACKING LOST", (w//2-100, h//2), cv2.FONT_HERSHEY_DUPLEX, 1, (0,0,255), 2)
        else:
            # Guide Box (User must align tablet inside this blue box)
            gw, gh = 200, 150
            gx, gy = (w-gw)//2, (h-gh)//2
            cv2.rectangle(frame, (gx, gy), (gx+gw, gy+gh), (255, 100, 0), 2)
            cv2.putText(frame, "ALIGN TABLET & PRESS 'C' TO LOCK", (gx-50, gy-20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)

        self.display_frame(frame)

    def display_frame(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame.shape
        qimg = QImage(frame.data, w, h, ch*w, QImage.Format.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.video_label.width(), self.video_label.height(), 
            Qt.AspectRatioMode.KeepAspectRatio))

    def keyPressEvent(self, event):
        # Press 'C' to initiate tracking on the center area
        if event.key() == Qt.Key.Key_C and self.is_streaming:
            ret, frame = self.cap.read()
            if ret:
                h, w, _ = frame.shape
                gw, gh = 200, 150
                gx, gy = (w-gw)//2, (h-gh)//2
                
                self.tracker = cv2.TrackerCSRT_create()
                self.tracker.init(frame, (gx, gy, gw, gh))
                print("AI Locked Target.")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ReCameraAISystem()
    window.show()
    sys.exit(app.exec())