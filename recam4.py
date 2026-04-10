import sys
import cv2
import numpy as np
import os
from PyQt6.QtWidgets import (QApplication, QWidget, QLabel, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QSlider)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QTimer, Qt

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

class ReCameraAI(QWidget):
    def __init__(self):
        super().__init__()
        self.rtsp_url = "rtsp://admin:123456@192.168.42.1:554/live"
        self.is_streaming = False
        
        self.setWindowTitle("reCamera AI Auto Monitor")
        self.resize(1100, 850)

        self.layout = QVBoxLayout()
        self.image_label = QLabel("Initializing AI...")
        self.image_label.setStyleSheet("background-color: #121212;")
        self.layout.addWidget(self.image_label)

        self.btn_control = QPushButton("Start AI Stream")
        self.btn_control.setFixedHeight(40)
        self.btn_control.clicked.connect(self.toggle_stream)
        self.layout.addWidget(self.btn_control)

        self.setLayout(self.layout)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def toggle_stream(self):
        if not self.is_streaming:
            self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            if self.cap.isOpened():
                self.is_streaming = True
                self.timer.start(10)
                self.btn_control.setText("Stop Stream")
        else:
            self.stop_stream()

    def stop_stream(self):
        self.is_streaming = False
        self.timer.stop()
        if hasattr(self, 'cap'): self.cap.release()
        self.image_label.setText("Stream Stopped")
        self.btn_control.setText("Start AI Stream")

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            h, w, _ = frame.shape

            # --- DYNAMIC/SAFE AI MONITOR LOGIC ---
            # Define target area (x, y, width, height)
            # Adjust these to center on your tablet
            tx, ty, tw, th = 350, 400, 200, 150 

            # Ensure coordinates are within the actual image boundaries
            x1 = max(0, tx)
            y1 = max(0, ty)
            x2 = min(w, tx + tw)
            y2 = min(h, ty + th)

            # 1. Extract the focus area
            focus_zone = frame[y1:y2, x1:x2]

            # 2. Check if the crop is valid (not empty)
            if focus_zone.size > 0:
                pip_w, pip_h = 240, 160
                focus_zone_resized = cv2.resize(focus_zone, (pip_w, pip_h))

                # 3. Add Red Border to the PiP window
                cv2.rectangle(focus_zone_resized, (0,0), (pip_w-1, pip_h-1), (0, 0, 255), 3)

                # 4. Draw Red Box on original frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

                # 5. Overlay PiP onto main frame
                margin = 10
                frame[margin:margin+pip_h, margin:margin+pip_w] = focus_zone_resized
            
            # --- CONVERT FOR GUI ---
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            q_img = QImage(frame.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            self.image_label.setPixmap(QPixmap.fromImage(q_img).scaled(
                self.image_label.width(), self.image_label.height(), 
                Qt.AspectRatioMode.KeepAspectRatio))
        else:
            self.stop_stream()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ReCameraAI()
    window.show()
    sys.exit(app.exec())