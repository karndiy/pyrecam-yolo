import sys
import cv2
import numpy as np
import os
from PyQt6.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout, QPushButton
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QTimer, Qt

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

class ReCameraAutoAI(QWidget):
    def __init__(self):
        super().__init__()
        self.rtsp_url = "rtsp://admin:123456@192.168.42.1:554/live"
        self.template = None
        self.is_streaming = False
        
        # Load template if it exists
        if os.path.exists("template.jpg"):
            self.template = cv2.imread("template.jpg", 0)

        self.initUI()

    def initUI(self):
        self.setWindowTitle("reCamera AI: Auto Pattern Tracking")
        self.resize(1100, 800)
        self.layout = QVBoxLayout()
        self.img_label = QLabel("Waiting for Stream...")
        self.layout.addWidget(self.img_label)
        
        self.btn = QPushButton("Start Auto Monitor")
        self.btn.clicked.connect(self.toggle_stream)
        self.layout.addWidget(self.btn)
        
        self.setLayout(self.layout)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def toggle_stream(self):
        if not self.is_streaming:
            self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            self.is_streaming = True
            self.timer.start(10)
        else:
            self.is_streaming = False
            self.timer.stop()
            self.cap.release()

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret: return

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w, _ = frame.shape

        # --- AI DETECTION LOGIC ---
        if self.template is not None:
            # Match template in current frame
            res = cv2.matchTemplate(gray_frame, self.template, cv2.TM_CCOEFF_NORMED)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

            # Threshold: Only track if match quality is > 70%
            if max_val > 0.7:
                th, tw = self.template.shape
                x, y = max_loc

                # 1. Create the Focus Crop (Top Left PiP)
                focus_zone = frame[y:y+th, x:x+tw]
                if focus_zone.size > 0:
                    pip_img = cv2.resize(focus_zone, (240, 160))
                    cv2.rectangle(pip_img, (0,0), (239,159), (0,0,255), 4) # Red border
                    
                    # Overlay PiP onto main frame
                    frame[10:170, 10:250] = pip_img

                # 2. Draw Tracking Box on Main Image
                cv2.rectangle(frame, (x, y), (x + tw, y + th), (0, 0, 255), 2)
                cv2.putText(frame, f"AI Tracking: {int(max_val*100)}%", (x, y-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)

        # Allow user to "Capture" the target by pressing 'C' or via logic
        # For now, let's assume the tablet is at these coordinates to start
        elif self.template is None:
            # Default capture area if no template exists (the center area)
            cv2.putText(frame, "Move tablet to center and press 'C' to Lock AI", 
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        # Convert and Show
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb_frame.data, w, h, 3*w, QImage.Format.Format_RGB888)
        self.img_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.img_label.width(), self.img_label.height(), Qt.AspectRatioMode.KeepAspectRatio))

    def keyPressEvent(self, event):
        # Press 'C' while the window is active to "Learn" the tablet pattern
        if event.key() == Qt.Key.Key_C:
            ret, frame = self.cap.read()
            if ret:
                # Crop the middle section to use as the "AI Template"
                h, w, _ = frame.shape
                # Taking a 200x150 slice from the center
                roi = frame[h//2-75:h//2+75, w//2-100:w//2+100]
                gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                cv2.imwrite("template.jpg", gray_roi)
                self.template = gray_roi
                print("AI Template Captured!")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = ReCameraAutoAI()
    win.show()
    sys.exit(app.exec())