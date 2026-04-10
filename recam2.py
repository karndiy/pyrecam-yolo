import sys
import cv2
import os
from PyQt6.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout, QPushButton
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QTimer, Qt

# Force OpenCV to use TCP for RTSP (Fixes most timeout issues)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

class ReCameraGUI(QWidget):
    def __init__(self):
        super().__init__()
        # Use the URL you provided
        self.rtsp_url = "rtsp://admin:123456@192.168.42.1:554/live"
        self.is_streaming = False
        
        self.setWindowTitle("reCamera Stream")
        self.resize(1280, 720) # Match HD resolution

        self.layout = QVBoxLayout()
        self.image_label = QLabel("Click 'Start' to Connect")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #1a1a1a; color: #00ff00; font-family: monospace;")
        self.layout.addWidget(self.image_label)

        self.btn_control = QPushButton("Start Stream")
        self.btn_control.setFixedHeight(40)
        self.btn_control.clicked.connect(self.toggle_stream)
        self.layout.addWidget(self.btn_control)

        self.setLayout(self.layout)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def toggle_stream(self):
        if not self.is_streaming:
            print(f"Connecting to: {self.rtsp_url}")
            # CAP_FFMPEG is explicitly used for better RTSP handling
            self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            
            if self.cap.isOpened():
                self.is_streaming = True
                self.timer.start(10) # Fast refresh
                self.btn_control.setText("Stop Stream")
            else:
                self.image_label.setText("FAILED: Is the camera 'running' in Node-RED?")
        else:
            self.stop_stream()

    def stop_stream(self):
        self.is_streaming = False
        self.timer.stop()
        if hasattr(self, 'cap'):
            self.cap.release()
        self.image_label.setText("Stream Disconnected")
        self.btn_control.setText("Start Stream")

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = frame.shape
            q_img = QImage(frame.data, w, h, ch * w, QImage.Format.Format_RGB888)
            self.image_label.setPixmap(QPixmap.fromImage(q_img).scaled(
                self.image_label.width(), self.image_label.height(), 
                Qt.AspectRatioMode.KeepAspectRatio))
        else:
            print("Dropped frame or lost connection.")
            self.stop_stream()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ReCameraGUI()
    window.show()
    sys.exit(app.exec())