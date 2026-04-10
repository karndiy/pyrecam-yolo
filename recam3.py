import sys
import cv2
import os
import requests
from PyQt6.QtWidgets import (QApplication, QWidget, QLabel, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QSlider)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QTimer, Qt

# Force TCP for stability
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

class ReCameraGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.camera_ip = "192.168.42.1"
        self.rtsp_url = f"rtsp://admin:123456@{self.camera_ip}:554/live"
        self.is_streaming = False
        
        self.setWindowTitle("reCamera Advanced Control")
        self.resize(1000, 800)

        # Main Layout
        self.main_layout = QVBoxLayout()

        # 1. Video Display
        self.image_label = QLabel("Click Start")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: black;")
        self.main_layout.addWidget(self.image_label)

        # 2. Controls Row (Sliders)
        self.controls_layout = QHBoxLayout()

        # Focus Slider
        self.focus_layout = QVBoxLayout()
        self.focus_layout.addWidget(QLabel("Focus"))
        self.focus_slider = QSlider(Qt.Orientation.Horizontal)
        self.focus_slider.setRange(0, 255) # Standard reCamera focus range
        self.focus_slider.setValue(120)
        self.focus_slider.valueChanged.connect(self.update_camera_params)
        self.focus_layout.addWidget(self.focus_slider)
        self.controls_layout.addLayout(self.focus_layout)

        # Zoom Slider
        self.zoom_layout = QVBoxLayout()
        self.zoom_layout.addWidget(QLabel("Digital Zoom"))
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(1, 10) # 1x to 10x
        self.zoom_slider.setValue(1)
        self.zoom_slider.valueChanged.connect(self.update_camera_params)
        self.zoom_layout.addWidget(self.zoom_slider)
        self.controls_layout.addLayout(self.zoom_layout)

        self.main_layout.addLayout(self.controls_layout)

        # 3. Start/Stop Button
        self.btn_control = QPushButton("Start Stream")
        self.btn_control.clicked.connect(self.toggle_stream)
        self.main_layout.addWidget(self.btn_control)

        self.setLayout(self.main_layout)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def update_camera_params(self):
        """Sends HTTP commands to reCamera to adjust hardware/firmware settings"""
        focus_val = self.focus_slider.value()
        zoom_val = self.zoom_slider.value()
        
        # Note: These endpoint paths may vary based on your specific SSCMA/Firmware version
        # Usually, reCamera accepts parameters via the SSCMA API or simple GET requests
        try:
            # Example API call to adjust focus
            requests.get(f"http://{self.camera_ip}/api/v1/camera/focus?value={focus_val}", timeout=0.5)
            # Example API call for digital zoom
            requests.get(f"http://{self.camera_ip}/api/v1/camera/zoom?value={zoom_val}", timeout=0.5)
        except Exception as e:
            # We don't want to crash the GUI if the API doesn't respond
            pass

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
        self.image_label.setText("Disconnected")
        self.btn_control.setText("Start Stream")

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            # Apply digital zoom locally if camera hardware zoom isn't available
            zoom = self.zoom_slider.value()
            if zoom > 1:
                h, w = frame.shape[:2]
                # Calculate cropping area
                cw, ch = int(w/zoom), int(h/zoom)
                x1, y1 = int((w-cw)/2), int((h-ch)/2)
                frame = frame[y1:y1+ch, x1:x1+cw]
                frame = cv2.resize(frame, (w, h))

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = frame.shape
            q_img = QImage(frame.data, w, h, ch * w, QImage.Format.Format_RGB888)
            self.image_label.setPixmap(QPixmap.fromImage(q_img).scaled(
                self.image_label.width(), self.image_label.height(), 
                Qt.AspectRatioMode.KeepAspectRatio))
        else:
            self.stop_stream()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ReCameraGUI()
    window.show()
    sys.exit(app.exec())