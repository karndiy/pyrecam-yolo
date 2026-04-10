import sys
import cv2
from PyQt6.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout, QPushButton
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QTimer, Qt

class ReCameraGUI(QWidget):
    def __init__(self):
        super().__init__()

        # --- Configuration ---
        self.rtsp_url = "rtsp://admin:123456@192.168.42.1:554/live"
        self.is_streaming = False
        
        # --- UI Setup ---
        self.setWindowTitle("reCamera Stream Monitor")
        self.resize(800, 600)

        self.layout = QVBoxLayout()

        # Video Display Label
        self.image_label = QLabel("Stream Offline")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: black; color: white; font-weight: bold;")
        self.layout.addWidget(self.image_label)

        # Control Button
        self.btn_control = QPushButton("Start Stream")
        self.btn_control.clicked.connect(self.toggle_stream)
        self.layout.addWidget(self.btn_control)

        self.setLayout(self.layout)

        # --- Timer for Frame Updates ---
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def toggle_stream(self):
        if not self.is_streaming:
            self.cap = cv2.VideoCapture(self.rtsp_url)
            if self.cap.isOpened():
                self.is_streaming = True
                self.timer.start(30)  # ~30 FPS
                self.btn_control.setText("Stop Stream")
            else:
                self.image_label.setText("Error: Connection Failed")
        else:
            self.stop_stream()

    def stop_stream(self):
        self.is_streaming = False
        self.timer.stop()
        if hasattr(self, 'cap'):
            self.cap.release()
        self.image_label.clear()
        self.image_label.setText("Stream Offline")
        self.btn_control.setText("Start Stream")

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            # Convert OpenCV BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert to QImage
            height, width, channel = frame.shape
            bytes_per_line = 3 * width
            q_img = QImage(frame.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
            
            # Show in Label (Scaling to fit window)
            pixmap = QPixmap.fromImage(q_img)
            self.image_label.setPixmap(pixmap.scaled(
                self.image_label.width(), 
                self.image_label.height(), 
                Qt.AspectRatioMode.KeepAspectRatio
            ))
        else:
            self.stop_stream()

    def closeEvent(self, event):
        self.stop_stream()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ReCameraGUI()
    window.show()
    sys.exit(app.exec())