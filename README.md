# 🏥 Vital Sign Monitor Detector (Pro Version)

A real-time Python desktop application for detecting, tracking, and analyzing vital sign monitors from live RTSP camera streams. Powered by **YOLOv8**, **OpenCV**, and **Tkinter**, this tool automatically finds screens, flattens them using perspective transformation, and estimates their real-world dimensions and distance from the camera.

## ✨ Key Features

* **🧠 AI-Powered Detection (YOLOv8):** Fast and accurate detection of monitors/screens even from a distance or in cluttered environments.
* **⚡ Real-Time Multi-Threading:** Separated camera streaming and AI inference into different threads to eliminate lag and ensure smooth FPS.
* **📐 Perspective Transformation (Warp):** Automatically crops and flattens angled screens into a perfect 2D view for easy reading.
* **📏 Distance & Size Estimation:** Calculates the real-world distance (cm) and dimensions of the monitor using focal length calibration and a known reference width.
* **🔍 Enhanced Monitor Zoom:** The cropped monitor view is proportionally scaled and sharpened using OpenCV's Unsharp Mask for maximum clarity.
* **📸 Snapshot Capture:** Save the enhanced, cropped monitor view directly to your local drive with a single click.

## 🛠️ Prerequisites

Ensure you have Python 3.8+ installed. It is highly recommended to run this project inside a Virtual Environment to prevent dependency conflicts.

* Python 3.x
* A working RTSP Camera stream (or Webcam for testing)

## 🚀 Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/karndiy/karndiy.github.io.git](https://github.com/karndiy/karndiy.github.io.git)
   cd karndiy.github.io