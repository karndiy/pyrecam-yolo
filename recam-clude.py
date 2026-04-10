"""
Vital Sign Monitor Detection - RTSP Stream Viewer
จับภาพ monitor vitasign และโชว์ขยาย พร้อมวัดขนาดและระยะห่าง
"""

import cv2
import tkinter as tk
from tkinter import ttk, font
import numpy as np
from PIL import Image, ImageTk
import threading
import time
import math


class VitalSignMonitorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🏥 Vital Sign Monitor Detector")
        self.root.configure(bg="#0a0e1a")
        self.root.geometry("1400x820")
        self.root.resizable(True, True)

        # RTSP Config
        self.camera_ip = "192.168.42.1"
        self.rtsp_url = f"rtsp://admin:123456@{self.camera_ip}:554/live"

        # State
        self.cap = None
        self.running = False
        self.frame = None
        self.lock = threading.Lock()
        self.detected_monitor = None
        self.monitor_info = {"width_cm": 0, "height_cm": 0, "distance_cm": 0, "bbox": None}

        # Known reference: typical vital sign monitor screen ~35cm wide
        self.KNOWN_MONITOR_WIDTH_CM = 35.0
        # Camera focal length (pixels) — estimated or calibrated
        # For a typical webcam with ~60° FOV at 1920px: f ≈ 1920/(2*tan(30°)) ≈ 1662
        self.FOCAL_LENGTH_PX = 1000  # adjust per camera

        self._build_ui()
        self._start_stream()

    # ──────────────────────────────────────────
    #  UI BUILD
    # ──────────────────────────────────────────
    def _build_ui(self):
        # ── Top bar
        topbar = tk.Frame(self.root, bg="#0d1220", height=48)
        topbar.pack(fill=tk.X, side=tk.TOP)
        topbar.pack_propagate(False)

        tk.Label(
            topbar, text="⬡  VITAL SIGN MONITOR DETECTOR",
            bg="#0d1220", fg="#00e5ff",
            font=("Courier New", 14, "bold")
        ).pack(side=tk.LEFT, padx=20, pady=10)

        self.status_var = tk.StringVar(value="● CONNECTING…")
        self.status_lbl = tk.Label(
            topbar, textvariable=self.status_var,
            bg="#0d1220", fg="#ff6b35",
            font=("Courier New", 11, "bold")
        )
        self.status_lbl.pack(side=tk.RIGHT, padx=20)

        # ── Main area
        main = tk.Frame(self.root, bg="#0a0e1a")
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        # Left panel: zoom + info
        left = tk.Frame(main, bg="#0a0e1a", width=380)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        left.pack_propagate(False)

        # Zoom canvas
        zoom_header = tk.Label(
            left, text="[ MONITOR ZOOM ]",
            bg="#0a0e1a", fg="#00e5ff",
            font=("Courier New", 10, "bold")
        )
        zoom_header.pack(pady=(4, 2))

        self.zoom_canvas = tk.Canvas(
            left, width=360, height=270,
            bg="#060a14", highlightthickness=2,
            highlightbackground="#00e5ff"
        )
        self.zoom_canvas.pack(pady=(0, 10))

        # Info panel
        info_frame = tk.Frame(left, bg="#0d1220", relief=tk.FLAT, bd=0)
        info_frame.pack(fill=tk.X, padx=4)

        tk.Label(
            info_frame, text="[ MEASUREMENTS ]",
            bg="#0d1220", fg="#00e5ff",
            font=("Courier New", 10, "bold")
        ).pack(pady=(8, 4))

        self.info_vars = {}
        metrics = [
            ("width_px",    "Width (px)",        "#39ff14"),
            ("height_px",   "Height (px)",       "#39ff14"),
            ("width_cm",    "Width (cm)",         "#ffd700"),
            ("height_cm",   "Height (cm)",        "#ffd700"),
            ("distance_cm", "Distance (cm)",      "#ff6b35"),
            ("aspect",      "Aspect Ratio",       "#c0c0c0"),
        ]
        for key, label, color in metrics:
            row = tk.Frame(info_frame, bg="#0d1220")
            row.pack(fill=tk.X, padx=12, pady=2)
            tk.Label(row, text=f"{label}:", bg="#0d1220", fg="#888",
                     font=("Courier New", 9), width=16, anchor="w").pack(side=tk.LEFT)
            var = tk.StringVar(value="—")
            self.info_vars[key] = var
            tk.Label(row, textvariable=var, bg="#0d1220", fg=color,
                     font=("Courier New", 11, "bold"), anchor="e").pack(side=tk.RIGHT)

        # Detection toggle
        ctrl = tk.Frame(left, bg="#0a0e1a")
        ctrl.pack(fill=tk.X, padx=4, pady=10)

        self.detect_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            ctrl, text="Auto Detect Monitor",
            variable=self.detect_var,
            style="Toggle.TCheckbutton"
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            ctrl, text="⟳ RECONNECT",
            bg="#1a2540", fg="#00e5ff",
            font=("Courier New", 9, "bold"),
            relief=tk.FLAT, cursor="hand2",
            command=self._reconnect
        ).pack(side=tk.RIGHT, padx=6)

        # Focal length calibration
        cal_frame = tk.Frame(left, bg="#0d1220")
        cal_frame.pack(fill=tk.X, padx=4, pady=(0, 8))
        tk.Label(cal_frame, text="Known Width (cm):", bg="#0d1220", fg="#888",
                 font=("Courier New", 9)).pack(side=tk.LEFT, padx=8)
        self.known_width_var = tk.StringVar(value="35")
        tk.Entry(cal_frame, textvariable=self.known_width_var, width=6,
                 bg="#060a14", fg="#ffd700", font=("Courier New", 10),
                 insertbackground="white", relief=tk.FLAT).pack(side=tk.LEFT)
        tk.Button(
            cal_frame, text="SET",
            bg="#1a2540", fg="#ffd700",
            font=("Courier New", 8, "bold"),
            relief=tk.FLAT, cursor="hand2",
            command=self._update_known_width
        ).pack(side=tk.LEFT, padx=4)

        # ── Right panel: main stream
        right = tk.Frame(main, bg="#0a0e1a")
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        stream_header = tk.Label(
            right, text="[ LIVE RTSP STREAM ]",
            bg="#0a0e1a", fg="#00e5ff",
            font=("Courier New", 10, "bold")
        )
        stream_header.pack(pady=(4, 2))

        self.stream_canvas = tk.Canvas(
            right, bg="#060a14",
            highlightthickness=2,
            highlightbackground="#1a2540"
        )
        self.stream_canvas.pack(fill=tk.BOTH, expand=True)

        # FPS label
        self.fps_var = tk.StringVar(value="FPS: —")
        tk.Label(
            right, textvariable=self.fps_var,
            bg="#0a0e1a", fg="#555",
            font=("Courier New", 9)
        ).pack(anchor="e", padx=8)

    # ──────────────────────────────────────────
    #  STREAM
    # ──────────────────────────────────────────
    def _start_stream(self):
        self.running = True
        self.stream_thread = threading.Thread(target=self._read_stream, daemon=True)
        self.stream_thread.start()
        self._update_ui()

    def _read_stream(self):
        self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            self.status_var.set("● FAILED — CHECK IP/URL")
            self.status_lbl.config(fg="#ff2244")
            return

        self.status_var.set("● LIVE")
        self.status_lbl.config(fg="#39ff14")

        fps_counter, fps_start = 0, time.time()
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.status_var.set("● RECONNECTING…")
                self.status_lbl.config(fg="#ff6b35")
                time.sleep(2)
                self.cap.release()
                self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                continue

            if self.detect_var.get():
                frame, info = self._detect_monitor(frame)
                with self.lock:
                    self.monitor_info = info
            else:
                with self.lock:
                    self.monitor_info = {"width_cm": 0, "height_cm": 0,
                                         "distance_cm": 0, "bbox": None}

            with self.lock:
                self.frame = frame.copy()

            fps_counter += 1
            elapsed = time.time() - fps_start
            if elapsed >= 1.0:
                fps = fps_counter / elapsed
                self.fps_var.set(f"FPS: {fps:.1f}")
                fps_counter, fps_start = 0, time.time()

    def _reconnect(self):
        if self.cap:
            self.cap.release()
        self.status_var.set("● RECONNECTING…")
        self.status_lbl.config(fg="#ff6b35")

    # ──────────────────────────────────────────
    #  DETECTION
    # ──────────────────────────────────────────
    def _detect_monitor(self, frame):
        """Detect the vital sign monitor screen using edge/contour detection."""
        info = {"width_px": 0, "height_px": 0, "width_cm": 0,
                "height_cm": 0, "distance_cm": 0, "bbox": None}

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Edge detection
        edges = cv2.Canny(blur, 30, 100)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=2)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_bbox = None
        best_area = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Filter tiny / huge
            if area < (w * h * 0.02) or area > (w * h * 0.85):
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

            # Prefer quadrilaterals (monitor shape)
            if len(approx) >= 4:
                x, y, bw, bh = cv2.boundingRect(approx)
                aspect = bw / bh if bh > 0 else 0
                # Monitors are typically 1.2~2.2 wide:tall
                if 1.0 < aspect < 2.5 and area > best_area:
                    best_area = area
                    best_bbox = (x, y, bw, bh)

        if best_bbox:
            x, y, bw, bh = best_bbox
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 3)

            # Corner markers
            corner_len = 20
            for cx, cy in [(x, y), (x+bw, y), (x, y+bh), (x+bw, y+bh)]:
                dx = corner_len if cx == x else -corner_len
                dy = corner_len if cy == y else -corner_len
                cv2.line(frame, (cx, cy), (cx+dx, cy), (0, 230, 255), 3)
                cv2.line(frame, (cx, cy), (cx, cy+dy), (0, 230, 255), 3)

            # Compute real-world size
            try:
                known_w = float(self.known_width_var.get())
            except ValueError:
                known_w = self.KNOWN_MONITOR_WIDTH_CM

            scale_cm_per_px = known_w / bw  # cm per pixel
            width_cm  = bw * scale_cm_per_px
            height_cm = bh * scale_cm_per_px

            # Distance estimation: D = (known_width_cm * focal_px) / width_px
            distance_cm = (known_w * self.FOCAL_LENGTH_PX) / bw

            info.update({
                "width_px":    bw,
                "height_px":   bh,
                "width_cm":    round(width_cm, 1),
                "height_cm":   round(height_cm, 1),
                "distance_cm": round(distance_cm, 1),
                "bbox":        best_bbox,
            })

            # Overlay text
            label = (f"W:{width_cm:.1f}cm  H:{height_cm:.1f}cm  "
                     f"Dist:{distance_cm:.0f}cm")
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 2)

        return frame, info

    # ──────────────────────────────────────────
    #  UI UPDATE LOOP
    # ──────────────────────────────────────────
    def _update_ui(self):
        if not self.running:
            return

        with self.lock:
            frame = self.frame.copy() if self.frame is not None else None
            info  = dict(self.monitor_info)

        if frame is not None:
            # ── Main stream
            cw = self.stream_canvas.winfo_width()
            ch = self.stream_canvas.winfo_height()
            if cw > 10 and ch > 10:
                img = self._cv2_to_tk(frame, cw, ch)
                self.stream_canvas.delete("all")
                self.stream_canvas.create_image(cw//2, ch//2, image=img, anchor=tk.CENTER)
                self.stream_canvas._img = img  # prevent GC

            # ── Zoom panel
            bbox = info.get("bbox")
            if bbox:
                x, y, bw, bh = bbox
                # Add padding
                pad = 10
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(frame.shape[1], x + bw + pad)
                y2 = min(frame.shape[0], y + bh + pad)
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    zoom_img = self._cv2_to_tk(crop, 360, 270)
                    self.zoom_canvas.delete("all")
                    self.zoom_canvas.create_image(180, 135, image=zoom_img, anchor=tk.CENTER)
                    self.zoom_canvas._img = zoom_img

            # ── Info labels
            self._update_info(info)

        self.root.after(33, self._update_ui)  # ~30 fps UI

    def _update_info(self, info):
        wp = info.get("width_px", 0)
        hp = info.get("height_px", 0)
        wc = info.get("width_cm", 0)
        hc = info.get("height_cm", 0)
        dc = info.get("distance_cm", 0)

        fmt = lambda v, unit: f"{v} {unit}" if v else "—"

        self.info_vars["width_px"].set(fmt(wp, "px"))
        self.info_vars["height_px"].set(fmt(hp, "px"))
        self.info_vars["width_cm"].set(fmt(wc, "cm") if wc else "—")
        self.info_vars["height_cm"].set(fmt(hc, "cm") if hc else "—")
        self.info_vars["distance_cm"].set(fmt(dc, "cm") if dc else "—")
        if wp and hp:
            self.info_vars["aspect"].set(f"{wp/hp:.2f} : 1")
        else:
            self.info_vars["aspect"].set("—")

    # ──────────────────────────────────────────
    #  HELPERS
    # ──────────────────────────────────────────
    def _cv2_to_tk(self, frame, tw, th):
        """Resize BGR frame to fit (tw x th) and return ImageTk."""
        fh, fw = frame.shape[:2]
        scale = min(tw / fw, th / fh)
        nw, nh = int(fw * scale), int(fh * scale)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return ImageTk.PhotoImage(Image.fromarray(rgb))

    def _update_known_width(self):
        try:
            v = float(self.known_width_var.get())
            self.KNOWN_MONITOR_WIDTH_CM = v
        except ValueError:
            pass

    def on_close(self):
        self.running = False
        time.sleep(0.2)
        if self.cap:
            self.cap.release()
        self.root.destroy()


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app = VitalSignMonitorApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()