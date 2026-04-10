"""
Vital Sign Monitor Detection - RTSP Stream Viewer
จับภาพ monitor vitasign และโชว์ขยาย พร้อมวัดขนาดและระยะห่าง
v2 — improved detection: จับ monitor จริง ไม่ใช่ทั้งภาพ
"""

import cv2
import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageTk
import threading
import time


class VitalSignMonitorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🏥 Vital Sign Monitor Detector v2")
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
        self.monitor_info = {
            "width_px": 0, "height_px": 0,
            "width_cm": 0, "height_cm": 0,
            "distance_cm": 0, "bbox": None
        }

        # Calibration
        self.KNOWN_MONITOR_WIDTH_CM = 35.0
        self.FOCAL_LENGTH_PX = 1000

        self._build_ui()
        self._start_stream()

    # ──────────────────────────────────────────
    #  UI BUILD
    # ──────────────────────────────────────────
    def _build_ui(self):
        # Top bar
        topbar = tk.Frame(self.root, bg="#0d1220", height=48)
        topbar.pack(fill=tk.X, side=tk.TOP)
        topbar.pack_propagate(False)

        tk.Label(
            topbar, text="⬡  VITAL SIGN MONITOR DETECTOR  v2",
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

        # Main area
        main = tk.Frame(self.root, bg="#0a0e1a")
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        # ── Left panel
        left = tk.Frame(main, bg="#0a0e1a", width=390)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        left.pack_propagate(False)

        # Zoom
        tk.Label(left, text="[ MONITOR ZOOM ]",
                 bg="#0a0e1a", fg="#00e5ff",
                 font=("Courier New", 10, "bold")).pack(pady=(4, 2))

        self.zoom_canvas = tk.Canvas(
            left, width=370, height=235,
            bg="#060a14", highlightthickness=2,
            highlightbackground="#00e5ff"
        )
        self.zoom_canvas.pack(pady=(0, 8))

        # Measurements
        info_frame = tk.Frame(left, bg="#0d1220")
        info_frame.pack(fill=tk.X, padx=4)

        tk.Label(info_frame, text="[ MEASUREMENTS ]",
                 bg="#0d1220", fg="#00e5ff",
                 font=("Courier New", 10, "bold")).pack(pady=(8, 4))

        self.info_vars = {}
        metrics = [
            ("width_px",    "Width  (px)",    "#39ff14"),
            ("height_px",   "Height (px)",    "#39ff14"),
            ("width_cm",    "Width  (cm)",    "#ffd700"),
            ("height_cm",   "Height (cm)",    "#ffd700"),
            ("distance_cm", "Distance (cm)",  "#ff6b35"),
            ("aspect",      "Aspect Ratio",   "#c0c0c0"),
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

        # Controls
        ctrl = tk.Frame(left, bg="#0a0e1a")
        ctrl.pack(fill=tk.X, padx=4, pady=6)

        self.detect_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            ctrl, text="Auto Detect Monitor",
            variable=self.detect_var,
            bg="#0a0e1a", fg="#aaa",
            selectcolor="#0a0e1a",
            activebackground="#0a0e1a",
            font=("Courier New", 9)
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            ctrl, text="⟳ RECONNECT",
            bg="#1a2540", fg="#00e5ff",
            font=("Courier New", 9, "bold"),
            relief=tk.FLAT, cursor="hand2",
            command=self._reconnect
        ).pack(side=tk.RIGHT, padx=6)

        # Calibration
        cal = tk.Frame(left, bg="#0d1220")
        cal.pack(fill=tk.X, padx=4, pady=(0, 4))

        for r, (lbl_text, var_name, def_val, col, cmd) in enumerate([
            ("Known Width (cm):",   "known_width_var", "35",   "#ffd700", self._update_known_width),
            ("Focal Length (px):",  "focal_var",       "1000", "#ff6b35", self._update_focal),
        ]):
            tk.Label(cal, text=lbl_text, bg="#0d1220", fg="#888",
                     font=("Courier New", 9), width=18, anchor="w"
                     ).grid(row=r, column=0, padx=8, pady=3, sticky="w")
            var = tk.StringVar(value=def_val)
            setattr(self, var_name, var)
            tk.Entry(cal, textvariable=var, width=7,
                     bg="#060a14", fg=col, font=("Courier New", 10),
                     insertbackground="white", relief=tk.FLAT
                     ).grid(row=r, column=1)
            tk.Button(cal, text="SET", bg="#1a2540", fg=col,
                      font=("Courier New", 8, "bold"), relief=tk.FLAT,
                      cursor="hand2", command=cmd
                      ).grid(row=r, column=2, padx=4)

        # Detection tuning
        tune = tk.Frame(left, bg="#0d1220")
        tune.pack(fill=tk.X, padx=4, pady=(0, 4))
        tk.Label(tune, text="[ DETECTION TUNING ]",
                 bg="#0d1220", fg="#00e5ff",
                 font=("Courier New", 9, "bold")).pack(pady=(6, 2))

        self.min_area_var = tk.DoubleVar(value=3.0)
        self.max_area_var = tk.DoubleVar(value=55.0)

        for var, label, default, color in [
            (self.min_area_var, "Min Area %", 3,  "#39ff14"),
            (self.max_area_var, "Max Area %", 55, "#ffd700"),
        ]:
            rw = tk.Frame(tune, bg="#0d1220")
            rw.pack(fill=tk.X, padx=8, pady=1)
            tk.Label(rw, text=f"{label}:", bg="#0d1220", fg="#888",
                     font=("Courier New", 8), width=12, anchor="w").pack(side=tk.LEFT)
            lbl = tk.Label(rw, text=f"{default}%", bg="#0d1220", fg=color,
                           font=("Courier New", 8), width=5)
            lbl.pack(side=tk.RIGHT)
            tk.Scale(rw, from_=1, to=90, orient=tk.HORIZONTAL,
                     variable=var, bg="#0d1220", fg=color,
                     troughcolor="#1a2540", highlightthickness=0, bd=0,
                     showvalue=False, length=150,
                     command=lambda v, l=lbl: l.config(text=f"{float(v):.0f}%")
                     ).pack(side=tk.LEFT)

        # ── Right panel
        right = tk.Frame(main, bg="#0a0e1a")
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(right, text="[ LIVE RTSP STREAM ]",
                 bg="#0a0e1a", fg="#00e5ff",
                 font=("Courier New", 10, "bold")).pack(pady=(4, 2))

        self.stream_canvas = tk.Canvas(
            right, bg="#060a14",
            highlightthickness=2,
            highlightbackground="#1a2540"
        )
        self.stream_canvas.pack(fill=tk.BOTH, expand=True)

        self.fps_var = tk.StringVar(value="FPS: —")
        tk.Label(right, textvariable=self.fps_var,
                 bg="#0a0e1a", fg="#555",
                 font=("Courier New", 9)).pack(anchor="e", padx=8)

    # ──────────────────────────────────────────
    #  STREAM
    # ──────────────────────────────────────────
    def _start_stream(self):
        self.running = True
        threading.Thread(target=self._read_stream, daemon=True).start()
        self._update_ui()

    def _read_stream(self):
        self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            self.root.after(0, lambda: (
                self.status_var.set("● FAILED — CHECK IP/URL"),
                self.status_lbl.config(fg="#ff2244")
            ))
            return

        self.root.after(0, lambda: (
            self.status_var.set("● LIVE"),
            self.status_lbl.config(fg="#39ff14")
        ))

        fps_count, fps_t = 0, time.time()
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.root.after(0, lambda: (
                    self.status_var.set("● RECONNECTING…"),
                    self.status_lbl.config(fg="#ff6b35")
                ))
                time.sleep(2)
                self.cap.release()
                self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                continue

            info = {"width_px": 0, "height_px": 0, "width_cm": 0,
                    "height_cm": 0, "distance_cm": 0, "bbox": None}

            if self.detect_var.get():
                frame, info = self._detect_monitor(frame)

            with self.lock:
                self.frame = frame.copy()
                self.monitor_info = info

            fps_count += 1
            elapsed = time.time() - fps_t
            if elapsed >= 1.0:
                self.fps_var.set(f"FPS: {fps_count/elapsed:.1f}")
                fps_count, fps_t = 0, time.time()

    # ──────────────────────────────────────────
    #  DETECTION v2
    # ──────────────────────────────────────────
    def _detect_monitor(self, frame):
        info = {"width_px": 0, "height_px": 0, "width_cm": 0,
                "height_cm": 0, "distance_cm": 0, "bbox": None}

        h, w = frame.shape[:2]
        frame_area = w * h
        min_ratio = self.min_area_var.get() / 100.0
        max_ratio = self.max_area_var.get() / 100.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)

        # Combined edge map
        edges = cv2.Canny(blur, 25, 80)
        thresh = cv2.adaptiveThreshold(
            blur, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 15, 4
        )
        combined = cv2.bitwise_or(edges, thresh)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        best_score = -1
        best_bbox = None

        for cnt in contours:
            area = cv2.contourArea(cnt)

            # ★ Key fix: strict area range — exclude near-full-frame contours
            if area < frame_area * min_ratio:
                continue
            if area > frame_area * max_ratio:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            if bh == 0:
                continue

            # Exclude contours touching frame edges (likely full-image edge noise)
            margin = 5
            if x <= margin or y <= margin or (x+bw) >= (w-margin) or (y+bh) >= (h-margin):
                continue

            aspect = bw / bh
            if aspect < 1.1 or aspect > 2.5:
                continue

            # Rectangularity score
            rect_area = bw * bh
            fill = area / rect_area if rect_area > 0 else 0
            score = fill * area  # prefer large, filled rectangles

            if score > best_score:
                best_score = score
                best_bbox = (x, y, bw, bh)

        if best_bbox:
            x, y, bw, bh = best_bbox

            # Green box + cyan corner markers
            cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0, 255, 0), 3)
            clen = 22
            for cx, cy in [(x, y), (x+bw, y), (x, y+bh), (x+bw, y+bh)]:
                dx = clen if cx == x else -clen
                dy = clen if cy == y else -clen
                cv2.line(frame, (cx, cy), (cx+dx, cy), (0, 220, 255), 3)
                cv2.line(frame, (cx, cy), (cx, cy+dy), (0, 220, 255), 3)

            # Measurements
            try:
                known_w = float(self.known_width_var.get())
            except ValueError:
                known_w = self.KNOWN_MONITOR_WIDTH_CM

            height_cm   = round(bh * (known_w / bw), 1)
            distance_cm = round((known_w * self.FOCAL_LENGTH_PX) / bw, 1)

            info.update({
                "width_px":    bw,
                "height_px":   bh,
                "width_cm":    round(known_w, 1),
                "height_cm":   height_cm,
                "distance_cm": distance_cm,
                "bbox":        best_bbox,
            })

            # Overlay text with black background
            lbl = f"W:{known_w:.0f}cm  H:{height_cm:.1f}cm  Dist:{distance_cm:.0f}cm"
            (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (x, y-lh-16), (x+lw+8, y-4), (0, 0, 0), -1)
            cv2.putText(frame, lbl, (x+4, y-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 2)

        return frame, info

    # ──────────────────────────────────────────
    #  UI UPDATE
    # ──────────────────────────────────────────
    def _update_ui(self):
        if not self.running:
            return

        with self.lock:
            frame = self.frame.copy() if self.frame is not None else None
            info  = dict(self.monitor_info)

        if frame is not None:
            cw = self.stream_canvas.winfo_width()
            ch = self.stream_canvas.winfo_height()
            if cw > 10 and ch > 10:
                img = self._cv2_to_tk(frame, cw, ch)
                self.stream_canvas.delete("all")
                self.stream_canvas.create_image(cw//2, ch//2, image=img, anchor=tk.CENTER)
                self.stream_canvas._img = img

            bbox = info.get("bbox")
            if bbox:
                x, y, bw, bh = bbox
                pad = 14
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(frame.shape[1], x + bw + pad)
                y2 = min(frame.shape[0], y + bh + pad)
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    zi = self._cv2_to_tk(crop, 370, 235)
                    self.zoom_canvas.delete("all")
                    self.zoom_canvas.create_image(185, 118, image=zi, anchor=tk.CENTER)
                    self.zoom_canvas._img = zi

            self._update_info(info)

        self.root.after(33, self._update_ui)

    def _update_info(self, info):
        wp = info.get("width_px", 0)
        hp = info.get("height_px", 0)
        wc = info.get("width_cm", 0)
        hc = info.get("height_cm", 0)
        dc = info.get("distance_cm", 0)
        self.info_vars["width_px"].set(f"{wp} px" if wp else "—")
        self.info_vars["height_px"].set(f"{hp} px" if hp else "—")
        self.info_vars["width_cm"].set(f"{wc} cm" if wc else "—")
        self.info_vars["height_cm"].set(f"{hc} cm" if hc else "—")
        self.info_vars["distance_cm"].set(f"{dc} cm" if dc else "—")
        self.info_vars["aspect"].set(f"{wp/hp:.2f} : 1" if wp and hp else "—")

    # ──────────────────────────────────────────
    #  HELPERS
    # ──────────────────────────────────────────
    def _cv2_to_tk(self, frame, tw, th):
        fh, fw = frame.shape[:2]
        scale = min(tw / fw, th / fh)
        nw, nh = int(fw * scale), int(fh * scale)
        rgb = cv2.cvtColor(
            cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB
        )
        return ImageTk.PhotoImage(Image.fromarray(rgb))

    def _update_known_width(self):
        try:
            self.KNOWN_MONITOR_WIDTH_CM = float(self.known_width_var.get())
        except ValueError:
            pass

    def _update_focal(self):
        try:
            self.FOCAL_LENGTH_PX = float(self.focal_var.get())
        except ValueError:
            pass

    def _reconnect(self):
        if self.cap:
            self.cap.release()
        self.status_var.set("● RECONNECTING…")
        self.status_lbl.config(fg="#ff6b35")

    def on_close(self):
        self.running = False
        time.sleep(0.15)
        if self.cap:
            self.cap.release()
        self.root.destroy()


# ─────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app = VitalSignMonitorApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
