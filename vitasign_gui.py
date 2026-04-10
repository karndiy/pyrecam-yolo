"""
Monitor Vitasign Detector – Python GUI (Tkinter + OpenCV)
=========================================================
Layout:
  ┌─────────────────────────────────────────────────────┐
  │  [Monitor Focus – Crop]  │  [Full RTSP Frame]       │
  │  (top-left panel)        │  with detection overlay  │
  ├──────────────────────────┴─────────────────────────-┤
  │  Vital Stats panel  (BBox / Distance / W / H)        │
  └─────────────────────────────────────────────────────┘
Keys / Buttons:
  Start / Stop stream   Screenshot   Calibrate focal
"""

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import cv2
import numpy as np
import threading
import time
from PIL import Image, ImageTk
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────
CAMERA_IP        = "192.168.42.1"
RTSP_URL         = f"rtsp://admin:123456@{CAMERA_IP}:554/live"
KNOWN_W_CM       = 30.0          # actual monitor width (cm)
FOCAL_PX         = 800.0         # calibrated focal length (px)
MIN_AREA         = 3_000         # minimum contour area (px²)
RECONNECT_DELAY  = 3             # seconds

# Panel sizes
FOCUS_W, FOCUS_H = 420, 260      # focused monitor panel
MAIN_W,  MAIN_H  = 680, 420      # full-frame panel

# HSV ranges for waveform colours
GREEN_LO  = np.array([40,  80,  80])
GREEN_HI  = np.array([90, 255, 255])
YELLOW_LO = np.array([20,  80,  80])
YELLOW_HI = np.array([40, 255, 255])

# ── Colour palette (dark medical theme) ────────────────────────────────────────
PAL = dict(
    bg       ="#07090f",
    panel    ="#0d1220",
    border   ="#1a2540",
    accent   ="#00e5a0",       # green
    accent2  ="#f0d060",       # yellow
    accent3  ="#40c8ff",       # cyan
    red      ="#ff3c5a",
    text     ="#d0ddf0",
    dim      ="#4a5570",
    header   ="#ffffff",
)

FONT_MONO = ("Courier New", 10)
FONT_LG   = ("Courier New", 13, "bold")
FONT_SM   = ("Courier New", 9)


# ─────────────────────────────────────────────────────────────────────────────
# Detection engine (same logic as monitor_detect.py)
# ─────────────────────────────────────────────────────────────────────────────
class Detector:
    def __init__(self):
        self.focal_px = FOCAL_PX

    def detect(self, frame):
        hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mg    = cv2.inRange(hsv, GREEN_LO,  GREEN_HI)
        my    = cv2.inRange(hsv, YELLOW_LO, YELLOW_HI)
        mask  = cv2.bitwise_or(mg, my)
        k25   = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        mask  = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,  k25, iterations=3)
        mask  = cv2.morphologyEx(mask, cv2.MORPH_DILATE, k25, iterations=2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        results = []
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < MIN_AREA:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            ar = w / (h + 1e-6)
            if not (0.8 <= ar <= 4.5):
                continue
            cx, cy   = x + w // 2, y + h // 2
            dist_cm  = (KNOWN_W_CM * self.focal_px) / w
            dist_m   = dist_cm / 100.0
            w_cm     = (w * dist_cm) / self.focal_px
            h_cm     = (h * dist_cm) / self.focal_px
            results.append(dict(
                x=x, y=y, w=w, h=h,
                cx=cx, cy=cy,
                dist_m=dist_m, w_cm=w_cm, h_cm=h_cm, area=area))
        results.sort(key=lambda r: r["area"], reverse=True)
        return results

    def calibrate(self, pixel_w, real_dist_m):
        self.focal_px = (pixel_w * real_dist_m * 100) / KNOWN_W_CM
        return self.focal_px


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers (OpenCV)
# ─────────────────────────────────────────────────────────────────────────────
FONT_CV = cv2.FONT_HERSHEY_SIMPLEX
COLORS  = [(0, 230, 100), (220, 220, 0), (0, 180, 255)]


def draw_overlay(frame, detections):
    for i, d in enumerate(detections[:3]):
        x, y, w, h = d['x'], d['y'], d['w'], d['h']
        clr = COLORS[i % len(COLORS)]
        cv2.rectangle(frame, (x, y), (x+w, y+h), clr, 2)
        L = 18
        for sx, sy, dx, dy in [(x,y,1,1),(x+w,y,-1,1),(x,y+h,1,-1),(x+w,y+h,-1,-1)]:
            cv2.line(frame, (sx,sy), (sx+dx*L,sy), clr, 3)
            cv2.line(frame, (sx,sy), (sx,sy+dy*L), clr, 3)
        cv2.drawMarker(frame, (d['cx'], d['cy']), clr,
                       cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        label = (f"#{i+1} ({d['cx']},{d['cy']})  "
                 f"{d['w_cm']:.1f}x{d['h_cm']:.1f}cm  "
                 f"{d['dist_m']:.2f}m")
        cv2.putText(frame, label, (x, max(y-6, 14)),
                    FONT_CV, 0.40, clr, 1, cv2.LINE_AA)
    # timestamp
    ts = datetime.now().strftime("%H:%M:%S")
    cv2.putText(frame, ts,
                (frame.shape[1]-95, frame.shape[0]-8),
                FONT_CV, 0.42, (100, 120, 160), 1, cv2.LINE_AA)


def crop_monitor(frame, det, pad=10):
    """Crop & return the best-detected monitor with optional padding."""
    x = max(det['x'] - pad, 0)
    y = max(det['y'] - pad, 0)
    x2 = min(det['x'] + det['w'] + pad, frame.shape[1])
    y2 = min(det['y'] + det['h'] + pad, frame.shape[0])
    return frame[y:y2, x:x2]


def cv2_to_tk(img_bgr, max_w, max_h):
    """Resize BGR → ImageTk preserving aspect ratio."""
    h, w = img_bgr.shape[:2]
    scale = min(max_w / w, max_h / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    rgb     = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb))


# ─────────────────────────────────────────────────────────────────────────────
# Main GUI Application
# ─────────────────────────────────────────────────────────────────────────────
class VitalMonitorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Monitor Vitasign Detector")
        self.configure(bg=PAL["bg"])
        self.resizable(True, True)

        self.detector   = Detector()
        self._running   = False
        self._cap       = None
        self._thread    = None
        self._lock      = threading.Lock()
        self._frame_raw = None      # latest raw BGR frame
        self._detections= []
        self._fps_buf   = []
        self._t_prev    = time.time()
        self._screenshot_count = 0

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._tick()  # GUI refresh loop

    # ── UI construction ────────────────────────────────────────────────────────
    def _build_ui(self):
        # ── Header bar ──────────────────────────────────────────────────────
        hdr = tk.Frame(self, bg=PAL["panel"], height=44)
        hdr.pack(fill="x", side="top")
        tk.Label(hdr, text="◈  VITASIGN MONITOR DETECTOR",
                 bg=PAL["panel"], fg=PAL["accent"],
                 font=("Courier New", 13, "bold")).pack(side="left", padx=16, pady=8)
        self._lbl_time = tk.Label(hdr, text="",
                                  bg=PAL["panel"], fg=PAL["dim"],
                                  font=FONT_SM)
        self._lbl_time.pack(side="right", padx=16)
        self._lbl_status = tk.Label(hdr, text="● OFFLINE",
                                    bg=PAL["panel"], fg=PAL["red"],
                                    font=FONT_SM)
        self._lbl_status.pack(side="right", padx=10)

        # ── Main content area ────────────────────────────────────────────────
        content = tk.Frame(self, bg=PAL["bg"])
        content.pack(fill="both", expand=True, padx=10, pady=6)

        # LEFT column (Focus panel + Stats)
        left = tk.Frame(content, bg=PAL["bg"])
        left.pack(side="left", fill="y", padx=(0,6))

        self._build_focus_panel(left)
        self._build_stats_panel(left)

        # RIGHT column (Full frame)
        right = tk.Frame(content, bg=PAL["bg"])
        right.pack(side="left", fill="both", expand=True)

        self._build_main_panel(right)

        # ── Control bar ──────────────────────────────────────────────────────
        self._build_controls()

    def _labeled_frame(self, parent, title, w=None, h=None):
        outer = tk.Frame(parent, bg=PAL["border"], bd=0)
        if w and h:
            outer.configure(width=w+4, height=h+24)
            outer.pack_propagate(False)
        outer.pack(fill="x", pady=(0,6))
        tk.Label(outer, text=title,
                 bg=PAL["border"], fg=PAL["accent3"],
                 font=("Courier New", 8, "bold")).pack(anchor="w", padx=4, pady=(2,0))
        inner = tk.Frame(outer, bg=PAL["panel"])
        inner.pack(fill="both", expand=True, padx=2, pady=(0,2))
        return inner

    def _build_focus_panel(self, parent):
        frame = self._labeled_frame(parent, "▣  MONITOR FOCUS  (best detection)",
                                    FOCUS_W, FOCUS_H)
        self._focus_canvas = tk.Canvas(frame,
                                       width=FOCUS_W, height=FOCUS_H,
                                       bg="#020408", highlightthickness=0)
        self._focus_canvas.pack()
        # placeholder text
        self._focus_canvas.create_text(
            FOCUS_W//2, FOCUS_H//2, text="Waiting for stream…",
            fill=PAL["dim"], font=FONT_MONO)

    def _build_stats_panel(self, parent):
        frame = self._labeled_frame(parent, "▦  DETECTION STATS")
        frame.configure(width=FOCUS_W+4)

        def row(label, key):
            r = tk.Frame(frame, bg=PAL["panel"])
            r.pack(fill="x", padx=8, pady=2)
            tk.Label(r, text=label, bg=PAL["panel"], fg=PAL["dim"],
                     font=FONT_SM, width=14, anchor="w").pack(side="left")
            var = tk.StringVar(value="—")
            tk.Label(r, textvariable=var, bg=PAL["panel"],
                     fg=PAL["accent"], font=FONT_MONO,
                     anchor="w").pack(side="left")
            return var

        self._sv = {}
        self._sv["count"]    = row("Monitors",    "count")
        self._sv["bbox"]     = row("BBox (px)",   "bbox")
        self._sv["center"]   = row("Center",      "center")
        self._sv["pixel"]    = row("Pixel W×H",   "pixel")
        self._sv["width"]    = row("Width (cm)",  "width")
        self._sv["height"]   = row("Height (cm)", "height")
        self._sv["dist"]     = row("Distance",    "dist")
        self._sv["focal"]    = row("Focal (px)",  "focal")
        self._sv["fps"]      = row("FPS",         "fps")

        # colour coded distance indicator
        dist_row = tk.Frame(frame, bg=PAL["panel"])
        dist_row.pack(fill="x", padx=8, pady=(6,4))
        tk.Label(dist_row, text="Distance indicator",
                 bg=PAL["panel"], fg=PAL["dim"], font=FONT_SM).pack(anchor="w")
        self._dist_bar = ttk.Progressbar(dist_row, orient="horizontal",
                                          length=FOCUS_W-20, maximum=500)
        self._dist_bar.pack(fill="x", pady=2)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("green.Horizontal.TProgressbar",
                        background=PAL["accent"], troughcolor=PAL["border"])
        self._dist_bar.configure(style="green.Horizontal.TProgressbar")

    def _build_main_panel(self, parent):
        frame = self._labeled_frame(parent, "▤  FULL STREAM FRAME  (RTSP overlay)")
        self._main_canvas = tk.Canvas(frame,
                                      width=MAIN_W, height=MAIN_H,
                                      bg="#020408", highlightthickness=0)
        self._main_canvas.pack(fill="both", expand=True)
        self._main_canvas.create_text(
            MAIN_W//2, MAIN_H//2, text="No signal",
            fill=PAL["dim"], font=FONT_MONO)

    def _build_controls(self):
        bar = tk.Frame(self, bg=PAL["panel"], height=46)
        bar.pack(fill="x", side="bottom")

        btn_cfg = dict(font=("Courier New", 9, "bold"),
                       bd=0, padx=14, pady=6, cursor="hand2",
                       relief="flat", activeforeground="#ffffff")

        self._btn_start = tk.Button(
            bar, text="▶  START", command=self._start_stream,
            bg=PAL["accent"], fg=PAL["bg"],
            activebackground="#00b87a", **btn_cfg)
        self._btn_start.pack(side="left", padx=(12,4), pady=6)

        self._btn_stop = tk.Button(
            bar, text="■  STOP", command=self._stop_stream,
            bg=PAL["dim"], fg=PAL["header"],
            activebackground="#6a7590", state="disabled", **btn_cfg)
        self._btn_stop.pack(side="left", padx=4, pady=6)

        tk.Button(bar, text="📷  SCREENSHOT",
                  command=self._screenshot,
                  bg=PAL["border"], fg=PAL["accent3"],
                  activebackground="#253050", **btn_cfg
                  ).pack(side="left", padx=4, pady=6)

        tk.Button(bar, text="⊙  CALIBRATE",
                  command=self._calibrate,
                  bg=PAL["border"], fg=PAL["accent2"],
                  activebackground="#253050", **btn_cfg
                  ).pack(side="left", padx=4, pady=6)

        tk.Button(bar, text="📂  OPEN FILE",
                  command=self._open_file,
                  bg=PAL["border"], fg=PAL["text"],
                  activebackground="#253050", **btn_cfg
                  ).pack(side="left", padx=4, pady=6)

        self._lbl_fps = tk.Label(bar, text="FPS: —",
                                  bg=PAL["panel"], fg=PAL["dim"],
                                  font=FONT_SM)
        self._lbl_fps.pack(side="right", padx=16)

    # ── Stream thread ──────────────────────────────────────────────────────────
    def _stream_worker(self):
        url = RTSP_URL
        while self._running:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                self._set_status("OFFLINE", PAL["red"])
                time.sleep(RECONNECT_DELAY)
                continue
            self._set_status("LIVE", PAL["accent"])
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    self._set_status("RECONNECTING…", PAL["accent2"])
                    break
                # FPS
                now = time.time()
                self._fps_buf.append(1.0 / max(now - self._t_prev, 1e-6))
                self._t_prev = now
                if len(self._fps_buf) > 30:
                    self._fps_buf.pop(0)
                # Detect
                dets = self.detector.detect(frame)
                with self._lock:
                    self._frame_raw  = frame.copy()
                    self._detections = dets
            cap.release()
        self._set_status("OFFLINE", PAL["red"])

    def _set_status(self, txt, color):
        self.after(0, lambda: self._lbl_status.config(
            text=f"● {txt}", fg=color))

    # ── GUI refresh (runs on main thread via after()) ─────────────────────────
    def _tick(self):
        with self._lock:
            frame = self._frame_raw
            dets  = list(self._detections)

        if frame is not None:
            overlay = frame.copy()
            draw_overlay(overlay, dets)

            # ── Main panel ──────────────────────────────────────────────────
            main_w = self._main_canvas.winfo_width()  or MAIN_W
            main_h = self._main_canvas.winfo_height() or MAIN_H
            self._tk_main = cv2_to_tk(overlay, main_w, main_h)
            self._main_canvas.delete("all")
            self._main_canvas.create_image(
                main_w//2, main_h//2,
                image=self._tk_main, anchor="center")

            # ── Focus panel (best detection crop) ────────────────────────────
            self._focus_canvas.delete("all")
            if dets:
                crop = crop_monitor(frame, dets[0], pad=14)
                if crop.size > 0:
                    # draw corner decoration on crop
                    crop_draw = crop.copy()
                    cv2.rectangle(crop_draw, (0, 0),
                                  (crop_draw.shape[1]-1, crop_draw.shape[0]-1),
                                  (0, 230, 100), 2)
                    focus_w = self._focus_canvas.winfo_width()  or FOCUS_W
                    focus_h = self._focus_canvas.winfo_height() or FOCUS_H
                    self._tk_focus = cv2_to_tk(crop_draw, focus_w, focus_h)
                    self._focus_canvas.create_image(
                        focus_w//2, focus_h//2,
                        image=self._tk_focus, anchor="center")
                    # Overlay: "FOCUS" badge
                    self._focus_canvas.create_text(
                        6, 6, text="◈ FOCUS", fill=PAL["accent"],
                        font=("Courier New", 8, "bold"), anchor="nw")
                else:
                    self._focus_canvas.create_text(
                        FOCUS_W//2, FOCUS_H//2, text="Crop error",
                        fill=PAL["red"], font=FONT_MONO)
            else:
                self._focus_canvas.create_text(
                    FOCUS_W//2, FOCUS_H//2,
                    text="No monitor detected",
                    fill=PAL["dim"], font=FONT_MONO)

            # ── Stats panel ──────────────────────────────────────────────────
            fps = float(np.mean(self._fps_buf)) if self._fps_buf else 0
            self._sv["fps"].set(f"{fps:.1f}")
            self._sv["focal"].set(f"{self.detector.focal_px:.0f}")
            self._sv["count"].set(str(len(dets)))
            self._lbl_fps.config(text=f"FPS: {fps:.1f}")

            if dets:
                d = dets[0]
                self._sv["bbox"].set(
                    f"x={d['x']} y={d['y']}  {d['w']}×{d['h']}")
                self._sv["center"].set(f"({d['cx']}, {d['cy']}) px")
                self._sv["pixel"].set(f"{d['w']} × {d['h']}")
                self._sv["width"].set(f"{d['w_cm']:.1f} cm")
                self._sv["height"].set(f"{d['h_cm']:.1f} cm")
                self._sv["dist"].set(f"{d['dist_m']:.2f} m")
                # distance bar (0–5 m → 0–500)
                self._dist_bar["value"] = min(d['dist_m'] * 100, 500)
            else:
                for k in ("bbox","center","pixel","width","height","dist"):
                    self._sv[k].set("—")
                self._dist_bar["value"] = 0

        # Clock
        self._lbl_time.config(
            text=datetime.now().strftime("%Y-%m-%d  %H:%M:%S"))

        self.after(33, self._tick)   # ~30 Hz

    # ── Button callbacks ──────────────────────────────────────────────────────
    def _start_stream(self):
        if self._running:
            return
        self._running = True
        self._btn_start.config(state="disabled")
        self._btn_stop.config(state="normal")
        self._thread = threading.Thread(
            target=self._stream_worker, daemon=True)
        self._thread.start()

    def _stop_stream(self):
        self._running = False
        self._btn_start.config(state="normal")
        self._btn_stop.config(state="disabled")
        with self._lock:
            self._frame_raw = None
            self._detections = []
        self._focus_canvas.delete("all")
        self._focus_canvas.create_text(
            FOCUS_W//2, FOCUS_H//2, text="Stream stopped",
            fill=PAL["dim"], font=FONT_MONO)
        self._main_canvas.delete("all")
        self._main_canvas.create_text(
            MAIN_W//2, MAIN_H//2, text="No signal",
            fill=PAL["dim"], font=FONT_MONO)

    def _screenshot(self):
        with self._lock:
            frame = self._frame_raw
            dets  = list(self._detections)
        if frame is None:
            messagebox.showinfo("Screenshot", "No frame available.")
            return
        overlay = frame.copy()
        draw_overlay(overlay, dets)
        fname = f"vitasign_shot_{int(time.time())}.png"
        cv2.imwrite(fname, overlay)
        self._screenshot_count += 1
        messagebox.showinfo("Screenshot", f"Saved: {fname}")

    def _calibrate(self):
        with self._lock:
            dets = list(self._detections)
        if not dets:
            messagebox.showwarning("Calibrate",
                "ไม่พบ monitor ในเฟรมปัจจุบัน\nกรุณา start stream ก่อน")
            return
        dist_str = simpledialog.askstring(
            "Calibrate Focal Length",
            f"Pixel width ของ monitor = {dets[0]['w']} px\n"
            f"กรอกระยะห่างจริง (เมตร):")
        if dist_str is None:
            return
        try:
            real_m = float(dist_str)
            new_f  = self.detector.calibrate(dets[0]['w'], real_m)
            messagebox.showinfo("Calibrated",
                f"Focal length ใหม่: {new_f:.1f} px\n"
                f"(ระยะ {real_m} m  pixel {dets[0]['w']} px)")
        except ValueError:
            messagebox.showerror("Error", "กรุณากรอกตัวเลข")

    def _open_file(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="เลือกไฟล์รูปหรือวิดีโอ",
            filetypes=[("Image/Video", "*.png *.jpg *.jpeg *.mp4 *.avi *.mkv"),
                       ("All", "*.*")])
        if not path:
            return
        # Run detection on static image / video in background
        threading.Thread(target=self._process_file,
                         args=(path,), daemon=True).start()

    def _process_file(self, path):
        ext = path.lower().rsplit(".", 1)[-1]
        if ext in ("png", "jpg", "jpeg", "bmp"):
            frame = cv2.imread(path)
            if frame is None:
                self.after(0, lambda: messagebox.showerror(
                    "Error", "ไม่สามารถอ่านไฟล์ได้"))
                return
            dets = self.detector.detect(frame)
            with self._lock:
                self._frame_raw  = frame
                self._detections = dets
        else:
            # Video file – stream frame by frame
            cap = cv2.VideoCapture(path)
            self._running = True
            self.after(0, lambda: self._btn_stop.config(state="normal"))
            self.after(0, lambda: self._btn_start.config(state="disabled"))
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                dets = self.detector.detect(frame)
                with self._lock:
                    self._frame_raw  = frame
                    self._detections = dets
                time.sleep(0.033)
            cap.release()

    def _on_close(self):
        self._running = False
        self.destroy()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    try:
        from PIL import Image, ImageTk
    except ImportError:
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip",
                               "install", "Pillow", "-q"])
        from PIL import Image, ImageTk

    app = VitalMonitorApp()
    app.mainloop()
