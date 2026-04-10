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
        self.root.title("🏥 Vital Sign Monitor Detector (Pro Version)")
        self.root.configure(bg="#0a0e1a")
        self.root.geometry("1400x820")
        
        # RTSP Config (เปลี่ยน IP และรหัสผ่านตามกล้องของคุณ)
        self.camera_ip = "192.168.42.1"
        self.rtsp_url = f"rtsp://admin:123456@{self.camera_ip}:554/live"

        # State & Threading
        self.cap = None
        self.running = False
        self.frame = None
        self.lock = threading.Lock()
        
        # Data & Buffers
        self.monitor_info = {
            "width_px": 0, "height_px": 0, "width_cm": 0, 
            "height_cm": 0, "distance_cm": 0, "bbox": None, "corners": None
        }
        self.current_crop = None # ตัวแปรสำหรับเก็บภาพที่ดัดแล้วเพื่อรอ Save
        self.dist_history = []   # Buffer สำหรับกันตัวเลขแกว่ง

        # Calibration Constants
        self.KNOWN_MONITOR_WIDTH_CM = 35.0
        self.FOCAL_LENGTH_PX = 1000  # ปรับค่านี้ตามระยะเลนส์กล้องของคุณ (เช่น 800-1200)

        self._build_ui()
        self._start_stream()

    # ──────────────────────────────────────────
    #  UI BUILD
    # ──────────────────────────────────────────
    def _build_ui(self):
        style = ttk.Style()
        style.configure("Toggle.TCheckbutton", foreground="#00e5ff", background="#0a0e1a")

        # Top bar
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

        # Main area
        main = tk.Frame(self.root, bg="#0a0e1a")
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        # Left panel
        left = tk.Frame(main, bg="#0a0e1a", width=380)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        left.pack_propagate(False)

        zoom_header = tk.Label(left, text="[ MONITOR ZOOM ]", bg="#0a0e1a", fg="#00e5ff", font=("Courier New", 10, "bold"))
        zoom_header.pack(pady=(4, 2))

        self.zoom_canvas = tk.Canvas(left, width=360, height=270, bg="#060a14", highlightthickness=2, highlightbackground="#00e5ff")
        self.zoom_canvas.pack(pady=(0, 10))

        # Measurements Panel
        info_frame = tk.Frame(left, bg="#0d1220")
        info_frame.pack(fill=tk.X, padx=4)
        tk.Label(info_frame, text="[ MEASUREMENTS ]", bg="#0d1220", fg="#00e5ff", font=("Courier New", 10, "bold")).pack(pady=(8, 4))

        self.info_vars = {}
        metrics = [
            ("width_px",    "Width (px)",       "#39ff14"),
            ("height_px",   "Height (px)",      "#39ff14"),
            ("width_cm",    "Width (cm)",        "#ffd700"),
            ("height_cm",   "Height (cm)",       "#ffd700"),
            ("distance_cm", "Distance (cm)",     "#ff6b35"),
            ("aspect",      "Aspect Ratio",      "#c0c0c0"),
        ]
        for key, label, color in metrics:
            row = tk.Frame(info_frame, bg="#0d1220")
            row.pack(fill=tk.X, padx=12, pady=2)
            tk.Label(row, text=f"{label}:", bg="#0d1220", fg="#888", font=("Courier New", 9), width=16, anchor="w").pack(side=tk.LEFT)
            var = tk.StringVar(value="—")
            self.info_vars[key] = var
            tk.Label(row, textvariable=var, bg="#0d1220", fg=color, font=("Courier New", 11, "bold"), anchor="e").pack(side=tk.RIGHT)

        # Controls
        ctrl = tk.Frame(left, bg="#0a0e1a")
        ctrl.pack(fill=tk.X, padx=4, pady=10)

        self.detect_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Auto Detect Monitor", variable=self.detect_var, style="Toggle.TCheckbutton").pack(side=tk.LEFT, padx=6)

        # ปุ่ม CAPTURE
        tk.Button(ctrl, text="📸 CAPTURE", bg="#1a2540", fg="#39ff14", font=("Courier New", 9, "bold"), relief=tk.FLAT, command=self._save_snapshot).pack(side=tk.RIGHT, padx=6)
        
        # ปุ่ม RECONNECT
        tk.Button(ctrl, text="⟳ RECONNECT", bg="#1a2540", fg="#00e5ff", font=("Courier New", 9, "bold"), relief=tk.FLAT, command=self._reconnect).pack(side=tk.RIGHT, padx=6)

        # Calibration
        cal_frame = tk.Frame(left, bg="#0d1220")
        cal_frame.pack(fill=tk.X, padx=4, pady=(0, 8))
        tk.Label(cal_frame, text="Known Width (cm):", bg="#0d1220", fg="#888", font=("Courier New", 9)).pack(side=tk.LEFT, padx=8)
        self.known_width_var = tk.StringVar(value="35")
        tk.Entry(cal_frame, textvariable=self.known_width_var, width=6, bg="#060a14", fg="#ffd700", font=("Courier New", 10)).pack(side=tk.LEFT)

        # Right panel: main stream
        right = tk.Frame(main, bg="#0a0e1a")
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tk.Label(right, text="[ LIVE RTSP STREAM ]", bg="#0a0e1a", fg="#00e5ff", font=("Courier New", 10, "bold")).pack(pady=(4, 2))
        self.stream_canvas = tk.Canvas(right, bg="#060a14", highlightthickness=2, highlightbackground="#1a2540")
        self.stream_canvas.pack(fill=tk.BOTH, expand=True)
        self.fps_var = tk.StringVar(value="FPS: —")
        tk.Label(right, textvariable=self.fps_var, bg="#0a0e1a", fg="#555", font=("Courier New", 9)).pack(anchor="e", padx=8)

    # ──────────────────────────────────────────
    #  CORE LOGIC & STREAM
    # ──────────────────────────────────────────
    def _start_stream(self):
        self.running = True
        self.stream_thread = threading.Thread(target=self._read_stream, daemon=True)
        self.stream_thread.start()
        self._update_ui()

    def _read_stream(self):
        self.cap = cv2.VideoCapture(self.rtsp_url)
        fps_counter, fps_start = 0, time.time()
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.status_var.set("● RECONNECTING…")
                time.sleep(2)
                self.cap.release()
                self.cap = cv2.VideoCapture(self.rtsp_url)
                continue

            # แจ้งเตือนสถานะ LIVE ยกเว้นตอนกำลังขึ้นโชว์ข้อความแจ้งเตือนการ Save รูป
            if "SAVED" not in self.status_var.get() and "NO MONITOR" not in self.status_var.get():
                self.status_var.set("● LIVE")
                self.status_lbl.config(fg="#39ff14")

            if self.detect_var.get():
                frame, info = self._detect_monitor(frame)
                with self.lock: self.monitor_info = info
            else:
                with self.lock: self.monitor_info = {"bbox": None, "corners": None}

            with self.lock: self.frame = frame.copy()

            fps_counter += 1
            if time.time() - fps_start >= 1.0:
                self.fps_var.set(f"FPS: {fps_counter:.1f}")
                fps_counter, fps_start = 0, time.time()

    def _detect_monitors(self, frame):
        info = {"width_px": 0, "height_px": 0, "width_cm": 0, "height_cm": 0, "distance_cm": 0, "bbox": None, "corners": None}
        h, w = frame.shape[:2]
        
        # 1. Preprocessing: เน้นขอบให้ชัดขึ้น และลด Noise
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 9, 75, 75) 
        
        # 2. Edge Detection: ปรับ Threshold ให้ไวขึ้นเพื่อจับจอมอนิเตอร์ไกลๆ
        # Edge Detection: ลดความมั่นใจลง (Lower Thresholds) เพื่อจับเส้นขอบที่จางมากๆ
        # ลองปรับเป็น 20, 60 (หรือถ้ายังไม่เจอให้ลอง 15, 50)
        edges = cv2.Canny(blur, 1,5) 
        
        # 3. Morphological: เชื่อมต่อเส้นขอบ
        kernel = np.ones((3,3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_bbox, best_area, best_corners = None, 0, None

        for cnt in contours:
            area = cv2.contourArea(cnt)
            # ยอมรับ Area ที่เล็กลงมาก (0.5% ของภาพ) เพื่อจับจอไกลๆ
            if area < (w * h * 0.005) or area > (w * h * 0.8): 
                continue
            
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            
            # ตรวจสอบหาโครงสร้างที่มี 4 มุม (เพื่อใช้ดัด Perspective)
            if len(approx) == 4:
                x, y, bw, bh = cv2.boundingRect(approx)
                aspect = bw / bh if bh > 0 else 0
                
                # ช่วง Aspect Ratio กว้างขึ้นเล็กน้อยเพื่อรองรับมุมเอียง
                if 1.0 < aspect < 2.2 and area > best_area:
                    best_area = area
                    best_bbox = (x, y, bw, bh)
                    best_corners = approx # บันทึกจุด 4 มุมเอาไว้

        if best_bbox and best_corners is not None:
            x, y, bw, bh = best_bbox
            # วาดกรอบสีเขียวสะท้อนแสง (Neon Green) ในจอหลัก
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (57, 255, 20), 2)
            
            try: 
                known_w = float(self.known_width_var.get())
            except ValueError: 
                known_w = self.KNOWN_MONITOR_WIDTH_CM
            
            # คำนวณระยะทาง
            dist = (known_w * self.FOCAL_LENGTH_PX) / bw
            
            # Smoothing (เกลี่ยค่าระยะทางให้ตัวเลขไม่กระโดดไปมา)
            self.dist_history.append(dist)
            if len(self.dist_history) > 10: 
                self.dist_history.pop(0)
            avg_dist = sum(self.dist_history) / len(self.dist_history)

            info.update({
                "width_px": bw, 
                "height_px": bh,
                "width_cm": round(known_w, 1),
                "height_cm": round(bh * (known_w/bw), 1),
                "distance_cm": round(avg_dist, 1),
                "bbox": best_bbox,
                "corners": best_corners # ส่งพิกัด 4 มุมไปให้หน้าจอ UI ดัดภาพ
            })
            
        return frame, info
    
    def _detect_monitor(self, frame):
        info = {"width_px": 0, "height_px": 0, "width_cm": 0, "height_cm": 0, "distance_cm": 0, "bbox": None, "corners": None}
        h, w = frame.shape[:2]
        
        # 1. Preprocessing: ลดการเบลอลงเล็กน้อย เพื่อไม่ให้ขอบจอเล็กๆ กลืนไปกับพื้นหลัง
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 5, 50, 50) 
        
        # 2. Edge Detection: ใช้ Threshold ต่ำเพื่อให้ไวต่อเส้นขอบ
        edges = cv2.Canny(blur, 20, 60) 
        
        # 3. Morphological: ใช้ MORPH_CLOSE แทนการ DILATE ธรรมดา เพื่อปิดรอยรั่วของเส้นขอบให้เป็นกล่องที่สมบูรณ์ขึ้น
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_bbox, best_area, best_corners = None, 0, None

        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            # --- จุดแก้ที่ 1: ลดขนาด Area ขั้นต่ำลงจาก 0.005 เป็น 0.001 (0.1% ของภาพ) ---
            # เพื่อให้จับจอที่มีขนาดเล็กมากๆ ในภาพกว้างได้
            if area < (w * h * 0.001) or area > (w * h * 0.8): 
                continue
            
            peri = cv2.arcLength(cnt, True)
            
            # --- จุดแก้ที่ 2: เพิ่มค่า Epsilon (จาก 0.02 เป็น 0.04) ---
            # บังคับให้เส้นขอบที่หยักๆ ยึกยือ ถูกรวบให้เป็นเส้นตรง (ดัดให้เป็น 4 มุมได้ง่ายขึ้น)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            
            if len(approx) == 4:
                x, y, bw, bh = cv2.boundingRect(approx)
                aspect = bw / bh if bh > 0 else 0
                
                # --- จุดแก้ที่ 3: ขยายช่วง Aspect Ratio เผื่อมุมกล้องเอียง ---
                if 0.8 < aspect < 2.8 and area > best_area:
                    best_area = area
                    best_bbox = (x, y, bw, bh)
                    best_corners = approx

        if best_bbox and best_corners is not None:
            x, y, bw, bh = best_bbox
            # วาดกรอบสีเขียวสะท้อนแสง
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (57, 255, 20), 2)
            
            try: 
                known_w = float(self.known_width_var.get())
            except ValueError: 
                known_w = self.KNOWN_MONITOR_WIDTH_CM
            
            # คำนวณระยะทาง
            dist = (known_w * self.FOCAL_LENGTH_PX) / bw
            
            self.dist_history.append(dist)
            if len(self.dist_history) > 10: 
                self.dist_history.pop(0)
            avg_dist = sum(self.dist_history) / len(self.dist_history)

            info.update({
                "width_px": bw, 
                "height_px": bh,
                "width_cm": round(known_w, 1),
                "height_cm": round(bh * (known_w/bw), 1),
                "distance_cm": round(avg_dist, 1),
                "bbox": best_bbox,
                "corners": best_corners
            })
            
        return frame, info
    
    def _update_ui(self):
        if not self.running: return

        with self.lock:
            frame = self.frame.copy() if self.frame is not None else None
            info = dict(self.monitor_info)

        if frame is not None:
            # --- Main Stream Update ---
            cw, ch = self.stream_canvas.winfo_width(), self.stream_canvas.winfo_height()
            if cw > 10:
                img = self._cv2_to_tk(frame, cw, ch)
                self.stream_canvas.create_image(cw//2, ch//2, image=img)
                self.stream_canvas._img = img

            # --- Perspective Warp & Zoom Panel Update ---
            if info.get("corners") is not None:
                # 1. จัดเรียงจุด 4 มุม: บนซ้าย, บนขวา, ล่างขวา, ล่างซ้าย
                pts = info["corners"].reshape(4, 2)
                rect = np.zeros((4, 2), dtype="float32")
                
                s = pts.sum(axis=1)
                rect[0] = pts[np.argmin(s)]
                rect[2] = pts[np.argmax(s)]
                
                diff = np.diff(pts, axis=1)
                rect[1] = pts[np.argmin(diff)]
                rect[3] = pts[np.argmax(diff)]
                
                (tl, tr, br, bl) = rect
                
                # 2. คำนวณความกว้าง-สูงที่แท้จริงเพื่อสร้างภาพใหม่
                widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
                widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
                maxWidth = max(int(widthA), int(widthB))
                
                heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
                heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
                maxHeight = max(int(heightA), int(heightB))
                
                # 3. กำหนดพิกัดปลายทางเป็นสี่เหลี่ยมผืนผ้าแบบแบนราบ
                dst = np.array([
                    [0, 0],
                    [maxWidth - 1, 0],
                    [maxWidth - 1, maxHeight - 1],
                    [0, maxHeight - 1]
                ], dtype="float32")
                
                # 4. ทำ Perspective Transformation 
                M = cv2.getPerspectiveTransform(rect, dst)
                warped = cv2.warpPerspective(frame, M, (maxWidth, maxHeight))
                
                self.current_crop = warped # เก็บภาพที่ดัดแล้วสำหรับการกดปุ่ม Save
                
                if warped.size > 0:
                    z_img = self._cv2_to_tk(warped, 360, 270)
                    self.zoom_canvas.create_image(180, 135, image=z_img)
                    self.zoom_canvas._img = z_img
                
                # Update Labels
                self.info_vars["width_px"].set(f"{info['width_px']} px")
                self.info_vars["height_px"].set(f"{info['height_px']} px")
                self.info_vars["width_cm"].set(f"{info['width_cm']} cm")
                self.info_vars["height_cm"].set(f"{info['height_cm']} cm")
                self.info_vars["distance_cm"].set(f"{info['distance_cm']} cm")
                self.info_vars["aspect"].set(f"{info['width_px']/info['height_px']:.2f}:1")
            else:
                # เคลียร์หน้าจอซูมและตัวเลขเมื่อไม่พบหน้าจอ
                self.current_crop = None 
                self.zoom_canvas.delete("all")
                for v in self.info_vars.values(): v.set("—")

        self.root.after(30, self._update_ui)

    def _cv2_to_tk(self, frame, w, h):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img.thumbnail((w, h), Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(img)

    # ──────────────────────────────────────────
    #  CAPTURE & UTILS
    # ──────────────────────────────────────────
    def _save_snapshot(self):
        """บันทึกภาพหน้าจอที่ซูม/ดัดแล้ว เป็นไฟล์ .jpg"""
        if self.current_crop is not None and self.current_crop.size > 0:
            filename = f"monitor_snap_{int(time.time())}.jpg"
            cv2.imwrite(filename, self.current_crop)
            
            self.status_var.set(f"● SAVED: {filename}")
            self.status_lbl.config(fg="#ffd700") # เปลี่ยนเป็นสีทองเพื่อแจ้งเตือน
        else:
            self.status_var.set("● NO MONITOR DETECTED TO SAVE")
            self.status_lbl.config(fg="#ff2244")
            
        self.root.after(2000, self._reset_status)

    def _reset_status(self):
        """คืนค่า Status Bar กลับเป็นโหมด LIVE"""
        if self.running and self.cap and self.cap.isOpened():
            self.status_var.set("● LIVE")
            self.status_lbl.config(fg="#39ff14")

    def _reconnect(self):
        if self.cap: self.cap.release()
        self.status_var.set("● RECONNECTING…")

if __name__ == "__main__":
    root = tk.Tk()
    app = VitalSignMonitorApp(root)
    root.mainloop()