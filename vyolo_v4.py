import cv2
import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageTk
import threading
import time
from ultralytics import YOLO

class VitalSignMonitorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🏥 Vital Sign Monitor Detector (Pro & Enhanced Zoom)")
        self.root.configure(bg="#0a0e1a")
        self.root.geometry("1400x820")
        
        # RTSP Config (เปลี่ยน IP และรหัสผ่านตามกล้องของคุณ)
        self.camera_ip = "192.168.42.1"
        self.rtsp_url = f"rtsp://admin:123456@{self.camera_ip}:554/live"

        # State & Threading
        self.cap = None
        self.running = False
        self.current_frame = None 
        self.lock = threading.Lock()
        
        # Data & Buffers
        self.monitor_info = {
            "width_px": 0, "height_px": 0, "width_cm": 0, 
            "height_cm": 0, "distance_cm": 0, "bbox": None, "corners": None, "conf": 0
        }
        self.current_crop = None 
        self.dist_history = []   

        # Calibration
        self.KNOWN_MONITOR_WIDTH_CM = 35.0
        self.FOCAL_LENGTH_PX = 1200  

        # 🧠 โหลดโมเดล YOLOv8n
        self.model = YOLO('yolov8n.pt') 

        self._build_ui()
        self._start_stream()

    # ──────────────────────────────────────────
    #  UI BUILD
    # ──────────────────────────────────────────
    def _build_ui(self):
        style = ttk.Style()
        style.configure("Toggle.TCheckbutton", foreground="#00e5ff", background="#0a0e1a")

        topbar = tk.Frame(self.root, bg="#0d1220", height=48)
        topbar.pack(fill=tk.X, side=tk.TOP)
        topbar.pack_propagate(False)

        tk.Label(topbar, text="⬡  VITAL SIGN MONITOR DETECTOR (FAST YOLO)", bg="#0d1220", fg="#00e5ff", font=("Courier New", 14, "bold")).pack(side=tk.LEFT, padx=20, pady=10)

        self.status_var = tk.StringVar(value="● CONNECTING…")
        self.status_lbl = tk.Label(topbar, textvariable=self.status_var, bg="#0d1220", fg="#ff6b35", font=("Courier New", 11, "bold"))
        self.status_lbl.pack(side=tk.RIGHT, padx=20)

        main = tk.Frame(self.root, bg="#0a0e1a")
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        left = tk.Frame(main, bg="#0a0e1a", width=380)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        left.pack_propagate(False)

        tk.Label(left, text="[ ENHANCED MONITOR ZOOM ]", bg="#0a0e1a", fg="#00e5ff", font=("Courier New", 10, "bold")).pack(pady=(4, 2))
        
        # --- กำหนดขนาด Canvas ให้ใหญ่เต็มพื้นที่ ---
        self.zoom_canvas = tk.Canvas(left, width=360, height=270, bg="#060a14", highlightthickness=2, highlightbackground="#00e5ff")
        self.zoom_canvas.pack(pady=(0, 10))

        info_frame = tk.Frame(left, bg="#0d1220")
        info_frame.pack(fill=tk.X, padx=4)
        tk.Label(info_frame, text="[ MEASUREMENTS ]", bg="#0d1220", fg="#00e5ff", font=("Courier New", 10, "bold")).pack(pady=(8, 4))

        self.info_vars = {}
        metrics = [("width_px", "Width (px)", "#39ff14"), ("height_px", "Height (px)", "#39ff14"), 
                   ("width_cm", "Width (cm)", "#ffd700"), ("height_cm", "Height (cm)", "#ffd700"),
                   ("distance_cm", "Dist. (cm)", "#ff6b35"), ("aspect", "Aspect", "#c0c0c0")]
        
        for key, label, color in metrics:
            row = tk.Frame(info_frame, bg="#0d1220")
            row.pack(fill=tk.X, padx=12, pady=2)
            tk.Label(row, text=f"{label}:", bg="#0d1220", fg="#888", font=("Courier New", 9), width=12, anchor="w").pack(side=tk.LEFT)
            var = tk.StringVar(value="—")
            self.info_vars[key] = var
            tk.Label(row, textvariable=var, bg="#0d1220", fg=color, font=("Courier New", 11, "bold"), anchor="e").pack(side=tk.RIGHT)

        ctrl = tk.Frame(left, bg="#0a0e1a")
        ctrl.pack(fill=tk.X, padx=4, pady=10)

        self.detect_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Auto Detect Monitor", variable=self.detect_var, style="Toggle.TCheckbutton").pack(side=tk.LEFT, padx=6)
        tk.Button(ctrl, text="📸 CAPTURE", bg="#1a2540", fg="#39ff14", font=("Courier New", 9, "bold"), relief=tk.FLAT, command=self._save_snapshot).pack(side=tk.RIGHT, padx=6)
        tk.Button(ctrl, text="⟳ RECONNECT", bg="#1a2540", fg="#00e5ff", font=("Courier New", 9, "bold"), relief=tk.FLAT, command=self._reconnect).pack(side=tk.RIGHT, padx=6)

        cal_frame = tk.Frame(left, bg="#0d1220")
        cal_frame.pack(fill=tk.X, padx=4, pady=(0, 8))
        tk.Label(cal_frame, text="Known Width (cm):", bg="#0d1220", fg="#888", font=("Courier New", 9)).pack(side=tk.LEFT, padx=8)
        self.known_width_var = tk.StringVar(value="35")
        tk.Entry(cal_frame, textvariable=self.known_width_var, width=6, bg="#060a14", fg="#ffd700", font=("Courier New", 10)).pack(side=tk.LEFT)

        right = tk.Frame(main, bg="#0a0e1a")
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tk.Label(right, text="[ LIVE RTSP STREAM ]", bg="#0a0e1a", fg="#00e5ff", font=("Courier New", 10, "bold")).pack(pady=(4, 2))
        self.stream_canvas = tk.Canvas(right, bg="#060a14", highlightthickness=2, highlightbackground="#1a2540")
        self.stream_canvas.pack(fill=tk.BOTH, expand=True)
        self.fps_var = tk.StringVar(value="FPS: —")
        tk.Label(right, textvariable=self.fps_var, bg="#0a0e1a", fg="#555", font=("Courier New", 9)).pack(anchor="e", padx=8)

    # ──────────────────────────────────────────
    #  THREAD MANAGEMENT
    # ──────────────────────────────────────────
    def _start_stream(self):
        self.running = True
        self.stream_thread = threading.Thread(target=self._read_stream, daemon=True)
        self.stream_thread.start()
        
        self.ai_thread = threading.Thread(target=self._ai_detect_loop, daemon=True)
        self.ai_thread.start()
        
        self._update_ui()

    def _read_stream(self):
        self.cap = cv2.VideoCapture(self.rtsp_url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 
        fps_counter, fps_start = 0, time.time()
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.status_var.set("● RECONNECTING…")
                time.sleep(2)
                self.cap.release()
                self.cap = cv2.VideoCapture(self.rtsp_url)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                continue

            if "SAVED" not in self.status_var.get() and "NO MONITOR" not in self.status_var.get():
                self.status_var.set("● LIVE")
                self.status_lbl.config(fg="#39ff14")

            with self.lock: 
                self.current_frame = frame

            fps_counter += 1
            if time.time() - fps_start >= 1.0:
                self.fps_var.set(f"FPS: {fps_counter:.1f}")
                fps_counter, fps_start = 0, time.time()

    def _ai_detect_loop(self):
        while self.running:
            if not self.detect_var.get():
                with self.lock: 
                    self.monitor_info = {"bbox": None, "corners": None, "conf": 0}
                time.sleep(0.1)
                continue

            with self.lock:
                frame_to_detect = self.current_frame.copy() if self.current_frame is not None else None
            
            if frame_to_detect is not None:
                info = {"width_px": 0, "height_px": 0, "width_cm": 0, "height_cm": 0, "distance_cm": 0, "bbox": None, "corners": None, "conf": 0}
                
                results = self.model(frame_to_detect, classes=[62, 63], verbose=False)
                best_bbox = None
                best_conf = 0
                
                for r in results:
                    boxes = r.boxes
                    for box in boxes:
                        conf = float(box.conf[0])
                        if conf > 0.3 and conf > best_conf:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            best_bbox = (x1, y1, x2 - x1, y2 - y1)
                            best_conf = conf

                if best_bbox:
                    x, y, bw, bh = best_bbox
                    best_corners = np.array([[[x, y]], [[x+bw, y]], [[x+bw, y+bh]], [[x, y+bh]]])
                    
                    try: known_w = float(self.known_width_var.get())
                    except: known_w = self.KNOWN_MONITOR_WIDTH_CM
                    
                    dist = (known_w * self.FOCAL_LENGTH_PX) / bw
                    self.dist_history.append(dist)
                    if len(self.dist_history) > 10: self.dist_history.pop(0)
                    avg_dist = sum(self.dist_history) / len(self.dist_history)

                    info.update({
                        "width_px": bw, "height_px": bh,
                        "width_cm": round(known_w, 1), "height_cm": round(bh * (known_w/bw), 1),
                        "distance_cm": round(avg_dist, 1),
                        "bbox": best_bbox, "corners": best_corners, "conf": best_conf
                    })
                
                with self.lock:
                    self.monitor_info = info
            
            time.sleep(0.03) 

    # ──────────────────────────────────────────
    #  IMAGE ENHANCEMENT UTILS
    # ──────────────────────────────────────────
    def _sharpen_image(self, image):
        """เพิ่มความคมชัดของภาพด้วยเทคนิค Unsharp Mask"""
        gaussian = cv2.GaussianBlur(image, (9, 9), 10.0)
        unsharp_image = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)
        return unsharp_image

    def _resize_and_crop_to_fill(self, image, target_w, target_h):
        """ขยายและครอปภาพให้เต็มพื้นที่เป้าหมายโดยไม่ให้เสียสัดส่วน (ไม่มีขอบดำ)"""
        h, w = image.shape[:2]
        img_aspect = w / h
        target_aspect = target_w / target_h

        if img_aspect > target_aspect:
            new_w = int(target_h * img_aspect)
            resized = cv2.resize(image, (new_w, target_h), interpolation=cv2.INTER_CUBIC)
            x_offset = (new_w - target_w) // 2
            return resized[:, x_offset:x_offset + target_w]
        else:
            new_h = int(target_w / img_aspect)
            resized = cv2.resize(image, (target_w, new_h), interpolation=cv2.INTER_CUBIC)
            y_offset = (new_h - target_h) // 2
            return resized[y_offset:y_offset + target_h, :]

    # ──────────────────────────────────────────
    #  UI UPDATE 
    # ──────────────────────────────────────────
    def _update_ui(self):
        if not self.running: return

        with self.lock:
            frame = self.current_frame.copy() if self.current_frame is not None else None
            info = dict(self.monitor_info)

        if frame is not None:
            # วาดกรอบสีเขียวจากข้อมูล AI บนจอกลาง
            if info.get("bbox"):
                x, y, bw, bh = info["bbox"]
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (57, 255, 20), 3)
                cv2.putText(frame, f"Monitor {info['conf']:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (57, 255, 20), 2)

            # อัปเดตจอภาพหลัก
            cw, ch = self.stream_canvas.winfo_width(), self.stream_canvas.winfo_height()
            if cw > 10:
                img = self._cv2_to_tk(frame, cw, ch)
                self.stream_canvas.delete("all") 
                self.stream_canvas.create_image(cw//2, ch//2, image=img)
                self.stream_canvas._img = img

            # อัปเดตจอ ZOOM
            if info.get("corners") is not None:
                pts = info["corners"].reshape(4, 2)
                rect = np.zeros((4, 2), dtype="float32")
                s = pts.sum(axis=1)
                rect[0] = pts[np.argmin(s)]
                rect[2] = pts[np.argmax(s)]
                diff = np.diff(pts, axis=1)
                rect[1] = pts[np.argmin(diff)]
                rect[3] = pts[np.argmax(diff)]
                (tl, tr, br, bl) = rect
                
                widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
                widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
                maxWidth = max(int(widthA), int(widthB))
                
                heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
                heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
                maxHeight = max(int(heightA), int(heightB))
                
                dst = np.array([[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]], dtype="float32")
                M = cv2.getPerspectiveTransform(rect, dst)
                warped = cv2.warpPerspective(frame, M, (maxWidth, maxHeight))
                
                self.current_crop = warped.copy() 
                
                if warped.size > 0:
                    sharpened = self._sharpen_image(warped)
                    filled_image = self._resize_and_crop_to_fill(sharpened, 360, 270)
                    
                    rgb = cv2.cvtColor(filled_image, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb)
                    z_img = ImageTk.PhotoImage(pil_img)
                    
                    self.zoom_canvas.delete("all") 
                    self.zoom_canvas.create_image(180, 135, image=z_img)
                    self.zoom_canvas._img = z_img
                
                self.info_vars["width_px"].set(f"{info['width_px']} px")
                self.info_vars["height_px"].set(f"{info['height_px']} px")
                self.info_vars["width_cm"].set(f"{info['width_cm']} cm")
                self.info_vars["height_cm"].set(f"{info['height_cm']} cm")
                self.info_vars["distance_cm"].set(f"{info['distance_cm']} cm")
                self.info_vars["aspect"].set(f"{info['width_px']/info['height_px']:.2f}:1")
            else:
                self.current_crop = None 
                self.zoom_canvas.delete("all")
                for v in self.info_vars.values(): v.set("—")

        self.root.after(20, self._update_ui)

    def _cv2_to_tk(self, frame, w, h):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img.thumbnail((w, h), Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(img)

    def _save_snapshot(self):
        """บันทึกภาพหน้าจอที่ครอปแล้ว (Crop) และภาพต้นฉบับเต็มเฟรม (Raw)"""
        timestamp = int(time.time())
        saved_files = []

        # 1. บันทึกภาพแบบ Raw (ดึงภาพจากกล้องล่าสุดมาเซฟตรงๆ)
        with self.lock:
            raw_frame = self.current_frame.copy() if self.current_frame is not None else None
        
        if raw_frame is not None:
            raw_filename = f"monitor_raw_{timestamp}.jpg"
            cv2.imwrite(raw_filename, raw_frame)
            saved_files.append("RAW")

        # 2. บันทึกภาพแบบ Crop (จอที่ดัดให้ตรงแล้ว)
        if self.current_crop is not None and self.current_crop.size > 0:
            crop_filename = f"monitor_crop_{timestamp}.jpg"
            cv2.imwrite(crop_filename, self.current_crop)
            saved_files.append("CROP")

        # 3. อัปเดตสถานะบนหน้าจอ
        if saved_files:
            self.status_var.set(f"● SAVED: {' & '.join(saved_files)}")
            self.status_lbl.config(fg="#ffd700") 
        else:
            self.status_var.set("● NO IMAGE TO SAVE")
            self.status_lbl.config(fg="#ff2244")
            
        self.root.after(2000, self._reset_status)

    def _reset_status(self):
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