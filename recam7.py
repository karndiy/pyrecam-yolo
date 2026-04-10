"""
RTSP OpenCV Auto-Detect Monitor Vital Signs
============================================
Real-time vital sign detection via RTSP camera stream
Features:
  - Face detection (Haar Cascade / DNN)
  - rPPG-based Heart Rate estimation (forehead ROI color signal)
  - Respiratory Rate estimation (chest/shoulder motion)
  - SpO2 estimation (R/G ratio method)
  - Real-time HRV display
  - Auto-reconnect on stream loss
"""

import cv2
import numpy as np
import time
import threading
import collections
from datetime import datetime

# ── scipy is optional; graceful fallback ──────────────────────────────────────
try:
    from scipy.signal import butter, filtfilt, find_peaks
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("[WARN] scipy not found – install it for better signal filtering.")


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
class Config:
    CAMERA_IP   = "192.168.42.1"
    RTSP_URL    = f"rtsp://admin:123456@{CAMERA_IP}:554/live"

    # Signal buffers (seconds × fps ≈ samples)
    BUFFER_SEC  = 10        # seconds of signal kept in memory
    FPS_EST     = 30        # assumed camera FPS (recalculated at runtime)

    # Band-pass for rPPG heart-rate (Hz)
    HR_LOW_HZ   = 0.75      # 45 bpm
    HR_HIGH_HZ  = 3.5       # 210 bpm

    # Band-pass for respiration (Hz)
    RR_LOW_HZ   = 0.1       # 6 breaths/min
    RR_HIGH_HZ  = 0.5       # 30 breaths/min

    # ROI ratios (relative to face bounding box)
    FOREHEAD_TOP    = 0.10
    FOREHEAD_BOTTOM = 0.35
    FOREHEAD_L      = 0.25
    FOREHEAD_R      = 0.75

    # Display
    WIN_TITLE   = "Vital Sign Monitor – RTSP"
    FONT        = cv2.FONT_HERSHEY_SIMPLEX
    RECONNECT_DELAY = 3     # seconds before reconnecting


# ─────────────────────────────────────────────────────────────────────────────
# Signal Processor
# ─────────────────────────────────────────────────────────────────────────────
class SignalProcessor:
    """Bandpass filter + FFT-based frequency estimation."""

    @staticmethod
    def butter_bandpass(data, low, high, fs, order=4):
        if not SCIPY_AVAILABLE or len(data) < order * 3:
            return np.array(data)
        nyq  = fs / 2.0
        b, a = butter(order, [low / nyq, high / nyq], btype='band')
        return filtfilt(b, a, data)

    @staticmethod
    def dominant_freq(signal, fs):
        """Return dominant frequency (Hz) via FFT."""
        if len(signal) < 8:
            return 0.0
        fft_vals = np.abs(np.fft.rfft(signal))
        fft_freq = np.fft.rfftfreq(len(signal), d=1.0 / fs)
        idx = np.argmax(fft_vals[1:]) + 1   # skip DC
        return float(fft_freq[idx])

    @staticmethod
    def peak_count_freq(signal, fs, distance_sec=0.4):
        """Alternative: count peaks to estimate frequency."""
        if not SCIPY_AVAILABLE or len(signal) < 8:
            return 0.0
        dist = max(1, int(distance_sec * fs))
        peaks, _ = find_peaks(signal, distance=dist)
        if len(peaks) < 2:
            return 0.0
        duration = len(signal) / fs
        return len(peaks) / duration


# ─────────────────────────────────────────────────────────────────────────────
# Face & ROI Detector
# ─────────────────────────────────────────────────────────────────────────────
class FaceDetector:
    def __init__(self):
        # Try DNN face detector first, fallback to Haar
        self._dnn = self._load_dnn()
        if self._dnn is None:
            print("[INFO] Using Haar Cascade face detector.")
            self._haar = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        else:
            print("[INFO] Using DNN face detector.")
            self._haar = None

    def _load_dnn(self):
        try:
            net = cv2.dnn.readNetFromCaffe(
                "deploy.prototxt",
                "res10_300x300_ssd_iter_140000.caffemodel")
            return net
        except Exception:
            return None

    def detect(self, frame):
        """Returns list of (x, y, w, h) for detected faces."""
        if self._dnn:
            return self._detect_dnn(frame)
        return self._detect_haar(frame)

    def _detect_haar(self, frame):
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        return [tuple(f) for f in faces] if len(faces) else []

    def _detect_dnn(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0,
            (300, 300), (104, 177, 123))
        self._dnn.setInput(blob)
        detections = self._dnn.forward()
        faces = []
        for i in range(detections.shape[2]):
            conf = detections[0, 0, i, 2]
            if conf > 0.5:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                faces.append((x1, y1, x2 - x1, y2 - y1))
        return faces

    @staticmethod
    def forehead_roi(frame, face):
        """Extract forehead ROI for rPPG."""
        x, y, w, h = face
        fy1 = int(y + h * Config.FOREHEAD_TOP)
        fy2 = int(y + h * Config.FOREHEAD_BOTTOM)
        fx1 = int(x + w * Config.FOREHEAD_L)
        fx2 = int(x + w * Config.FOREHEAD_R)
        roi  = frame[fy1:fy2, fx1:fx2]
        rect = (fx1, fy1, fx2 - fx1, fy2 - fy1)
        return roi, rect


# ─────────────────────────────────────────────────────────────────────────────
# Vital Sign Estimators
# ─────────────────────────────────────────────────────────────────────────────
class rPPGEstimator:
    """
    Green-channel rPPG for heart rate (Wang et al., CHROM method simplified).
    """
    def __init__(self, buf_sec=Config.BUFFER_SEC):
        self.buf_sec = buf_sec
        self._r = collections.deque()
        self._g = collections.deque()
        self._b = collections.deque()
        self._ts= collections.deque()
        self.heart_rate = 0
        self.hrv_sdnn   = 0
        self._sp = SignalProcessor()

    def update(self, roi, timestamp):
        if roi is None or roi.size == 0:
            return
        b, g, r = cv2.split(roi)
        self._r.append(float(np.mean(r)))
        self._g.append(float(np.mean(g)))
        self._b.append(float(np.mean(b)))
        self._ts.append(timestamp)

    def _trim(self, fs):
        max_samples = int(self.buf_sec * fs)
        while len(self._r) > max_samples:
            self._r.popleft(); self._g.popleft()
            self._b.popleft(); self._ts.popleft()

    def compute(self, fs):
        self._trim(fs)
        if len(self._g) < int(fs * 4):   # need ≥4 s of data
            return

        # CHROM: XS = 3R − 2G, YS = 1.5R + G − 1.5B
        r = np.array(self._r); g = np.array(self._g); b = np.array(self._b)
        # Normalise channels
        r_n = (r - np.mean(r)) / (np.std(r) + 1e-9)
        g_n = (g - np.mean(g)) / (np.std(g) + 1e-9)
        b_n = (b - np.mean(b)) / (np.std(b) + 1e-9)
        xs  = 3*r_n - 2*g_n
        ys  = 1.5*r_n + g_n - 1.5*b_n
        alpha = np.std(xs) / (np.std(ys) + 1e-9)
        pulse = xs - alpha * ys

        filtered = self._sp.butter_bandpass(
            pulse, Config.HR_LOW_HZ, Config.HR_HIGH_HZ, fs)
        freq = self._sp.dominant_freq(filtered, fs)
        self.heart_rate = int(round(freq * 60))

        # HRV (SDNN) – std of inter-beat intervals estimated from peaks
        if SCIPY_AVAILABLE and len(filtered) > 8:
            dist = max(1, int(0.4 * fs))
            peaks, _ = find_peaks(filtered, distance=dist)
            if len(peaks) > 2:
                ibi = np.diff(peaks) / fs * 1000   # ms
                self.hrv_sdnn = int(np.std(ibi))


class RespirationEstimator:
    """Estimate RR from vertical face-box centroid motion (Balakrishnan 2013)."""
    def __init__(self, buf_sec=Config.BUFFER_SEC):
        self.buf_sec = buf_sec
        self._y  = collections.deque()
        self._ts = collections.deque()
        self.resp_rate = 0
        self._sp = SignalProcessor()

    def update(self, face, timestamp):
        if face is None:
            return
        _, y, _, h = face
        self._y.append(float(y + h / 2.0))
        self._ts.append(timestamp)

    def _trim(self, fs):
        max_s = int(self.buf_sec * fs)
        while len(self._y) > max_s:
            self._y.popleft(); self._ts.popleft()

    def compute(self, fs):
        self._trim(fs)
        if len(self._y) < int(fs * 6):
            return
        signal   = np.array(self._y)
        filtered = self._sp.butter_bandpass(
            signal, Config.RR_LOW_HZ, Config.RR_HIGH_HZ, fs)
        freq = self._sp.dominant_freq(filtered, fs)
        self.resp_rate = int(round(freq * 60))


class SpO2Estimator:
    """Rough SpO2 via R/G ratio from forehead ROI."""
    def __init__(self, buf_sec=5):
        self.buf_sec = buf_sec
        self._r = collections.deque()
        self._g = collections.deque()
        self.spo2 = 98     # default

    def update(self, roi):
        if roi is None or roi.size == 0:
            return
        b, g, r = cv2.split(roi)
        self._r.append(float(np.mean(r)))
        self._g.append(float(np.mean(g)))

    def compute(self, fs):
        max_s = int(self.buf_sec * fs)
        while len(self._r) > max_s:
            self._r.popleft(); self._g.popleft()
        if len(self._r) < 10:
            return
        r_arr = np.array(self._r); g_arr = np.array(self._g)
        ac_r  = np.std(r_arr);   dc_r = np.mean(r_arr) + 1e-9
        ac_g  = np.std(g_arr);   dc_g = np.mean(g_arr) + 1e-9
        ratio = (ac_r / dc_r) / (ac_g / dc_g)
        # Empirical calibration (approximate – not medical-grade)
        spo2  = np.clip(115 - 25 * ratio, 80, 100)
        self.spo2 = int(round(spo2))


# ─────────────────────────────────────────────────────────────────────────────
# HUD Drawing
# ─────────────────────────────────────────────────────────────────────────────
class HUD:
    COLORS = {
        "bg":      (10,  10,  30),
        "green":   (0,   220, 120),
        "red":     (0,   80,  230),
        "yellow":  (0,   220, 220),
        "cyan":    (220, 220, 0),
        "white":   (240, 240, 240),
        "dim":     (120, 120, 140),
        "alert":   (0,   60,  255),
    }
    F = cv2.FONT_HERSHEY_SIMPLEX

    @staticmethod
    def _color_for_hr(hr):
        if hr == 0:           return HUD.COLORS["dim"]
        if hr < 50 or hr > 120: return HUD.COLORS["alert"]
        return HUD.COLORS["green"]

    @staticmethod
    def _color_for_spo2(spo2):
        if spo2 >= 95: return HUD.COLORS["green"]
        if spo2 >= 90: return HUD.COLORS["yellow"]
        return HUD.COLORS["alert"]

    @staticmethod
    def draw_face_box(frame, face, forehead_rect):
        x, y, w, h = face
        cv2.rectangle(frame, (x, y), (x+w, y+h), HUD.COLORS["cyan"], 2)
        fx, fy, fw, fh = forehead_rect
        cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh),
                      HUD.COLORS["green"], 1)
        cv2.putText(frame, "Forehead ROI",
                    (fx, fy - 4), HUD.F, 0.4, HUD.COLORS["green"], 1)

    @staticmethod
    def draw_panel(frame, hr, hrv, rr, spo2, fps, status):
        h, w = frame.shape[:2]
        # Semi-transparent sidebar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (260, h), (10, 10, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        def put(txt, y, color, scale=0.55, thick=1):
            cv2.putText(frame, txt, (10, y), HUD.F, scale, color, thick,
                        cv2.LINE_AA)

        put("── VITAL SIGNS ──", 30, HUD.COLORS["cyan"], 0.5)

        # Heart Rate
        hr_color = HUD._color_for_hr(hr)
        put(f"HR   : {hr:3d} bpm" if hr else "HR   : ---", 70,
            hr_color, 0.65, 2)

        # HRV
        put(f"HRV  : {hrv:3d} ms"  if hrv else "HRV  : ---", 105,
            HUD.COLORS["yellow"], 0.55)

        # Respiration
        rr_color = HUD.COLORS["green"] if 10 <= rr <= 25 else HUD.COLORS["alert"]
        put(f"RR   : {rr:2d} /min"  if rr else "RR   : ---", 140,
            rr_color, 0.65, 2)

        # SpO2
        s_color = HUD._color_for_spo2(spo2)
        put(f"SpO2 : {spo2:2d} %"   if spo2 else "SpO2 : ---", 175,
            s_color, 0.65, 2)

        # Divider
        cv2.line(frame, (10, 192), (250, 192), HUD.COLORS["dim"], 1)

        # Meta
        put(f"FPS  : {fps:.1f}", 215, HUD.COLORS["dim"])
        put(datetime.now().strftime("%H:%M:%S"), 240,
            HUD.COLORS["dim"], 0.45)
        put(status, 270, HUD.COLORS["green"] if "OK" in status
            else HUD.COLORS["alert"], 0.4)

        # Border line
        cv2.line(frame, (260, 0), (260, h), HUD.COLORS["dim"], 1)

    @staticmethod
    def draw_waveform(frame, signal_buf, color, label, y_offset=0):
        """Draw mini waveform at bottom of frame."""
        h, w = frame.shape[:2]
        sig = list(signal_buf)
        if len(sig) < 4:
            return
        plot_w, plot_h = 300, 60
        px = w - plot_w - 10
        py = h - plot_h - 10 - y_offset
        cv2.rectangle(frame, (px, py), (px+plot_w, py+plot_h),
                      (20, 20, 40), -1)
        sig_arr = np.array(sig[-plot_w:], dtype=float)
        mn, mx  = sig_arr.min(), sig_arr.max()
        if mx - mn < 1e-6:
            return
        norm = (sig_arr - mn) / (mx - mn)
        pts  = []
        for i, v in enumerate(norm):
            xi = px + int(i * plot_w / len(norm))
            yi = py + plot_h - int(v * (plot_h - 4)) - 2
            pts.append((xi, yi))
        for i in range(1, len(pts)):
            cv2.line(frame, pts[i-1], pts[i], color, 1, cv2.LINE_AA)
        cv2.putText(frame, label, (px + 4, py + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Main Monitor Application
# ─────────────────────────────────────────────────────────────────────────────
class VitalSignMonitor:
    def __init__(self):
        self.rtsp_url = Config.RTSP_URL
        self.cap      = None
        self.running  = False

        self.face_det = FaceDetector()
        self.rppg     = rPPGEstimator()
        self.resp     = RespirationEstimator()
        self.spo2_est = SpO2Estimator()

        self._fps_deque = collections.deque(maxlen=60)
        self._hr_buf    = collections.deque(maxlen=300)   # for waveform
        self._rr_buf    = collections.deque(maxlen=300)

        self._status    = "Connecting..."
        self._last_face = None

    # ── Stream ────────────────────────────────────────────────────────────────
    def _open_stream(self):
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            return None
        return cap

    def _current_fps(self):
        if len(self._fps_deque) < 2:
            return Config.FPS_EST
        dts = np.diff(list(self._fps_deque))
        return float(1.0 / np.mean(dts)) if np.mean(dts) > 0 else Config.FPS_EST

    # ── Main Loop ─────────────────────────────────────────────────────────────
    def run(self):
        self.running = True
        print(f"[INFO] Connecting to {self.rtsp_url}")

        while self.running:
            self.cap = self._open_stream()
            if self.cap is None:
                self._status = f"Stream ERROR – retry in {Config.RECONNECT_DELAY}s"
                print(f"[WARN] Cannot open stream. Retrying...")
                self._show_offline_frame()
                time.sleep(Config.RECONNECT_DELAY)
                continue

            self._status = "Stream OK"
            print("[INFO] Stream opened.")

            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    self._status = "Frame drop – reconnecting..."
                    break

                now = time.time()
                self._fps_deque.append(now)
                fps = self._current_fps()

                # ── Detection ──────────────────────────────────────────────
                faces = self.face_det.detect(frame)
                face  = faces[0] if faces else None

                if face:
                    self._last_face = face
                    roi, forehead_rect = self.face_det.forehead_roi(frame, face)
                    self.rppg.update(roi, now)
                    self.resp.update(face, now)
                    self.spo2_est.update(roi)
                    HUD.draw_face_box(frame, face, forehead_rect)

                # ── Compute every N frames ─────────────────────────────────
                if len(self._fps_deque) % max(1, int(fps)) == 0:
                    self.rppg.compute(fps)
                    self.resp.compute(fps)
                    self.spo2_est.compute(fps)

                hr   = self.rppg.heart_rate
                hrv  = self.rppg.hrv_sdnn
                rr   = self.resp.resp_rate
                spo2 = self.spo2_est.spo2

                # Waveform buffers (green channel as proxy)
                if self._last_face and faces:
                    roi_buf, _ = self.face_det.forehead_roi(frame, face)
                    if roi_buf.size:
                        g_mean = float(np.mean(roi_buf[:, :, 1]))
                        self._hr_buf.append(g_mean)
                        y_mean = float(face[1] + face[3] / 2)
                        self._rr_buf.append(y_mean)

                # ── HUD ────────────────────────────────────────────────────
                HUD.draw_panel(frame, hr, hrv, rr, spo2, fps, self._status)
                HUD.draw_waveform(frame, self._hr_buf,
                                  HUD.COLORS["green"], "rPPG (HR)", y_offset=80)
                HUD.draw_waveform(frame, self._rr_buf,
                                  HUD.COLORS["yellow"], "Motion (RR)", y_offset=0)

                if not faces:
                    cv2.putText(frame, "No face detected",
                                (270, 50), Config.FONT, 0.6,
                                HUD.COLORS["alert"], 2, cv2.LINE_AA)

                cv2.imshow(Config.WIN_TITLE, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    self.running = False
                    break
                if key == ord('s'):
                    fname = f"vitalsign_{int(time.time())}.png"
                    cv2.imwrite(fname, frame)
                    print(f"[INFO] Screenshot saved: {fname}")

            if self.cap:
                self.cap.release()

        cv2.destroyAllWindows()
        print("[INFO] Monitor stopped.")

    def _show_offline_frame(self):
        """Show a black frame with status while disconnected."""
        blank = np.zeros((480, 720, 3), dtype=np.uint8)
        cv2.putText(blank, self._status, (80, 240),
                    Config.FONT, 0.9, HUD.COLORS["alert"], 2, cv2.LINE_AA)
        cv2.imshow(Config.WIN_TITLE, blank)
        cv2.waitKey(100)


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Vital Sign Monitor – RTSP / OpenCV")
    print(f"  URL : {Config.RTSP_URL}")
    print("  Keys: [Q] / [ESC] = quit   [S] = screenshot")
    print("=" * 60)

    monitor = VitalSignMonitor()
    try:
        monitor.run()
    except KeyboardInterrupt:
        monitor.running = False
        print("\n[INFO] Interrupted by user.")