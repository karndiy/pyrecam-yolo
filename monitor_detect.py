"""
Monitor Vital Sign – Auto Detect + Distance & Size Estimation
=============================================================
จับภาพ monitor vitasign จาก RTSP stream
แล้วคำนวณ:
  - พิกัด (x, y) ของ monitor ในเฟรม
  - ระยะห่าง (เมตร) จากกล้องถึงหน้าจอ
  - ความกว้าง / ความสูง (cm / pixel) ที่ตรวจจับได้

วิธีตรวจจับ:
  1. Convert BGR → HSV  →  เก็บช่วงสีเขียว/เหลือง (waveform บน monitor)
  2. Morphology + contour → หา bounding box ที่ใหญ่สุด = monitor
  3. ประมาณระยะด้วย  distance = (KNOWN_W_CM × FOCAL_LEN) / pixel_width
"""

import cv2
import numpy as np
import time

# ── Camera / stream config ────────────────────────────────────────────────────
CAMERA_IP = "192.168.42.1"
RTSP_URL  = f"rtsp://admin:123456@{CAMERA_IP}:554/live"

# ── Physical calibration ──────────────────────────────────────────────────────
# ขนาดจริงของ monitor vitasign (cm)  ← ปรับตามรุ่นจริง
KNOWN_MONITOR_W_CM = 30.0   # ความกว้างจริงของหน้าจอ monitor (cm)
KNOWN_MONITOR_H_CM = 22.0   # ความสูงจริงของหน้าจอ monitor (cm)

# Focal length (pixel) ← คำนวณจาก:  F = (pixel_w × dist) / known_w
# ถ้ายังไม่ calibrate ให้ใช้ค่าประมาณจากกล้อง 1080p ทั่วไป
FOCAL_LENGTH_PX = 800.0     # pixel  (calibrate ให้ได้ค่าที่แม่นยำขึ้น)

# ── Detection tuning ──────────────────────────────────────────────────────────
# HSV range สำหรับสีเขียว (waveform ECG)
GREEN_LO = np.array([40,  80,  80])
GREEN_HI = np.array([90, 255, 255])

# HSV range สำหรับสีเหลือง (SpO2 / respiration waveform)
YELLOW_LO = np.array([20,  80,  80])
YELLOW_HI = np.array([40, 255, 255])

MIN_CONTOUR_AREA = 5_000    # pixel² — ตัด noise เล็กๆ ทิ้ง
ASPECT_RATIO_MIN = 1.0      # กว้าง > สูง (landscape monitor)
ASPECT_RATIO_MAX = 3.5

# ── Font ──────────────────────────────────────────────────────────────────────
FONT      = cv2.FONT_HERSHEY_SIMPLEX
CLR_GREEN = (0, 230, 100)
CLR_CYAN  = (220, 220, 0)
CLR_RED   = (0, 60, 255)
CLR_WHITE = (240, 240, 240)
CLR_BG    = (10, 10, 30)


# ─────────────────────────────────────────────────────────────────────────────
# Distance & size estimator
# ─────────────────────────────────────────────────────────────────────────────
def estimate_distance(pixel_width: float) -> float:
    """ระยะห่างจากกล้อง (เมตร) โดยใช้ pinhole camera model"""
    if pixel_width <= 0:
        return 0.0
    dist_cm = (KNOWN_MONITOR_W_CM * FOCAL_LENGTH_PX) / pixel_width
    return dist_cm / 100.0   # → เมตร


def pixel_to_cm(pixel_size: float, distance_m: float) -> float:
    """แปลง pixel → cm ที่ระยะ distance_m"""
    if FOCAL_LENGTH_PX <= 0 or distance_m <= 0:
        return 0.0
    dist_cm = distance_m * 100.0
    return (pixel_size * dist_cm) / FOCAL_LENGTH_PX


# ─────────────────────────────────────────────────────────────────────────────
# Monitor detector
# ─────────────────────────────────────────────────────────────────────────────
def detect_monitor(frame: np.ndarray):
    """
    คืน list ของ dict:
      { 'bbox': (x,y,w,h), 'center': (cx,cy),
        'distance_m': float, 'width_cm': float, 'height_cm': float }
    """
    hsv    = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # รวม mask เขียว + เหลือง (สีของ waveform บน monitor)
    mask_g = cv2.inRange(hsv, GREEN_LO, GREEN_HI)
    mask_y = cv2.inRange(hsv, YELLOW_LO, YELLOW_HI)
    mask   = cv2.bitwise_or(mask_g, mask_y)

    # Morphology: ขยาย waveform ให้ครอบคลุมกรอบ monitor
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel2, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    results = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_CONTOUR_AREA:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        ar = w / (h + 1e-6)
        if not (ASPECT_RATIO_MIN <= ar <= ASPECT_RATIO_MAX):
            continue

        cx, cy = x + w // 2, y + h // 2
        dist_m  = estimate_distance(w)
        w_cm    = pixel_to_cm(w, dist_m)
        h_cm    = pixel_to_cm(h, dist_m)

        results.append({
            "bbox":       (x, y, w, h),
            "center":     (cx, cy),
            "pixel_w":    w,
            "pixel_h":    h,
            "distance_m": dist_m,
            "width_cm":   w_cm,
            "height_cm":  h_cm,
            "area":       area,
        })

    # เรียงจากใหญ่ → เล็ก
    results.sort(key=lambda r: r["area"], reverse=True)
    return results, mask


# ─────────────────────────────────────────────────────────────────────────────
# HUD drawing
# ─────────────────────────────────────────────────────────────────────────────
def draw_results(frame: np.ndarray, detections: list, fps: float):
    h_fr, w_fr = frame.shape[:2]

    for i, det in enumerate(detections):
        x, y, w, h = det["bbox"]
        cx, cy     = det["center"]
        dist       = det["distance_m"]
        ww         = det["width_cm"]
        hh         = det["height_cm"]
        pw, ph     = det["pixel_w"], det["pixel_h"]

        color = CLR_GREEN if i == 0 else CLR_CYAN

        # Bounding box
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Corner accents
        L = 18
        for (sx, sy, dx, dy) in [
            (x, y, 1, 1), (x+w, y, -1, 1),
            (x, y+h, 1, -1), (x+w, y+h, -1, -1)]:
            cv2.line(frame, (sx, sy), (sx + dx*L, sy), color, 3)
            cv2.line(frame, (sx, sy), (sx, sy + dy*L), color, 3)

        # Crosshair center
        cv2.drawMarker(frame, (cx, cy), color,
                       cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)

        # Label above box
        label = f"Monitor #{i+1}"
        cv2.putText(frame, label, (x, y - 8),
                    FONT, 0.55, color, 2, cv2.LINE_AA)

        # Info panel next to box
        info_x = x + w + 8 if (x + w + 220) < w_fr else x - 215
        info_y = y + 20
        info_lines = [
            (f"Center : ({cx}, {cy}) px",       CLR_WHITE),
            (f"BBox   : {x},{y}  {w}x{h} px",  CLR_WHITE),
            (f"Pixel W: {pw} px",                CLR_CYAN),
            (f"Pixel H: {ph} px",                CLR_CYAN),
            (f"Width  : {ww:.1f} cm",            CLR_GREEN),
            (f"Height : {hh:.1f} cm",            CLR_GREEN),
            (f"Dist   : {dist:.2f} m",           (0, 200, 255)),
        ]
        # background
        cv2.rectangle(frame,
                      (info_x - 4, info_y - 14),
                      (info_x + 210, info_y + len(info_lines)*18 + 4),
                      CLR_BG, -1)
        for j, (txt, clr) in enumerate(info_lines):
            cv2.putText(frame, txt,
                        (info_x, info_y + j * 18),
                        FONT, 0.42, clr, 1, cv2.LINE_AA)

        # Dimension lines
        # Horizontal arrow (width)
        cv2.arrowedLine(frame, (x, y+h+12), (x+w, y+h+12),
                        color, 1, cv2.LINE_AA, tipLength=0.03)
        cv2.arrowedLine(frame, (x+w, y+h+12), (x, y+h+12),
                        color, 1, cv2.LINE_AA, tipLength=0.03)
        cv2.putText(frame, f"{ww:.1f} cm / {pw}px",
                    (x + w//2 - 40, y + h + 26),
                    FONT, 0.38, color, 1, cv2.LINE_AA)

    # FPS & timestamp
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (w_fr - 110, 24), FONT, 0.5, CLR_CYAN, 1, cv2.LINE_AA)
    cv2.putText(frame,
                f"Monitors detected: {len(detections)}",
                (10, h_fr - 12), FONT, 0.5, CLR_WHITE, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# Calibration helper  (กด  C  เพื่อ calibrate focal length)
# ─────────────────────────────────────────────────────────────────────────────
def calibrate_focal(pixel_w: float, known_dist_m: float) -> float:
    """F = (pixel_w × dist_cm) / known_w_cm"""
    return (pixel_w * known_dist_m * 100) / KNOWN_MONITOR_W_CM


# ─────────────────────────────────────────────────────────────────────────────
# Static image test  (ใช้กับรูป screenshot)
# ─────────────────────────────────────────────────────────────────────────────
def run_on_image(img_path: str):
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"[ERROR] Cannot read image: {img_path}")
        return

    detections, mask = detect_monitor(frame)
    draw_results(frame, detections, fps=0)

    print(f"\n{'='*55}")
    print(f"  ผลการตรวจจับ Monitor Vitasign")
    print(f"{'='*55}")
    if not detections:
        print("  ไม่พบ monitor ในภาพ")
    for i, d in enumerate(detections):
        x, y, w, h = d["bbox"]
        cx, cy     = d["center"]
        print(f"\n  Monitor #{i+1}")
        print(f"    BBox      : x={x}, y={y}, w={w}, h={h} px")
        print(f"    Center    : ({cx}, {cy}) px")
        print(f"    Pixel W×H : {d['pixel_w']} × {d['pixel_h']} px")
        print(f"    Width     : {d['width_cm']:.1f} cm")
        print(f"    Height    : {d['height_cm']:.1f} cm")
        print(f"    Distance  : {d['distance_m']:.2f} m")
    print(f"{'='*55}\n")

    # Show both frames
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    combined = np.hstack([frame, mask_bgr])
    combined = cv2.resize(combined, (min(1400, combined.shape[1]),
                                     min(700, combined.shape[0])))
    cv2.imshow("Monitor Detection  (Q=quit  S=save)", combined)
    while True:
        k = cv2.waitKey(0) & 0xFF
        if k in (ord('q'), 27):
            break
        if k == ord('s'):
            out = f"monitor_detected_{int(time.time())}.png"
            cv2.imwrite(out, frame)
            print(f"[INFO] Saved: {out}")
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────────────────────────────────────
# RTSP live stream
# ─────────────────────────────────────────────────────────────────────────────
def run_rtsp():
    global FOCAL_LENGTH_PX
    print(f"[INFO] Connecting: {RTSP_URL}")
    cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("[ERROR] Cannot open RTSP stream.")
        return

    fps_buf = []
    t_prev  = time.time()
    RECONNECT = 3

    print("[INFO] Stream OK.  Keys: Q=quit  S=screenshot  C=calibrate focal")

    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"[WARN] Frame drop. Reconnecting in {RECONNECT}s...")
            cap.release()
            time.sleep(RECONNECT)
            cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
            continue

        now = time.time()
        fps_buf.append(1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        if len(fps_buf) > 30:
            fps_buf.pop(0)
        fps = float(np.mean(fps_buf))

        detections, _ = detect_monitor(frame)
        draw_results(frame, detections, fps)

        cv2.imshow("Monitor Vitasign Detector  (Q=quit)", frame)
        k = cv2.waitKey(1) & 0xFF

        if k in (ord('q'), 27):
            break
        if k == ord('s'):
            fname = f"monitor_{int(time.time())}.png"
            cv2.imwrite(fname, frame)
            print(f"[INFO] Screenshot: {fname}")
        if k == ord('c') and detections:
            # Calibrate: กรอกระยะจริง (เมตร) แล้วคำนวณ focal length
            known_dist = float(input("กรอกระยะจริง (เมตร): "))
            pw = detections[0]["pixel_w"]
            FOCAL_LENGTH_PX = calibrate_focal(pw, known_dist)
            print(f"[CAL] Focal length updated: {FOCAL_LENGTH_PX:.1f} px")

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, os

    print("=" * 55)
    print("  Monitor Vitasign Detector")
    print(f"  RTSP : {RTSP_URL}")
    print("=" * 55)

    # ถ้ามีอาร์กิวเมนต์ → ใช้เป็น path ของรูป
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        run_on_image(sys.argv[1])
    else:
        choice = input("\n[1] RTSP stream  [2] ทดสอบจากไฟล์รูป : ").strip()
        if choice == "2":
            path = input("path รูปภาพ: ").strip()
            run_on_image(path)
        else:
            run_rtsp()
