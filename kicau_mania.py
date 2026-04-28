"""
Kicau Mania v1.1 — Gesture-Triggered Dynamic Overlay
=====================================================
Compatible: MediaPipe 0.10.13+  |  OpenCV 4.x  |  Python 3.10+

Cara pakai:
1. Install dependencies:
      pip install opencv-python mediapipe numpy

2. Letakkan cat.mp4 (atau cat.gif) di folder yang sama dengan script ini.

3. Jalankan:
      python kicau_mania.py

   Saat pertama kali dijalankan, script otomatis mendownload
   model MediaPipe (~15 MB) dan menyimpannya di folder yang sama.

4. Tekan 'Q' untuk keluar.

Semua konfigurasi ada di bagian CONFIG di bawah.
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import sys
import threading
import urllib.request

from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core import base_options as mp_base
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode


# ============================================================
#  CONFIG
# ============================================================
OVERLAY_PATH         = "cat.mp4"    # File overlay (.mp4 / .gif)
MIN_WAVE_SENSITIVITY = 0.015         # Sensitivitas lambaian (kecil = lebih sensitif)
OVERLAY_SIZE         = 220          # Ukuran overlay dalam pixel
CAMERA_INDEX         = 0            # Index kamera (0 = utama)
OVERLAY_SPEED        = 1          # Kecepatan video overlay (1.0 = normal, 0.5 = lambat)

FRAME_WIDTH          = 1280         # Lebar frame kamera (pixel)
FRAME_HEIGHT         = 720          # Tinggi frame kamera (pixel)

# Confidence deteksi - diturunkan agar tangan lebih mudah terdeteksi
HAND_DETECT_CONFIDENCE  = 0.2      # Threshold deteksi awal tangan
HAND_TRACK_CONFIDENCE   = 0.2      # Threshold tracking tangan antar frame
FACE_DETECT_CONFIDENCE  = 0.3      # Threshold deteksi wajah

# Smoothing: mencegah landmark kedip-kedip saat deteksi tidak stabil
HAND_LOST_GRACE_FRAMES  = 8        # Tahan landmark tangan N frame setelah hilang
ACTIVE_HOLD_FRAMES      = 6        # Tahan status AKTIF N frame agar tidak langsung mati

# Pengaturan tampilan landmarks tangan
LANDMARK_COLOR       = (0, 255, 200)   # Warna titik landmark (cyan-hijau)
CONNECTION_COLOR     = (255, 200, 0)   # Warna garis koneksi (kuning)
LANDMARK_RADIUS      = 5               # Ukuran titik landmark
CONNECTION_THICKNESS = 2               # Ketebalan garis koneksi

MOUTH_Y_MARGIN_UP    = 0.14         # Toleransi atas deteksi tutup mulut (diperbesar)
MOUTH_Y_MARGIN_DOWN  = 0.08         # Toleransi bawah deteksi tutup mulut (diperbesar)

# Mode masking background overlay: "auto" | "green" | "black" | "none"
MASK_MODE            = "auto"
GREEN_THRESHOLD      = 80
BLACK_THRESHOLD      = 50

COLOR_ACTIVE         = (0, 255, 100)
COLOR_IDLE           = (0, 200, 255)

# URL model MediaPipe HolisticLandmarker
# Koneksi antar landmark tangan (sesuai topologi MediaPipe Hand)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Ibu jari
    (0, 5), (5, 6), (6, 7), (7, 8),          # Telunjuk
    (0, 9), (9, 10), (10, 11), (11, 12),     # Jari tengah
    (0, 13), (13, 14), (14, 15), (15, 16),   # Jari manis
    (0, 17), (17, 18), (18, 19), (19, 20),   # Kelingking
    (5, 9), (9, 13), (13, 17),               # Telapak tangan
]

MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/holistic_landmarker/float16/latest/"
    "holistic_landmarker.task"
)
MODEL_PATH = "holistic_landmarker.task"


# ============================================================
#  AUTO-DOWNLOAD MODEL
# ============================================================
def download_model():
    if os.path.exists(MODEL_PATH):
        print(f"[INFO] Model ditemukan: {MODEL_PATH}")
        return True

    print(f"[INFO] Mendownload model MediaPipe (~15 MB)...")
    print(f"       URL: {MODEL_URL}")
    try:
        def progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            pct = min(downloaded * 100 / total_size, 100)
            bar = "#" * int(pct // 5) + "." * (20 - int(pct // 5))
            print(f"\r       [{bar}] {pct:.0f}%", end="", flush=True)

        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=progress)
        print(f"\n[INFO] Model berhasil didownload: {MODEL_PATH}")
        return True
    except Exception as e:
        print(f"\n[ERROR] Gagal mendownload model: {e}")
        print("        Download manual dari:")
        print(f"        {MODEL_URL}")
        print(f"        Simpan sebagai '{MODEL_PATH}' di folder yang sama.")
        return False


# ============================================================
#  OVERLAY LOADER
# ============================================================
def load_overlay(path):
    if not os.path.exists(path):
        print(f"[WARNING] File overlay '{path}' tidak ditemukan.")
        print("          Letakkan cat.mp4 di folder yang sama.")
        return None
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[WARNING] Gagal membuka overlay '{path}'.")
        return None
    print(f"[INFO] Overlay dimuat: {path}")
    return cap


def get_overlay_frame(cap_obj):
    if cap_obj is None:
        return None
    ret, frame = cap_obj.read()
    if not ret:
        cap_obj.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap_obj.read()
    return frame if ret else None


# ============================================================
#  MASKING (v1.1)
# ============================================================
def remove_green_screen(bgr):
    hsv    = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lower  = np.array([35,  40,  40])
    upper  = np.array([85, 255, 255])
    mask   = cv2.inRange(hsv, lower, upper)
    kernel = np.ones((3, 3), np.uint8)
    mask   = cv2.dilate(mask, kernel, iterations=1)
    return bgr, cv2.bitwise_not(mask)


def remove_black_background(bgr):
    gray       = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, alpha   = cv2.threshold(gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY)
    return bgr, alpha


def auto_mask(bgr):
    sample = bgr[5:15, 5:15]
    b, g, r = sample.mean(axis=(0, 1))
    if g > r + GREEN_THRESHOLD and g > b + GREEN_THRESHOLD:
        return remove_green_screen(bgr)
    if b < BLACK_THRESHOLD and g < BLACK_THRESHOLD and r < BLACK_THRESHOLD:
        return remove_black_background(bgr)
    alpha = np.full((bgr.shape[0], bgr.shape[1]), 255, dtype=np.uint8)
    return bgr, alpha


def apply_overlay(frame, ov_bgr, alpha_mask, x_center, y_bottom):
    if ov_bgr is None:
        return frame
    oh, ow   = ov_bgr.shape[:2]
    fh, fw   = frame.shape[:2]
    x1       = x_center - ow // 2
    y1       = y_bottom - oh
    fx1, fy1 = max(0, x1),        max(0, y1)
    fx2, fy2 = min(fw, x1 + ow),  min(fh, y1 + oh)
    ox1, oy1 = fx1 - x1,          fy1 - y1
    ox2, oy2 = ox1 + (fx2 - fx1), oy1 + (fy2 - fy1)
    if fx2 <= fx1 or fy2 <= fy1:
        return frame
    try:
        roi              = frame[fy1:fy2, fx1:fx2].astype(np.float32)
        ov_crop          = ov_bgr[oy1:oy2, ox1:ox2].astype(np.float32)
        m                = alpha_mask[oy1:oy2, ox1:ox2].astype(np.float32) / 255.0
        m3               = m[:, :, np.newaxis]
        frame[fy1:fy2, fx1:fx2] = (ov_crop * m3 + roi * (1 - m3)).astype(np.uint8)
    except Exception:
        pass
    return frame


# ============================================================
#  WAVE DETECTOR  (buffer lebih besar, lebih stabil)
# ============================================================
class WaveDetector:
    def __init__(self, buf=10, sensitivity=MIN_WAVE_SENSITIVITY):
        self.buf         = []
        self.buf_size    = buf
        self.sensitivity = sensitivity
        self.wave_count  = 0      # hitung berapa kali arah berubah (lebih akurat)

    def update(self, x):
        self.buf.append(x)
        if len(self.buf) > self.buf_size:
            self.buf.pop(0)

    def is_waving(self):
        if len(self.buf) < 3:
            return False
        # Hitung total perpindahan X
        total_delta = sum(
            abs(self.buf[i] - self.buf[i-1])
            for i in range(1, len(self.buf))
        )
        # Cukup jika total gerakan melebihi threshold
        return total_delta > self.sensitivity * 1.5


# ============================================================
#  HAND LANDMARKS DRAWING
# ============================================================
def draw_hand_landmarks(frame, hand_lm, active=False):
    """
    Gambar keypoints dan koneksi antar landmark pada satu tangan.
    Warna berubah saat gestur aktif.
    """
    if not hand_lm:
        return frame

    fh, fw = frame.shape[:2]

    # Konversi koordinat normalized ke pixel
    points = [
        (int(lm.x * fw), int(lm.y * fh))
        for lm in hand_lm
    ]

    dot_color  = (0, 255, 100)  if active else LANDMARK_COLOR
    line_color = (0, 200, 255)  if active else CONNECTION_COLOR

    # Gambar garis koneksi dulu (di bawah titik)
    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx < len(points) and end_idx < len(points):
            cv2.line(frame, points[start_idx], points[end_idx],
                     line_color, CONNECTION_THICKNESS, cv2.LINE_AA)

    # Gambar titik landmark
    for i, (px, py) in enumerate(points):
        # Ujung jari (4, 8, 12, 16, 20) lebih besar
        radius = LANDMARK_RADIUS + 2 if i in (4, 8, 12, 16, 20) else LANDMARK_RADIUS
        cv2.circle(frame, (px, py), radius + 1, (0, 0, 0), -1)   # outline hitam
        cv2.circle(frame, (px, py), radius, dot_color, -1, cv2.LINE_AA)

    return frame


# ============================================================
#  UI HELPERS
# ============================================================
def draw_status(frame, text, active):
    h, w    = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 65), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    color   = COLOR_ACTIVE if active else COLOR_IDLE
    cv2.putText(frame, text, (20, 45), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2, cv2.LINE_AA)
    return frame


def draw_debug(frame, mouth_covered, is_waving):
    h, w = frame.shape[:2]
    y = 100

    def indicator(label, val, y_pos):
        col  = (0, 255, 100) if val else (0, 0, 200)
        icon = "v" if val else "x"
        cv2.putText(frame, f"[{icon}] {label}", (w - 230, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)

    indicator("Mulut Tertutup",  mouth_covered, y)
    indicator("Tangan Melambai", is_waving,     y + 30)
    return frame


# ============================================================
#  SHARED STATE  (thread-safe + grace period agar tidak kedip)
# ============================================================
class DetectionState:
    def __init__(self):
        self.lock           = threading.Lock()
        self.face_landmarks = []
        self.left_hand      = []
        self.right_hand     = []

        # Cache landmark terakhir yang valid + counter grace period
        self._last_left     = []
        self._last_right    = []
        self._left_grace    = 0
        self._right_grace   = 0

    def update(self, result):
        with self.lock:
            self.face_landmarks = result.face_landmarks or []

            new_left  = result.left_hand_landmarks  or []
            new_right = result.right_hand_landmarks or []

            # Jika tangan baru terdeteksi → update cache & reset grace
            if new_left:
                self._last_left  = new_left
                self._left_grace = HAND_LOST_GRACE_FRAMES
            else:
                # Tidak terdeteksi → kurangi grace counter
                self._left_grace = max(0, self._left_grace - 1)

            if new_right:
                self._last_right  = new_right
                self._right_grace = HAND_LOST_GRACE_FRAMES
            else:
                self._right_grace = max(0, self._right_grace - 1)

            # Gunakan cache selama masih dalam grace period
            self.left_hand  = self._last_left  if self._left_grace  > 0 else []
            self.right_hand = self._last_right if self._right_grace > 0 else []

    def get(self):
        with self.lock:
            return (
                list(self.face_landmarks),
                list(self.left_hand),
                list(self.right_hand),
            )


# ============================================================
#  MAIN
# ============================================================
def main():
    print("=" * 55)
    print("  Kicau Mania v1.1  --  Gesture Overlay")
    print("  MediaPipe 0.10+ / Tasks API")
    print("=" * 55)

    # Download model jika belum ada
    if not download_model():
        sys.exit(1)

    # Load overlay
    overlay_cap   = load_overlay(OVERLAY_PATH)
    ov_fps = overlay_cap.get(cv2.CAP_PROP_FPS) if (overlay_cap and overlay_cap.isOpened()) else 30
    if ov_fps <= 0: ov_fps = 30
    ov_delay        = 1.0 / (ov_fps * OVERLAY_SPEED)
    last_ov_time    = 0
    cached_ov_frame = None
    wave_detector = WaveDetector()
    wave_det_l    = WaveDetector()   # detector terpisah per tangan agar lebih akurat
    wave_det_r    = WaveDetector()
    state         = DetectionState()
    frame_ts      = 0
    active_hold   = 0                # counter tahan status aktif

    # Callback: dipanggil oleh MediaPipe setiap ada hasil deteksi
    def on_result(result, output_image, timestamp_ms):
        state.update(result)

    # Inisialisasi HolisticLandmarker dengan Tasks API
    base_opts  = mp_base.BaseOptions(model_asset_path=MODEL_PATH)
    opts       = mp_vision.HolisticLandmarkerOptions(
        base_options                  = base_opts,
        running_mode                  = VisionTaskRunningMode.LIVE_STREAM,
        min_face_detection_confidence = FACE_DETECT_CONFIDENCE,
        min_face_landmarks_confidence = FACE_DETECT_CONFIDENCE,
        min_hand_landmarks_confidence = HAND_TRACK_CONFIDENCE,
        result_callback               = on_result,
    )
    landmarker = mp_vision.HolisticLandmarker.create_from_options(opts)

    # Buka kamera
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Kamera {CAMERA_INDEX} tidak bisa dibuka!")
        sys.exit(1)

    # Set resolusi kamera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Resolusi kamera: {actual_w}x{actual_h}")

    print(f"\n[INFO] Kamera aktif. Tekan Q untuk keluar.\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror mode
        frame  = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]

        # Kirim frame ke MediaPipe secara async
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        frame_ts += 1
        landmarker.detect_async(mp_img, frame_ts)

        # Baca hasil deteksi terbaru
        face_lm, left_lm, right_lm = state.get()

        mouth_covered = False
        is_waving     = False
        forehead_x    = fw // 2
        forehead_y    = fh // 4

        if face_lm:
            mouth_y    = face_lm[13].y
            forehead_x = int(face_lm[10].x * fw)
            forehead_y = int(face_lm[10].y * fh)

            hands = {}
            if left_lm:  hands["Kiri"]  = (left_lm,  wave_det_l)
            if right_lm: hands["Kanan"] = (right_lm, wave_det_r)

            for label, (hand_lm, wdet) in hands.items():
                # Cek tutup mulut: pakai beberapa landmark jari agar lebih robust
                # Landmark 9 (MCP jari tengah) dan 0 (pergelangan)
                finger_ys = [hand_lm[i].y for i in [0, 5, 9, 13, 17]]
                avg_hand_y = sum(finger_ys) / len(finger_ys)
                if mouth_y - MOUTH_Y_MARGIN_UP < avg_hand_y < mouth_y + MOUTH_Y_MARGIN_DOWN:
                    mouth_covered = True

                # Update wave detector per tangan
                wdet.update(hand_lm[0].x)
                if wdet.is_waving():
                    is_waving = True

            # Jika hanya 1 tangan terdeteksi → tidak bisa lakukan 2 gestur sekaligus
            if len(hands) == 1 and mouth_covered and is_waving:
                is_waving = False

        # --- Active Hold: tahan status aktif beberapa frame agar tidak kedip ---
        raw_active = mouth_covered and is_waving
        if raw_active:
            active_hold = ACTIVE_HOLD_FRAMES
        elif active_hold > 0:
            active_hold -= 1
        is_active = active_hold > 0

        # --- Render overlay (atas + kiri + kanan) ---
        if is_active:
            status = "KICAU MANIA!"

            # Landmark pipi untuk menghitung lebar wajah
            # 234 = pipi kanan frame, 454 = pipi kiri frame (sudah mirror)
            if face_lm and len(face_lm) > 454:
                cheek_r_x  = int(face_lm[234].x * fw)
                cheek_l_x  = int(face_lm[454].x * fw)
                face_mid_y = int(face_lm[1].y   * fh)   # ujung hidung = tengah wajah

                # Geser overlay ke luar dari tepi pipi
                half_face  = abs(cheek_l_x - cheek_r_x) // 2
                offset_x   = half_face + OVERLAY_SIZE // 2 + 15

                pos_top   = (forehead_x,              forehead_y)
                pos_left  = (forehead_x - offset_x,   face_mid_y)
                pos_right = (forehead_x + offset_x,   face_mid_y)
            else:
                pos_top   = (forehead_x,                     forehead_y)
                pos_left  = (forehead_x - OVERLAY_SIZE,      forehead_y + 60)
                pos_right = (forehead_x + OVERLAY_SIZE,      forehead_y + 60)

            # Ambil 3 frame (bisa sama, video loop otomatis)
            import time
            now = time.time()
            if now - last_ov_time >= ov_delay:
                cached_ov_frame = get_overlay_frame(overlay_cap)
                last_ov_time = now
            raw_frames = [cached_ov_frame] * 3

            for raw_ov, (ox, oy) in zip(raw_frames, [pos_top, pos_left, pos_right]):
                if raw_ov is None:
                    continue
                ov = cv2.resize(raw_ov, (OVERLAY_SIZE, OVERLAY_SIZE))

                if MASK_MODE == "green":
                    ov, alpha = remove_green_screen(ov)
                elif MASK_MODE == "black":
                    ov, alpha = remove_black_background(ov)
                elif MASK_MODE == "auto":
                    ov, alpha = auto_mask(ov)
                else:
                    alpha = np.full((OVERLAY_SIZE, OVERLAY_SIZE), 255, dtype=np.uint8)

                frame = apply_overlay(frame, ov, alpha, ox, oy)
        else:
            status = "Tutup Mulut & Goyangkan Tangan!"

        # --- Gambar landmarks tangan ---
        if left_lm:
            frame = draw_hand_landmarks(frame, left_lm,  active=is_active)
        if right_lm:
            frame = draw_hand_landmarks(frame, right_lm, active=is_active)

        # --- UI ---
        frame = draw_status(frame, status, is_active)
        frame = draw_debug(frame, mouth_covered, is_waving)

        cv2.imshow("Kicau Mania v1.1", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    

    # Cleanup
    cap.release()
    if overlay_cap:
        overlay_cap.release()
    landmarker.close()
    cv2.destroyAllWindows()
    print("[INFO] Selesai.")


if __name__ == "__main__":
    main()