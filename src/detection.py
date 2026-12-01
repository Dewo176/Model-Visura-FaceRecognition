"""Fungsi deteksi + alignment wajah (dipakai di notebook 02).

Langkah 0: foto diperkecil (interpolasi area) sampai sisi terpanjangnya <= 640 px.
YuNet gagal pada wajah yang sangat besar (wajah memenuhi foto, seperti di kiosk);
deteksi DAN alignment dilakukan pada foto yang sudah diperkecil ini.
Foto LFW (250x250) tidak berubah oleh langkah ini.

Detektor: YuNet (OpenCV `cv2.FaceDetectorYN`). Untuk setiap wajah, YuNet memberi
bounding box + 5 titik wajah (mata kanan, mata kiri, hidung, sudut mulut kanan,
sudut mulut kiri) + skor keyakinan.

Alignment: 5 titik tersebut dicocokkan ke template standar ArcFace 112x112 dengan
transformasi similarity (geser + putar + skala, tanpa distorsi) yang dihitung dengan
least-squares (metode Umeyama, sama seperti InsightFace), lalu dipotong.
Rumus ini sengaja sederhana agar mudah ditiru persis di aplikasi Flutter.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .config import FACE_SIZE, PRETRAINED_DIR

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_PATH = PRETRAINED_DIR / "face_detection_yunet_2023mar.onnx"

# Posisi standar 5 titik wajah pada gambar 112x112 (template ArcFace / InsightFace).
# Urutan: mata kanan, mata kiri, hidung, mulut kanan, mulut kiri
# ("kanan" = kanan orang di foto = sisi kiri gambar).
ARCFACE_TEMPLATE_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)

SCORE_THRESHOLD = 0.7   # wajah dengan skor < ini diabaikan
NMS_THRESHOLD = 0.3
SISI_MAKSIMUM = 640     # foto diperkecil sampai sisi terpanjang <= ini sebelum deteksi
VERSI_PIPELINE = "1.1"  # 1.0 = tanpa perkecil; 1.1 = dengan perkecil (cache lama tidak dipakai lagi)

_detector = None


# ---------------------------------------------------------------- baca / tulis
def read_image(path: str | Path) -> np.ndarray | None:
    """Baca gambar (BGR). Aman untuk path yang berisi spasi / karakter non-ASCII."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: str | Path, image: np.ndarray) -> None:
    """Simpan gambar (BGR). Folder tujuan dibuat otomatis."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise IOError(f"Gagal menyimpan {path}")
    buf.tofile(str(path))


# ---------------------------------------------------------------- detektor
def download_yunet(force: bool = False) -> Path:
    """Unduh model YuNet ke models/pretrained/ (sekali saja)."""
    if force or not YUNET_PATH.exists():
        YUNET_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Mengunduh YuNet -> {YUNET_PATH}")
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
    return YUNET_PATH


def get_detector(score_threshold: float = SCORE_THRESHOLD) -> cv2.FaceDetectorYN:
    """Buat detektor YuNet (dipakai ulang antar pemanggilan)."""
    global _detector
    if _detector is None:
        download_yunet()
        _detector = cv2.FaceDetectorYN.create(
            str(YUNET_PATH), "", (320, 320), score_threshold, NMS_THRESHOLD, 5000)
    _detector.setScoreThreshold(score_threshold)
    return _detector


def perkecil(image: np.ndarray, sisi_maksimum: int = SISI_MAKSIMUM) -> tuple[np.ndarray, float]:
    """Perkecil foto (interpolasi area) agar sisi terpanjang <= sisi_maksimum.

    Ukuran baru dibulatkan ke atas pada .5 (`int(x + 0.5)`, sama dengan `round()` di Dart).
    Kembalikan (foto_kecil, skala). Foto yang sudah cukup kecil dikembalikan apa adanya (skala 1).
    """
    h, w = image.shape[:2]
    if max(h, w) <= sisi_maksimum:
        return image, 1.0
    s = sisi_maksimum / max(h, w)
    ukuran = (int(w * s + 0.5), int(h * s + 0.5))
    return cv2.resize(image, ukuran, interpolation=cv2.INTER_AREA), s


def detect_faces(image: np.ndarray, score_threshold: float = SCORE_THRESHOLD) -> np.ndarray:
    """Deteksi semua wajah pada gambar BGR.

    Kembalikan array (N, 15): [x, y, w, h, 5 titik (x,y) x5, skor].
    N = 0 bila tidak ada wajah.
    """
    detector = get_detector(score_threshold)
    h, w = image.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(image)
    return np.empty((0, 15), np.float32) if faces is None else faces


def pick_face(faces: np.ndarray, image_shape: tuple, pick: str = "largest") -> int:
    """Pilih satu wajah bila terdeteksi lebih dari satu.

    pick="largest": wajah terbesar (cocok untuk kiosk / foto sukarelawan).
    pick="center" : wajah paling dekat ke tengah gambar (cocok untuk LFW,
                    karena orang yang diberi label selalu berada di tengah).
    """
    if pick == "largest":
        return int(np.argmax(faces[:, 2] * faces[:, 3]))
    if pick == "center":
        h, w = image_shape[:2]
        cx = faces[:, 0] + faces[:, 2] / 2
        cy = faces[:, 1] + faces[:, 3] / 2
        return int(np.argmin((cx - w / 2) ** 2 + (cy - h / 2) ** 2))
    raise ValueError(f"pick tidak dikenal: {pick}")


# ---------------------------------------------------------------- alignment
def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Matriks 2x3 transformasi similarity (skala + putar + geser) yang memetakan
    titik `src` ke `dst` dengan galat kuadrat terkecil (Umeyama, 1991).

    Langkah (mudah ditulis ulang di Dart):
    1. Kurangi rata-rata:     s = src - mean(src),  d = dst - mean(dst)
    2. Matriks kovarians 2x2: C = d^T s / n
    3. SVD: C = U diag(S) V^T;  D = diag(1, sign(det(U V^T)))
    4. Rotasi R = U D V^T;  skala c = trace(diag(S) D) / (sum(s^2) / n)
    5. Geser t = mean(dst) - c R mean(src);   M = [c R | t]
    """
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    s, d = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(d.T @ s / len(src))
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt)) or 1.0])
    R = U @ D @ Vt
    c = float((S * np.diag(D)).sum() / ((s ** 2).sum() / len(src)))
    t = mu_d - c * R @ mu_s
    return np.hstack([c * R, t[:, None]])


def align_face(image: np.ndarray, landmarks: np.ndarray,
               size: tuple[int, int] = FACE_SIZE) -> np.ndarray:
    """Luruskan wajah berdasarkan 5 titik wajah lalu potong ke `size`."""
    src = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    dst = ARCFACE_TEMPLATE_112.astype(np.float64) * np.array([size[0] / 112, size[1] / 112])
    M = similarity_transform(src, dst)
    return cv2.warpAffine(image, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def detect_and_align(image: np.ndarray, size: tuple[int, int] = FACE_SIZE,
                     pick: str = "largest", score_threshold: float = SCORE_THRESHOLD):
    """Perkecil foto, deteksi wajah, pilih satu, lalu alignment (semuanya pada foto yang diperkecil).

    Kembalikan (wajah_112, info) atau (None, info) bila tidak ada wajah.
    `info` berisi: n_wajah, skor, bbox, landmarks (koordinat foto yang diperkecil), skala.
    """
    image, skala = perkecil(image)
    faces = detect_faces(image, score_threshold)
    info = {"n_wajah": len(faces), "skor": None, "bbox": None, "landmarks": None, "skala": skala}
    if len(faces) == 0:
        return None, info
    face = faces[pick_face(faces, image.shape, pick)]
    info.update(skor=float(face[14]), bbox=face[:4].round().astype(int).tolist(),
                landmarks=face[4:14].reshape(5, 2))
    return align_face(image, face[4:14], size), info
