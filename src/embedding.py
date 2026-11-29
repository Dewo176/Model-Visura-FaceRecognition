"""Fungsi ekstraksi embedding untuk tiap model (dipakai di notebook 03-05).

Semua fungsi menerima wajah hasil notebook 02 (BGR, 112x112, sudah di-align).

| Model         | Cara kerja                                   | Dimensi | Skor kemiripan          |
|---------------|----------------------------------------------|---------|-------------------------|
| baseline16    | piksel grayscale diperkecil ke 16x16         | 256     | cosine                  |
| lbph          | histogram Local Binary Pattern per kotak 8x8 | 3776    | -(jarak chi-square)     |
| mobilefacenet | CNN ringan (TFLite), input 112x112           | 192     | cosine                  |
| facenet512    | CNN (TFLite), input 160x160                  | 512     | cosine                  |

Sumber model pretrained (disimpan di models/pretrained/):
- mobilefacenet.tflite : github.com/MCarlomagno/FaceRecognitionAuth (BSD-3-Clause)
- facenet_512.tflite   : github.com/shubham0204/FaceRecognition_With_FaceNet_Android (Apache-2.0)
"""
from __future__ import annotations

import urllib.request

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from .config import PRETRAINED_DIR

# ---------------------------------------------------------------- utilitas
def l2_normalize(x: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


# ---------------------------------------------------------------- baseline 16x16
def embed_baseline16(face: np.ndarray) -> np.ndarray:
    """Grayscale 16x16 -> 256 angka, distandarkan (rata-rata 0, std 1) lalu dinormalisasi L2."""
    g = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    v = cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v = (v - v.mean()) / (v.std() + 1e-6)
    return l2_normalize(v)


# ---------------------------------------------------------------- LBPH
LBP_POINTS, LBP_RADIUS, LBP_GRID = 8, 1, 8
LBP_BINS = LBP_POINTS * (LBP_POINTS - 1) + 3   # 59 pola "uniform"


def embed_lbph(face: np.ndarray) -> np.ndarray:
    """Histogram LBP (uniform, P=8, R=1) pada grid 8x8 kotak, digabung -> 8*8*59 = 3776 angka.

    Sama dengan ide LBPH di OpenCV; histogram tiap kotak dinormalisasi (jumlah = 1).
    """
    g = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(g, LBP_POINTS, LBP_RADIUS, method="nri_uniform").astype(np.int32)
    h, w = lbp.shape
    ys = np.linspace(0, h, LBP_GRID + 1).astype(int)
    xs = np.linspace(0, w, LBP_GRID + 1).astype(int)
    hist = []
    for i in range(LBP_GRID):
        for j in range(LBP_GRID):
            cell = lbp[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            hc = np.bincount(cell.ravel(), minlength=LBP_BINS).astype(np.float32)
            hist.append(hc / max(hc.sum(), 1))
    return np.concatenate(hist)


# ---------------------------------------------------------------- model TFLite
MODEL_URLS = {
    "mobilefacenet.tflite":
        "https://raw.githubusercontent.com/MCarlomagno/FaceRecognitionAuth/master/assets/mobilefacenet.tflite",
    "facenet_512.tflite":
        "https://raw.githubusercontent.com/shubham0204/FaceRecognition_With_FaceNet_Android/"
        "master/app/src/main/assets/facenet_512.tflite",
}


def download_model(filename: str, force: bool = False):
    path = PRETRAINED_DIR / filename
    if force or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Mengunduh {filename} -> {path}")
        urllib.request.urlretrieve(MODEL_URLS[filename], path)
    return path


def _prep_mobilefacenet(face: np.ndarray) -> np.ndarray:
    """RGB 112x112, (x - 128) / 128  (sama dengan kode Flutter sumber model)."""
    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32)
    return (rgb - 128.0) / 128.0


def _prep_facenet(face: np.ndarray) -> np.ndarray:
    """RGB, diperbesar ke 160x160, distandarkan per gambar (sama dengan kode Android sumber model)."""
    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    std = max(rgb.std(), 1.0 / np.sqrt(rgb.size))
    return (rgb - rgb.mean()) / std


class TFLiteEmbedder:
    """Pembungkus model TFLite: wajah BGR 112x112 -> embedding (sudah dinormalisasi L2)."""

    def __init__(self, filename: str, preprocess):
        import tensorflow as tf  # impor di sini supaya baseline/LBPH tidak perlu memuat TensorFlow

        self.path = download_model(filename)
        self.preprocess = preprocess
        self.interpreter = tf.lite.Interpreter(model_path=str(self.path))
        self.interpreter.allocate_tensors()
        self._in = self.interpreter.get_input_details()[0]
        self._out = self.interpreter.get_output_details()[0]
        self.input_shape = tuple(self._in["shape"])
        self.dim = int(self._out["shape"][-1])

    def __call__(self, face: np.ndarray) -> np.ndarray:
        x = self.preprocess(face)[None].astype(np.float32)
        self.interpreter.set_tensor(self._in["index"], x)
        self.interpreter.invoke()
        return l2_normalize(self.interpreter.get_tensor(self._out["index"])[0].copy())


# ---------------------------------------------------------------- daftar model
MODELS = {
    # nama        : (keterangan,                 jenis skor)
    "baseline16":    ("Baseline piksel 16x16",    "cosine"),
    "lbph":          ("LBPH (histogram LBP)",     "chi2"),
    "mobilefacenet": ("MobileFaceNet (TFLite)",   "cosine"),
    "facenet512":    ("FaceNet-512 (TFLite)",     "cosine"),
}


MODEL_FILES = {   # file TFLite di models/pretrained/ untuk model deep learning
    "mobilefacenet": "mobilefacenet.tflite",
    "facenet512": "facenet_512.tflite",
}


def get_embedder(name: str):
    """Kembalikan fungsi `f(wajah_bgr) -> embedding` untuk model `name`."""
    if name == "baseline16":
        return embed_baseline16
    if name == "lbph":
        return embed_lbph
    if name == "mobilefacenet":
        return TFLiteEmbedder(MODEL_FILES[name], _prep_mobilefacenet)
    if name == "facenet512":
        return TFLiteEmbedder(MODEL_FILES[name], _prep_facenet)
    raise ValueError(f"Model tidak dikenal: {name}. Pilihan: {list(MODELS)}")


# ---------------------------------------------------------------- skor kemiripan
def similarity_matrix(A: np.ndarray, B: np.ndarray, metric: str,
                      max_elements: int = 20_000_000) -> np.ndarray:
    """Skor kemiripan setiap baris A dengan setiap baris B -> matriks (len(A), len(B)).

    Makin BESAR makin mirip, untuk semua metrik:
    - "cosine": dot product embedding yang sudah dinormalisasi L2 (rentang -1..1)
    - "chi2"  : minus jarak chi-square antar-histogram (rentang -inf..0).
                Dihitung per potongan agar memori sementara <= max_elements angka (~80 MB).
    """
    A = np.asarray(A, np.float32)
    B = np.asarray(B, np.float32)
    if metric == "cosine":
        return l2_normalize(A) @ l2_normalize(B).T
    if metric == "chi2":
        out = np.empty((len(A), len(B)), np.float32)
        chunk = max(1, max_elements // (len(B) * A.shape[1]))
        for s in range(0, len(A), chunk):
            a = A[s:s + chunk, None, :]
            out[s:s + chunk] = -(((a - B[None]) ** 2) / (a + B[None] + 1e-10)).sum(-1)
        return out
    raise ValueError(f"metric tidak dikenal: {metric}")


def make_templates(emb: np.ndarray, labels, metric: str):
    """Gabungkan beberapa embedding enroll per orang menjadi satu template (rata-rata).

    Kembalikan (template, daftar_label_unik).
    """
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    T = np.stack([emb[labels == u].mean(axis=0) for u in uniq])
    if metric == "cosine":
        T = l2_normalize(T)
    return T, uniq
