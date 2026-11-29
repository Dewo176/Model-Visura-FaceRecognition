"""Lokasi folder & pengaturan umum proyek."""
from pathlib import Path

# ---- Lokasi folder ----
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
LFW_DIR = DATA_DIR / "lfw"
LFW_SIM_DIR = DATA_DIR / "lfw_sim"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CONSENT_DIR = DATA_DIR / "consent"   # RAHASIA - jangan di-commit
KAGGLE_DIR = DATA_DIR / "kaggle_faces"  # dataset Kaggle vasukipatel/face-recognition-dataset (notebook 06)

MODELS_DIR = ROOT_DIR / "models"
PRETRAINED_DIR = MODELS_DIR / "pretrained"
EXPORT_DIR = MODELS_DIR / "export"

RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# Subfolder alur aplikasi (berlaku untuk lfw_sim dan raw)
SPLITS = ("enroll", "probe", "impostor")

# ---- Pengaturan umum ----
SEED = 42
FACE_SIZE = (112, 112)          # ukuran wajah setelah alignment
ENROLL_MIN, ENROLL_MAX = 1, 3   # jumlah foto enroll per orang
IMAGE_EXTS = (".jpg", ".jpeg", ".png")

# ---- Simulasi LFW (notebook 01) ----
LFW_IMAGES_DIR = LFW_DIR / "lfw_home" / "lfw"  # foto asli LFW setelah diunduh & diekstrak
MIN_FOTO_TERDAFTAR = 4      # orang dengan >= 4 foto -> "mahasiswa terdaftar"
MAX_PROBE_PER_ORANG = 10    # batasi probe per orang agar tidak didominasi segelintir orang
                            # (mis. George W. Bush punya 530 foto); None = tanpa batas

EXPORT_MODEL_PATH = EXPORT_DIR / "visura_face.tflite"


def ensure_dirs() -> None:
    """Buat semua folder penting bila belum ada."""
    folders = [LFW_DIR, CONSENT_DIR, PRETRAINED_DIR, EXPORT_DIR, FIGURES_DIR, TABLES_DIR]
    for base in (LFW_SIM_DIR, RAW_DIR):
        folders += [base / s for s in SPLITS]
    folders += [PROCESSED_DIR / "lfw_sim", PROCESSED_DIR / "raw"]
    for f in folders:
        f.mkdir(parents=True, exist_ok=True)
