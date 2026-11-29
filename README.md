# Visura-FaceRecognition

Eksperimen pengenalan wajah untuk aplikasi Visura (kiosk presensi berbasis Flutter).

## Struktur folder

| Folder | Isi |
|---|---|
| `data/lfw/` | Dataset LFW asli (diunduh otomatis oleh notebook 01) |
| `data/lfw_sim/` | Simulasi alur aplikasi dari LFW: `enroll/`, `probe/`, `impostor/` |
| `data/raw/` | Foto sukarelawan, struktur sama dengan `lfw_sim` (mis. `enroll/P001/P001_e01.jpg`) |
| `data/processed/` | Wajah hasil deteksi + alignment 112×112 (notebook 02) |
| `data/consent/` | Formulir persetujuan + daftar kode↔nama — **RAHASIA, tidak di-commit** |
| `models/pretrained/` | Model unduhan (MobileFaceNet, FaceNet) |
| `models/export/` | Model final untuk Flutter (`visura_face.tflite`) |
| `notebooks/` | Notebook eksperimen 01–05 |
| `src/` | Fungsi bersama: `config`, `detection`, `embedding`, `evaluation` |
| `scripts/cek_foto.py` | Jalankan seluruh pipeline pada satu foto dan cetak tiap langkah (untuk mencocokkan hasil aplikasi Flutter) |
| `results/` | Grafik (`figures/`) dan tabel CSV (`tables/`) untuk laporan |

## Urutan notebook

1. `01_eksplorasi_lfw.ipynb` — unduh LFW, buat `lfw_sim`
2. `02_deteksi_alignment.ipynb` — deteksi wajah + potong 112×112
3. `03_perbandingan_model.ipynb` — baseline 16×16 vs LBPH vs MobileFaceNet vs FaceNet
4. `04_threshold_tuning.ipynb` — tentukan threshold, hitung FAR/FRR
5. `05_export_tflite.ipynb` — ekspor model terbaik
6. `06_uji_dataset_lain.ipynb` — uji threshold (tanpa diubah) pada dataset Kaggle, skenario demo 20 mahasiswa. Butuh ZIP [Kaggle Face Recognition Dataset](https://www.kaggle.com/datasets/vasukipatel/face-recognition-dataset) diekstrak ke `data/kaggle_faces/`

## Persiapan

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

Semua isi `data/` dan `models/` diabaikan oleh git (hanya struktur foldernya yang disimpan lewat `.gitkeep`), sehingga foto wajah dan data persetujuan tidak ikut ter-upload.
