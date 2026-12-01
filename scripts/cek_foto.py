"""Jalankan pipeline pengenalan wajah Visura pada foto, langkah demi langkah.

Dipakai tim aplikasi untuk mencari di langkah mana hasil Dart/Flutter berbeda
dengan Python: setiap langkah mencetak angka yang bisa dibandingkan langsung.

Contoh (dari folder repo riset, .venv aktif):

    # satu foto: tampilkan semua langkah
    python scripts/cek_foto.py foto.jpg

    # simulasi pendaftaran (1-3 foto) lalu scan satu foto
    python scripts/cek_foto.py scan.jpg --daftar daftar1.jpg daftar2.jpg

    # simpan wajah 112x112 dan embedding lengkap untuk dibandingkan
    python scripts/cek_foto.py foto.jpg --simpan hasil_cek/

Langkah-langkahnya sama dengan models/export/README.md dan notebook 02-05.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")       # sembunyikan log TensorFlow yang tidak relevan
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore", category=UserWarning)

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src import detection as det  # noqa: E402
from src import embedding as emb  # noqa: E402

TEMPLATE = det.ARCFACE_TEMPLATE_112.astype(np.float64).round(4)
EXIF_ORIENTATION = 0x0112


def baca_konfigurasi() -> dict:
    """Threshold dan versi dari hasil ekspor (notebook 05), atau dari notebook 04."""
    for path in (config.EXPORT_DIR / "visura_face_config.json", config.TABLES_DIR / "04_threshold_final.json"):
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            threshold = data.get("pencocokan", {}).get("threshold", data.get("threshold"))
            return {"threshold": float(threshold), "sumber": path.relative_to(ROOT).as_posix()}
    raise FileNotFoundError("Threshold tidak ditemukan. Jalankan notebook 04 dan 05 dulu.")


def baca_foto(path: Path) -> tuple[np.ndarray, int]:
    """Baca foto, terapkan rotasi EXIF (seperti seharusnya di aplikasi), kembalikan BGR."""
    with Image.open(path) as im:
        orientasi = im.getexif().get(EXIF_ORIENTATION, 1)
        tegak = ImageOps.exif_transpose(im).convert("RGB")
    return cv2.cvtColor(np.asarray(tegak), cv2.COLOR_RGB2BGR), int(orientasi)


def similarity_bentuk_tertutup(src: np.ndarray) -> np.ndarray:
    """Least-squares similarity tanpa SVD: rumus yang sama dengan contoh Dart di README."""
    ms, md = src.mean(0), TEMPLATE.mean(0)
    s, d = src - ms, TEMPLATE - md
    den = (s ** 2).sum()
    a = (s[:, 0] * d[:, 0] + s[:, 1] * d[:, 1]).sum() / den
    b = (s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]).sum() / den
    R = np.array([[a, -b], [b, a]])
    return np.hstack([R, (md - R @ ms)[:, None]])


def proses(path: Path, embedder, cetak: bool = True) -> dict | None:
    """Jalankan langkah 1-6 pada satu foto. Kembalikan hasil, atau None bila tidak ada wajah."""
    def p(*a):
        if cetak:
            print(*a)

    img, orientasi = baca_foto(path)
    h, w = img.shape[:2]
    p(f"\n=== {path.name}")
    p(f"[1] Foto      : {w}x{h} piksel setelah rotasi EXIF (tag orientasi = {orientasi}"
      f"{', tidak diputar' if orientasi == 1 else ', SUDAH diputar'})")
    img, skala = det.perkecil(img)
    if skala < 1:
        p(f"    diperkecil: {img.shape[1]}x{img.shape[0]} (skala {skala:.6f}, interpolasi area, sisi maks "
          f"{det.SISI_MAKSIMUM} px); langkah berikutnya memakai foto ini")
    else:
        p(f"    tidak diperkecil (sisi terpanjang <= {det.SISI_MAKSIMUM} px)")

    faces = det.detect_faces(img)
    p(f"[2] Deteksi   : {len(faces)} wajah dengan skor >= {det.SCORE_THRESHOLD} (YuNet, NMS {det.NMS_THRESHOLD})")
    if len(faces) == 0:
        p("    -> DITOLAK: tidak ada wajah. Aplikasi harus meminta foto ulang.")
        return None
    for i, f in enumerate(faces):
        x, y, fw, fh = f[:4]
        p(f"    wajah {i}: kotak x={x:.1f} y={y:.1f} lebar={fw:.1f} tinggi={fh:.1f} skor={f[14]:.3f}")
    i = det.pick_face(faces, img.shape, pick="largest")
    p(f"    dipilih  : wajah {i} (terbesar)")

    # dibulatkan 3 desimal, sama dengan test_vectors, agar matriksnya bisa dibandingkan persis
    lm = faces[i][4:14].reshape(5, 2).astype(np.float64).round(3)
    nama_titik = ["mata kanan", "mata kiri", "ujung hidung", "mulut kanan", "mulut kiri"]
    p("[3] 5 titik   :" + ("  (koordinat foto yang diperkecil)" if skala < 1 else ""))
    for nama, (x, y) in zip(nama_titik, lm):
        p(f"    {nama:12s} x={x:8.3f}  y={y:8.3f}")

    M = similarity_bentuk_tertutup(lm)
    p("[4] Matriks alignment (2x3, least-squares):")
    p(f"    [{M[0, 0]: .6f} {M[0, 1]: .6f} {M[0, 2]: .4f}]")
    p(f"    [{M[1, 0]: .6f} {M[1, 1]: .6f} {M[1, 2]: .4f}]")
    wajah = cv2.warpAffine(img, M, config.FACE_SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    rgb = cv2.cvtColor(wajah, cv2.COLOR_BGR2RGB).astype(np.float32)
    x = (rgb - 128.0) / 128.0
    p(f"[5] Input model: bentuk [1,112,112,3] RGB, (piksel-128)/128 -> min {x.min():.4f} maks {x.max():.4f} "
      f"rata-rata {x.mean():.4f}")
    p(f"    piksel tengah (56,56) R,G,B = {rgb[56, 56].astype(int).tolist()} -> "
      f"{[round(float(v), 4) for v in x[56, 56]]}")

    e = embedder(wajah).astype(np.float64)
    p(f"[6] Embedding : {len(e)} angka, panjang L2 = {np.linalg.norm(e):.6f}")
    p(f"    8 angka pertama: {e[:8].round(6).tolist()}")
    return {"file": path.name, "orientasi_exif": orientasi, "skala_perkecil": round(skala, 6),
            "ukuran_diperkecil": [int(img.shape[1]), int(img.shape[0])], "n_wajah": int(len(faces)),
            "skor_deteksi": float(faces[i][14]), "landmarks_5": lm.round(3).tolist(),
            "matriks_alignment": M.round(6).tolist(), "embedding": e.round(6).tolist(), "_wajah": wajah}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("foto", type=Path, help="foto yang diperiksa (atau di-scan)")
    ap.add_argument("--daftar", type=Path, nargs="+", metavar="FOTO",
                    help="1-3 foto pendaftaran; template = rata-rata embedding-nya, lalu foto utama dicocokkan")
    ap.add_argument("--simpan", type=Path, metavar="FOLDER",
                    help="simpan wajah 112x112 (PNG) dan hasil lengkap (JSON) ke folder ini")
    args = ap.parse_args()

    for f in [args.foto, *(args.daftar or [])]:
        if not f.exists():
            ap.error(f"file tidak ditemukan: {f}")
    if args.daftar and len(args.daftar) > 3:
        ap.error("--daftar maksimal 3 foto")

    cfg = baca_konfigurasi()
    embedder = emb.get_embedder("mobilefacenet")
    print(f"Threshold {cfg['threshold']} (dari {cfg['sumber']}); model {emb.MODEL_FILES['mobilefacenet']}")

    hasil = {"threshold": cfg["threshold"], "foto": proses(args.foto, embedder)}

    if args.daftar:
        daftar = [proses(f, embedder) for f in args.daftar]
        ok = [d for d in daftar if d is not None]
        print(f"\n[7] Pendaftaran: {len(ok)} dari {len(daftar)} foto punya wajah")
        if ok and hasil["foto"] is not None:
            E = np.array([d["embedding"] for d in ok])
            t = E.mean(0)
            t /= np.linalg.norm(t)
            skor = float(np.dot(hasil["foto"]["embedding"], t))
            print(f"    template = rata-rata {len(ok)} embedding lalu L2; 8 angka pertama: {t[:8].round(6).tolist()}")
            for d in ok:
                print(f"    cosine {args.foto.name} vs {d['file']:25s} = {np.dot(hasil['foto']['embedding'], d['embedding']):.6f}")
            keputusan = "DITERIMA" if skor >= cfg["threshold"] else "DITOLAK"
            print(f"[8] Cosine ke template = {skor:.6f} -> {keputusan} (threshold {cfg['threshold']})")
            hasil.update(daftar=daftar, template=t.round(6).tolist(), skor=round(skor, 6), keputusan=keputusan)

    if args.simpan:
        args.simpan.mkdir(parents=True, exist_ok=True)
        for d in [hasil["foto"], *(hasil.get("daftar") or [])]:
            if d is not None:
                det.write_image(args.simpan / f"{Path(d['file']).stem}_112.png", d["_wajah"])

        def bersih(o):
            if isinstance(o, dict):
                return {k: bersih(v) for k, v in o.items() if not k.startswith("_")}
            if isinstance(o, list):
                return [bersih(v) for v in o]
            return o

        out = args.simpan / f"{args.foto.stem}_cek.json"
        out.write_text(json.dumps(bersih(hasil), indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\nDisimpan: wajah 112x112 (PNG) dan {out}")


if __name__ == "__main__":
    main()
