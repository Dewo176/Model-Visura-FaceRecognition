# Visura Face - panduan integrasi Flutter

Dibuat otomatis oleh `notebooks/05_export_tflite.ipynb`. Semua angka ada juga di `visura_face_config.json`.

## Isi folder

| File | Keterangan |
|---|---|
| `visura_face.tflite` | MobileFaceNet. Input `[1,112,112,3]` float32 RGB, output `[1,192]` |
| `face_detection_yunet_2023mar.onnx` | Detektor wajah YuNet (dipakai saat eksperimen) |
| `visura_face_config.json` | Semua parameter + hasil uji |
| `test_vectors/` | Contoh gambar + angka yang harus keluar |

## Alur (harus sama persis dengan eksperimen)

1. **Gambar kamera**: putar sampai tegak dan **jangan dicerminkan** (preview kamera depan biasanya dicerminkan, data gambarnya tidak). Enroll dan scan harus diperlakukan sama.
2. **Perkecil foto** bila sisi terpanjangnya > 640 px: skala = 640 / sisi terpanjang, ukuran baru = `round(lebar * skala) x round(tinggi * skala)`, interpolasi rata-rata/area (fungsi `perkecil` di bawah). YuNet gagal pada wajah yang memenuhi foto, seperti di kiosk. **Langkah 3-4 dilakukan pada foto yang sudah diperkecil.**
3. **Deteksi wajah + 5 titik** dengan urutan: mata kanan, mata kiri, ujung hidung, sudut mulut kanan, sudut mulut kiri (*kanan = kanan orangnya = sisi kiri gambar*). Abaikan wajah dengan skor < 0.7. Bila ada > 1 wajah, ambil yang terbesar.
   - Eksperimen memakai **YuNet** (`face_detection_yunet_2023mar.onnx`). Paket OpenCV untuk Flutter (mis. `opencv_dart`) umumnya menyediakan `FaceDetectorYN`; cek dokumentasi versinya.
   - Detektor lain (mis. Google ML Kit) memberi titik yang definisinya sedikit berbeda (mis. *pangkal* hidung, bukan ujung hidung). Bila dipakai, **threshold harus diuji ulang**.
4. **Alignment** ke 112x112 (pada foto yang sudah diperkecil) dengan transformasi similarity least-squares (fungsi `similarityTransform` di bawah), interpolasi bilinear, tepi diperpanjang.
5. **Preprocessing**: RGB, setiap kanal `(piksel - 128) / 128`.
6. **Model** -> 192 angka -> **normalisasi L2**.
7. **Enroll**: rata-rata embedding 1-3 foto, lalu normalisasi L2 -> simpan sebagai template mahasiswa.
8. **Scan**: hitung cosine (dot product) ke **semua** template, ambil yang tertinggi.
   **Terima bila skor >= 0.609**, sebagai mahasiswa dengan skor tertinggi. Selain itu **tolak**.
9. **Batasi percobaan ulang.** Target "orang asing lolos <= 1%" berlaku **per scan**; bila boleh mencoba 2 kali, peluang lolos per kunjungan kira-kira 2x lipat.

Threshold 0.609 dipilih untuk +-1,000 mahasiswa terdaftar. Bila jumlahnya jauh lebih besar, peluang orang asing lolos ikut naik; jalankan ulang notebook 04 dengan `N_MAHASISWA` yang baru.

## Contoh kode Dart

Contoh ini menggunakan paket `tflite_flutter` dan `image` (v4). **Belum diuji di perangkat**: pastikan hasilnya cocok dengan `test_vectors/`.

```dart
import 'dart:math';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

const double threshold = 0.609;
const List<List<double>> template5 = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

/// Matriks 2x3 [a, -b, tx, b, a, ty]: least-squares similarity dari 5 titik wajah ke template5.
List<double> similarityTransform(List<List<double>> src) {
  double msx = 0, msy = 0, mdx = 0, mdy = 0;
  for (var i = 0; i < 5; i++) {
    msx += src[i][0]; msy += src[i][1];
    mdx += template5[i][0]; mdy += template5[i][1];
  }
  msx /= 5; msy /= 5; mdx /= 5; mdy /= 5;
  double num1 = 0, num2 = 0, den = 0;
  for (var i = 0; i < 5; i++) {
    final sx = src[i][0] - msx, sy = src[i][1] - msy;
    final dx = template5[i][0] - mdx, dy = template5[i][1] - mdy;
    num1 += sx * dx + sy * dy;
    num2 += sx * dy - sy * dx;
    den += sx * sx + sy * sy;
  }
  final a = num1 / den, b = num2 / den;
  final tx = mdx - (a * msx - b * msy);
  final ty = mdy - (b * msx + a * msy);
  return [a, -b, tx, b, a, ty];
}

/// Langkah 2: perkecil foto agar sisi terpanjang <= 640 px (seperti cv2.INTER_AREA).
/// Deteksi YuNet dan warpFace dijalankan pada HASIL fungsi ini.
img.Image perkecil(img.Image foto, {int sisiMaks = 640}) {
  final sisi = max(foto.width, foto.height);
  if (sisi <= sisiMaks) return foto;
  final s = sisiMaks / sisi;
  return img.copyResize(foto,
      width: (foto.width * s).round(),
      height: (foto.height * s).round(),
      interpolation: img.Interpolation.average);
}

/// Potong wajah 112x112 seperti cv2.warpAffine (bilinear, tepi diperpanjang).
img.Image warpFace(img.Image src, List<double> m) {
  final out = img.Image(width: 112, height: 112);
  final a = m[0], b = m[3], tx = m[2], ty = m[5];
  final det = a * a + b * b;
  int cx(int v) => v.clamp(0, src.width - 1);
  int cy(int v) => v.clamp(0, src.height - 1);
  for (var y = 0; y < 112; y++) {
    for (var x = 0; x < 112; x++) {
      // posisi di gambar asli = invers transformasi
      final u = x - tx, v = y - ty;
      final sx = (a * u + b * v) / det, sy = (-b * u + a * v) / det;
      final x0 = sx.floor(), y0 = sy.floor();
      final fx = sx - x0, fy = sy - y0;
      final p00 = src.getPixel(cx(x0), cy(y0)), p10 = src.getPixel(cx(x0 + 1), cy(y0));
      final p01 = src.getPixel(cx(x0), cy(y0 + 1)), p11 = src.getPixel(cx(x0 + 1), cy(y0 + 1));
      int mix(num c00, num c10, num c01, num c11) =>
          ((c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy).round();
      out.setPixelRgb(x, y, mix(p00.r, p10.r, p01.r, p11.r),
          mix(p00.g, p10.g, p01.g, p11.g), mix(p00.b, p10.b, p01.b, p11.b));
    }
  }
  return out;
}

List<double> l2normalize(List<double> v) {
  final n = sqrt(v.fold<double>(0, (s, x) => s + x * x));
  return v.map((x) => x / (n + 1e-10)).toList();
}

/// Wajah 112x112 (hasil warpFace) -> embedding 192 angka, sudah dinormalisasi L2.
List<double> embed(Interpreter interpreter, img.Image face) {
  final input = [
    List.generate(112, (y) => List.generate(112, (x) {
      final p = face.getPixel(x, y);
      return [(p.r - 128) / 128, (p.g - 128) / 128, (p.b - 128) / 128];
    })),
  ];
  final output = [List<double>.filled(192, 0)];
  interpreter.run(input, output);
  return l2normalize(output[0]);
}

double cosine(List<double> a, List<double> b) {
  var s = 0.0;
  for (var i = 0; i < a.length; i++) {
    s += a[i] * b[i];
  }
  return s;
}

/// Template enroll: rata-rata embedding 1-3 foto, lalu L2.
List<double> makeTemplate(List<List<double>> embeddings) {
  final t = List<double>.filled(192, 0);
  for (final e in embeddings) {
    for (var i = 0; i < 192; i++) {
      t[i] += e[i] / embeddings.length;
    }
  }
  return l2normalize(t);
}

/// Kembalikan id mahasiswa bila diterima, atau null bila ditolak.
String? identify(List<double> e, Map<String, List<double>> templates) {
  String? best;
  var bestScore = -1.0;
  templates.forEach((id, t) {
    final s = cosine(e, t);
    if (s > bestScore) {
      bestScore = s;
      best = id;
    }
  });
  return bestScore >= threshold ? best : null;
}
```

## Cara memakai `test_vectors/`

`test_vectors.json` berisi, untuk setiap gambar contoh:

1. `original` + `landmarks_5` -> hitung `similarityTransform` -> bandingkan dengan `matriks_alignment` (selisih <= 0.001). Titik dan matriks memakai koordinat foto yang sudah diperkecil.
2. `aligned` (PNG 112x112) -> `embed` -> bandingkan dengan `embedding` (cosine >= 0.9999).
3. `original` -> `perkecil` -> deteksi YuNet -> `warpFace` -> `embed` -> cosine dengan `embedding` >= 0.99 (interpolasi boleh sedikit berbeda). Contoh `BESAR_*.png` (1000x1000, peran `uji_besar`) WAJIB lolos: `perkecil` harus menghasilkan `ukuran_diperkecil` dan wajahnya harus terdeteksi.
4. `template` + `uji_pencocokan` -> `cosine` dan `identify` harus memberi `skor` dan `keputusan` yang sama.

Bila semua lolos, implementasi Flutter sama dengan eksperimen dan threshold 0.609 boleh dipakai.

## Hasil uji (dataset LFW, kelompok uji notebook 04)

| Ukuran | Nilai |
|---|---|
| Orang asing lolos per scan (1,000 mahasiswa, perkiraan) | 1.07% |
| Mahasiswa diterima sebagai dirinya | 90.07% |
| Mahasiswa dikenali sebagai orang lain | 0.20% |
| Mahasiswa ditolak (1x scan) | 9.73% |
| Mahasiswa ditolak (maks. 2x scan) | 4.35% |

Angka ini dari foto selebriti (LFW). Uji ulang dengan foto sukarelawan dari kamera kiosk sebelum dipakai sungguhan.
