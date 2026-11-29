"""Fungsi hitung FAR, FRR, dan grafik evaluasi (dipakai di notebook 03-04).

Semua skor: makin BESAR makin mirip. Wajah DITERIMA bila skor >= threshold.

- FAR (False Accept Rate) : proporsi percobaan impostor yang (salah) diterima
- FRR (False Reject Rate) : proporsi percobaan genuine yang (salah) ditolak

Dua skenario:
1. Verifikasi 1:1  - "apakah wajah ini orang X?" (satu probe vs satu template)
2. Kiosk / open-set 1:N - wajah dicocokkan ke SEMUA template, ambil yang paling mirip.
   Genuine dianggap BERHASIL hanya bila orangnya benar DAN skornya >= threshold.
   Impostor dianggap LOLOS (false accept) bila skor tertingginya >= threshold.
   Fungsi `open_set_scores` mengubah skenario ini ke bentuk genuine/impostor biasa,
   sehingga semua fungsi FAR/FRR di bawah bisa dipakai juga.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- FAR / FRR
def far_frr(genuine, impostor, threshold: float) -> tuple[float, float]:
    """FAR & FRR pada satu threshold."""
    genuine, impostor = np.asarray(genuine), np.asarray(impostor)
    far = float(np.mean(impostor >= threshold)) if impostor.size else 0.0
    frr = float(np.mean(genuine < threshold)) if genuine.size else 0.0
    return far, frr


def sweep_thresholds(genuine, impostor, thresholds=None, n: int = 5001):
    """FAR & FRR untuk banyak threshold sekaligus. Kembalikan (thresholds, far, frr).

    Bila `thresholds` tidak diberikan, dipakai kuantil skor genuine dan impostor
    (resolusi tinggi di kedua ekor distribusi, termasuk FAR yang sangat kecil).
    """
    g = np.sort(np.asarray(genuine, np.float64).ravel())
    i = np.sort(np.asarray(impostor, np.float64).ravel())
    if thresholds is None:
        q = np.linspace(0, 1, n)
        parts = [np.quantile(x[np.isfinite(x)], q) for x in (g, i) if np.isfinite(x).any()]
        thresholds = np.unique(np.concatenate(parts))
    t = np.asarray(thresholds, np.float64)
    frr = np.searchsorted(g, t, side="left") / max(len(g), 1)
    far = 1.0 - np.searchsorted(i, t, side="left") / max(len(i), 1)
    return t, far, frr


def equal_error_rate(genuine, impostor) -> tuple[float, float]:
    """EER: titik di mana FAR = FRR. Kembalikan (EER, threshold)."""
    t, far, frr = sweep_thresholds(genuine, impostor)
    k = int(np.argmin(np.abs(far - frr)))
    return float((far[k] + frr[k]) / 2), float(t[k])


def frr_at_far(genuine, impostor, target_far: float) -> tuple[float, float]:
    """FRR pada threshold terkecil yang membuat FAR <= target. Kembalikan (FRR, threshold)."""
    imp = np.sort(np.asarray(impostor, np.float64).ravel())
    n = len(imp)
    k = int(np.floor(target_far * n))      # boleh ada maksimal k impostor yang lolos
    t = imp[n - k] if k > 0 else np.nextafter(imp[-1], np.inf)
    if k > 0:                              # skor kembar di batas: naikkan threshold sedikit
        while np.mean(imp >= t) > target_far:
            t = np.nextafter(t, np.inf)
    frr = float(np.mean(np.asarray(genuine) < t))
    return frr, float(t)


# ---------------------------------------------------------------- skenario
def verification_scores(S_probe: np.ndarray, true_idx: np.ndarray, S_imp: np.ndarray):
    """Verifikasi 1:1.

    genuine  = skor setiap probe terhadap template orangnya sendiri
    impostor = skor setiap foto impostor terhadap SETIAP template
    """
    genuine = S_probe[np.arange(len(true_idx)), true_idx]
    return genuine, S_imp.ravel()


def open_set_scores(S_probe: np.ndarray, true_idx: np.ndarray, S_imp: np.ndarray):
    """Kiosk 1:N (open-set).

    genuine  = skor tertinggi bila orang teratas BENAR; -inf bila salah orang
               (artinya selalu dihitung gagal, berapa pun threshold-nya)
    impostor = skor tertinggi setiap foto impostor terhadap semua template
    """
    top = S_probe.argmax(axis=1)
    genuine = np.where(top == true_idx, S_probe.max(axis=1), -np.inf)
    return genuine, S_imp.max(axis=1)


def rank1_accuracy(S_probe: np.ndarray, true_idx: np.ndarray) -> float:
    """Proporsi probe yang orang teratasnya benar (tanpa threshold)."""
    return float(np.mean(S_probe.argmax(axis=1) == true_idx))


def roc_auc(genuine, impostor) -> float:
    """Luas di bawah kurva ROC (1 = sempurna, 0.5 = tebakan acak)."""
    from sklearn.metrics import roc_auc_score
    g = np.asarray(genuine, np.float64).ravel()
    i = np.asarray(impostor, np.float64).ravel()
    g = np.where(np.isfinite(g), g, np.nanmin(np.r_[g[np.isfinite(g)], i]) - 1)
    y = np.r_[np.ones(len(g)), np.zeros(len(i))]
    return float(roc_auc_score(y, np.r_[g, i]))


# ---------------------------------------------------------------- grafik
def plot_score_distribution(genuine, impostor, threshold=None, ax=None, title=""):
    """Histogram skor genuine vs impostor (nilai -inf diabaikan)."""
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    g = np.asarray(genuine).ravel()
    i = np.asarray(impostor).ravel()
    g, i = g[np.isfinite(g)], i[np.isfinite(i)]
    bins = np.linspace(min(g.min(), i.min()), max(g.max(), i.max()), 60)
    ax.hist(i, bins=bins, alpha=0.6, label="impostor", density=True, color="tab:red")
    ax.hist(g, bins=bins, alpha=0.6, label="genuine", density=True, color="tab:green")
    if threshold is not None:
        ax.axvline(threshold, color="k", linestyle="--", label=f"threshold = {threshold:.3f}")
    ax.set_xlabel("skor kemiripan")
    ax.set_ylabel("densitas")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return ax


def plot_roc(genuine, impostor, ax=None, label=None):
    """Kurva ROC: FAR (sumbu x, skala log) vs TAR = 1 - FRR."""
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    _, far, frr = sweep_thresholds(genuine, impostor)
    ok = far > 0
    ax.plot(far[ok], 1 - frr[ok], label=label)
    ax.set_xscale("log")
    ax.set_xlabel("FAR (skala log)")
    ax.set_ylabel("TAR (1 - FRR)")
    ax.grid(True, which="both", alpha=0.3)
    if label:
        ax.legend(fontsize=8)
    return ax


def plot_det(genuine, impostor, ax=None, label=None):
    """Kurva DET: FAR vs FRR, keduanya skala log (makin ke kiri-bawah makin baik)."""
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    _, far, frr = sweep_thresholds(genuine, impostor)
    ok = (far > 0) & (frr > 0)
    ax.plot(far[ok], frr[ok], label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("FAR (skala log)")
    ax.set_ylabel("FRR (skala log)")
    ax.grid(True, which="both", alpha=0.3)
    if label:
        ax.legend(fontsize=8)
    return ax
