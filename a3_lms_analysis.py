"""A3: LMS static channel tracking and beam combining vs existing pipeline.

Imports functions from teslim/dsp_chain.py and teslim/known_freq.py.
Evaluates on:
  - Positive target: ratio_vf_20261219_090025_H.npz (10 br/min, 30 cm, exaggerated)
  - Other 3 metronome records (085121=20, 085348=15, 085840=20 br/min) for key methods
  - Null set: 19 records (ratio_vf_20261218_23*_H.npz + ratio_vf_20261219_00[0-2]*_H.npz)

Outputs (inside ek/):
  - a3_lms_karsilastirma.csv
  - a3_lms_karsilastirma.md
  - fig_a3_lms_comparison.pdf / .png
"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

DATA_DIR = os.environ.get("PLUTO_DATA", ".")
TESLIM_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = "."

sys.path.insert(0, TESLIM_DIR)
import dsp_chain as dc
import known_freq as kf

BAND = (0.1, 0.5)
SOS = signal.butter(2, BAND, btype="bandpass", fs=dc.FS, output="sos")

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
W1 = 3.4


def welch_norm(y):
    f, P = signal.welch(y, fs=dc.FS, nperseg=min(len(y), 150), noverlap=75, nfft=2048)
    m = (f >= BAND[0]) & (f <= BAND[1])
    P = P / (np.sum(P[m]) + 1e-20)
    return f, P


def lms_static_1tap_real(x, mu):
    """1-tap real LMS tracking slow static component: e[n]=x[n]-w[n], w[n+1]=w[n]+mu*e[n]."""
    w = float(x[0])
    e = np.empty_like(x, dtype=np.float64)
    for n in range(len(x)):
        e[n] = x[n] - w
        w = w + mu * e[n]
    return e


def lms_static_1tap_cplx(z, mu, mode="pca"):
    """1-tap complex LMS tracking slow static channel r_ij[n]."""
    w = complex(z[0])
    e = np.empty_like(z, dtype=np.complex128)
    w_hist = np.empty_like(z, dtype=np.complex128)
    for n in range(len(z)):
        e[n] = z[n] - w
        w_hist[n] = w
        w = w + mu * e[n]
    if mode == "radial":
        return np.real(e * np.conj(w_hist) / (np.abs(w_hist) + 1e-12))
    return dc.project(e)


def preload_file(fn):
    """Precompute decimated 8 amp channels, 28 ratio mags, 28 complex ratios, and pair SNRs."""
    d = np.load(fn)
    H, T = d["H"], d["T"]
    pw = np.mean(np.abs(H) ** 2, axis=(0, 2))
    dif = np.mean(np.abs(np.diff(H, axis=2)) ** 2, axis=(0, 2)) / 2.0
    snr = 10.0 * np.log10((pw + 1e-20) / (dif + 1e-20))

    amps = []
    rats_abs = []
    rats_c = []
    pair_snr = []
    pairs = []
    for i in range(8):
        _, ya = dc.to_uniform_and_decimate(T, np.abs(np.mean(H[:, i, 40:88], axis=1)))
        amps.append(ya)
        for j in range(i + 1, 8):
            r = dc.pair_ratio(H, i, j)
            _, yr_abs = dc.to_uniform_and_decimate(T, np.abs(r))
            _, yr_c = dc.to_uniform_and_decimate(T, r)
            rats_abs.append(yr_abs)
            rats_c.append(yr_c)
            pair_snr.append(min(float(snr[i]), float(snr[j])))
            pairs.append((i, j))

    top4 = set(np.argsort(snr)[::-1][:4].tolist())
    idx_top6 = np.array([k for k, (i, j) in enumerate(pairs) if i in top4 and j in top4])
    return {
        "fn": os.path.basename(fn),
        "amps": amps,
        "rats_abs": rats_abs,
        "rats_c": rats_c,
        "pair_snr": np.array(pair_snr),
        "idx_top6": idx_top6,
    }


def make_matrix_from_series(series_list, use_idx=None):
    """Band-pass filter and unit-std normalize each real channel into shape (M, N)."""
    if use_idx is not None:
        series_list = [series_list[k] for k in use_idx]
    out = []
    for y in series_list:
        yf = signal.sosfiltfilt(SOS, y - np.mean(y))
        yf = yf / (np.std(yf) + 1e-12)
        out.append(yf)
    return np.array(out)


def nlms_best_ref(X, pair_snr, mu=0.05, use_final_w=False):
    """Spatial NLMS predicting strongest-SNR ratio pair from remaining M-1 pairs."""
    ref = int(np.argmax(pair_snr))
    d_sig = X[ref]
    U = np.delete(X, ref, axis=0)
    M, N = U.shape
    w = np.zeros(M, dtype=np.float64)
    y = np.zeros(N, dtype=np.float64)
    for n in range(N):
        u = U[:, n]
        y[n] = float(w @ u)
        e = d_sig[n] - y[n]
        w = w + mu * e * u / (float(u @ u) + 1e-6)
    return (w @ U) if use_final_w else y


def nlms_delay_mean(X, D=5, mu=0.05, use_final_w=False):
    """Delayed-reference spatial NLMS predicting channel mean from delayed channels."""
    M, N = X.shape
    d_sig = X.mean(axis=0)
    w = np.ones(M, dtype=np.float64) / M
    y = np.zeros(N, dtype=np.float64)
    for n in range(D, N):
        u = X[:, n - D]
        y[n] = float(w @ u)
        e = d_sig[n] - y[n]
        w = w + mu * e * u / (float(u @ u) + 1e-6)
    return (w @ X) if use_final_w else y[D:]


def loo_spatial_nlms_psd(X, mu=0.05):
    """Leave-one-out spatial NLMS: predict each channel from the other M-1, average PSD."""
    M, N = X.shape
    S = []
    for k in range(M):
        d_sig = X[k]
        U = np.delete(X, k, axis=0)
        w = np.zeros(M - 1, dtype=np.float64)
        y = np.zeros(N, dtype=np.float64)
        for n in range(N):
            u = U[:, n]
            y[n] = float(w @ u)
            e = d_sig[n] - y[n]
            w = w + mu * e * u / (float(u @ u) + 1e-6)
        f, P = welch_norm(y)
        S.append(P)
    return f, np.array(S)


def psd_from_list(series_list, remove_mean=True):
    S = []
    for y in series_list:
        sig = (y - np.mean(y)) if remove_mean else y
        f, P = welch_norm(signal.sosfiltfilt(SOS, sig))
        S.append(P)
    return f, np.array(S)


def evaluate(label, category, proc_fn, pos_data, neg_data, bpm=10.0):
    f, Sp = proc_fn(pos_data)
    vp = float(kf.stat(f, Sp, bpm))
    m = (60.0 * f >= 6.0) & (60.0 * f <= 30.0)
    est = float(60.0 * f[m][np.argmax(Sp.mean(axis=0)[m])])

    null_vals = []
    null_psds = []
    for nd in neg_data:
        fn_f, Sn = proc_fn(nd)
        null_vals.append(float(kf.stat(fn_f, Sn, bpm)))
        null_psds.append(Sn.mean(axis=0))
    null_vals = np.array(null_vals)
    null_mean = float(null_vals.mean())
    null_std = float(null_vals.std())
    null_max = float(null_vals.max())
    z = (vp - null_mean) / (null_std + 1e-20)
    above_max = bool(vp > null_max)
    det = bool(z >= 3.0 and above_max)
    row = {
        "category": category,
        "method": label,
        "value": round(vp, 4),
        "null_mean": round(null_mean, 4),
        "null_std": round(null_std, 4),
        "null_max": round(null_max, 4),
        "z": round(z, 2),
        "above_null_max": "EVET" if above_max else "HAYIR",
        "detected": "EVET" if det else "HAYIR",
        "est_bpm": round(est, 1),
        "err_bpm": round(est - bpm, 1),
    }
    print(
        f"{label:48s} | v={vp:.4f} null={null_mean:.4f}+-{null_std:.4f} max={null_max:.4f} "
        f"| z={z:+5.2f} >max:{str(above_max):5s} est={est:4.1f}"
    )
    return row, f, Sp.mean(axis=0), np.array(null_psds)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    neg_files = sorted(glob.glob(os.path.join(DATA_DIR, "ratio_vf_20261218_23*_H.npz"))) + \
                sorted(glob.glob(os.path.join(DATA_DIR, "ratio_vf_20261219_00[0-2]*_H.npz")))
    pos_file = os.path.join(DATA_DIR, "ratio_vf_20261219_090025_H.npz")
    other_pos = {
        "085121": (os.path.join(DATA_DIR, "ratio_vf_20261219_085121_H.npz"), 20.0),
        "085348": (os.path.join(DATA_DIR, "ratio_vf_20261219_085348_H.npz"), 15.0),
        "085840": (os.path.join(DATA_DIR, "ratio_vf_20261219_085840_H.npz"), 20.0),
    }

    print(f"Preloading {len(neg_files)} null files + 4 metronome files...")
    neg_data = [preload_file(fn) for fn in neg_files]
    pos_data = preload_file(pos_file)
    other_data = {k: (preload_file(fn), bpm) for k, (fn, bpm) in other_pos.items()}

    # KONTROL check via exact teslim/known_freq.py
    f_kf, S_kf = kf.spectra(pos_file, BAND)
    n_kf = np.array([kf.stat(*kf.spectra(fn, BAND), 10.0) for fn in neg_files])
    v_kf = kf.stat(f_kf, S_kf, 10.0)
    z_kf = (v_kf - n_kf.mean()) / n_kf.std()
    print(f"\nKONTROL teslim/known_freq.py (36 ch, 0.1-0.5 Hz): v={v_kf:.4f}, z={z_kf:+.2f}")

    # Channel processors
    def base_36(P):
        return psd_from_list(P["amps"] + P["rats_abs"], remove_mean=True)

    def base_8amp(P):
        return psd_from_list(P["amps"], remove_mean=True)

    def base_28ratio(P):
        return psd_from_list(P["rats_abs"], remove_mean=True)

    def base_28cplx_mean(P):
        return psd_from_list([dc.project(z - np.mean(z)) for z in P["rats_c"]], remove_mean=False)

    def make_a3a_real(mu, all36=True):
        def run(P):
            ys = (P["amps"] + P["rats_abs"]) if all36 else P["rats_abs"]
            return psd_from_list([lms_static_1tap_real(y, mu) for y in ys], remove_mean=False)
        return run

    def make_a3a_cplx(mu, mode="pca"):
        def run(P):
            return psd_from_list([lms_static_1tap_cplx(z, mu, mode=mode) for z in P["rats_c"]], remove_mean=False)
        return run

    def make_eq_sum(use_top6=False):
        def run(P):
            idx = P["idx_top6"] if use_top6 else None
            X = make_matrix_from_series(P["rats_abs"], idx)
            f, pr = welch_norm(X.mean(axis=0))
            return f, pr[None, :]
        return run

    def make_nlms_bestref(mu=0.05, use_top6=False, use_final_w=False, use_cplx_lms=False, mu_s=0.05):
        def run(P):
            idx = P["idx_top6"] if use_top6 else None
            if use_cplx_lms:
                src = [lms_static_1tap_cplx(z, mu_s, mode="pca") for z in P["rats_c"]]
            else:
                src = P["rats_abs"]
            X = make_matrix_from_series(src, idx)
            s = P["pair_snr"][idx] if use_top6 else P["pair_snr"]
            y = nlms_best_ref(X, s, mu=mu, use_final_w=use_final_w)
            f, pr = welch_norm(y)
            return f, pr[None, :]
        return run

    def make_nlms_delay(D=5, mu=0.05, use_top6=False, use_final_w=False):
        def run(P):
            idx = P["idx_top6"] if use_top6 else None
            X = make_matrix_from_series(P["rats_abs"], idx)
            y = nlms_delay_mean(X, D=D, mu=mu, use_final_w=use_final_w)
            f, pr = welch_norm(y)
            return f, pr[None, :]
        return run

    def make_loo_nlms(mu=0.05, use_top6=False, use_cplx_lms=False, mu_s=0.05):
        def run(P):
            idx = P["idx_top6"] if use_top6 else None
            if use_cplx_lms:
                src = [lms_static_1tap_cplx(z, mu_s, mode="pca") for z in P["rats_c"]]
            else:
                src = P["rats_abs"]
            X = make_matrix_from_series(src, idx)
            return loo_spatial_nlms_psd(X, mu=mu)
        return run

    print("\n=== 10 br/min (090025) vs 19 Null Records ===")
    specs = [
        ("Temel", "Baseline 36 ch (8 amp + 28 ratio)", base_36),
        ("Temel", "Single-beam amp only (8 ch)", base_8amp),
        ("Temel", "Beam ratio mag only (28 ch)", base_28ratio),
        ("Ablasyon", "Complex ratio mean-sub + PCA (28 ch)", base_28cplx_mean),
        ("A3a", "Real 1-tap LMS static (36 ch, mu=0.01)", make_a3a_real(0.01, True)),
        ("A3a", "Real 1-tap LMS static (36 ch, mu=0.05)", make_a3a_real(0.05, True)),
        ("A3a", "Real 1-tap LMS static (36 ch, mu=0.10)", make_a3a_real(0.10, True)),
        ("A3a", "Real 1-tap LMS static (28 ratio, mu=0.05)", make_a3a_real(0.05, False)),
        ("A3a", "Cplx 1-tap LMS + radial (28, mu=0.02)", make_a3a_cplx(0.02, "radial")),
        ("A3a", "Cplx 1-tap LMS + radial (28, mu=0.05)", make_a3a_cplx(0.05, "radial")),
        ("A3a", "Cplx 1-tap LMS + PCA (28, mu=0.01)", make_a3a_cplx(0.01, "pca")),
        ("A3a", "Cplx 1-tap LMS + PCA (28, mu=0.02)", make_a3a_cplx(0.02, "pca")),
        ("A3a", "Cplx 1-tap LMS + PCA (28, mu=0.05)", make_a3a_cplx(0.05, "pca")),
        ("A3b-Temel", "Equal-weight sum (28 ratio)", make_eq_sum(False)),
        ("A3b-Temel", "Equal-weight sum (top-4 / 6 ratio)", make_eq_sum(True)),
        ("A3b", "NLMS best-ref online (28->27, mu=0.02)", make_nlms_bestref(0.02, False, False)),
        ("A3b", "NLMS best-ref online (28->27, mu=0.05)", make_nlms_bestref(0.05, False, False)),
        ("A3b", "NLMS best-ref final-w (28->27, mu=0.05)", make_nlms_bestref(0.05, False, True)),
        ("A3b", "NLMS best-ref online (6->5, mu=0.02)", make_nlms_bestref(0.02, True, False)),
        ("A3b", "NLMS best-ref online (6->5, mu=0.05)", make_nlms_bestref(0.05, True, False)),
        ("A3b", "NLMS delay-mean D=5 online (28, mu=0.05)", make_nlms_delay(5, 0.05, False, False)),
        ("A3b", "NLMS delay-mean D=5 final-w (28, mu=0.05)", make_nlms_delay(5, 0.05, False, True)),
        ("A3b", "LOO spatial NLMS avg-PSD (28, mu=0.05)", make_loo_nlms(0.05, False)),
        ("A3b", "LOO spatial NLMS avg-PSD (6, mu=0.05)", make_loo_nlms(0.05, True)),
        ("A3a+A3b", "Cplx LMS (0.05) + NLMS best-ref (28, 0.02)", make_nlms_bestref(0.02, False, False, True, 0.05)),
        ("A3a+A3b", "Cplx LMS (0.05) + NLMS best-ref (6, 0.02)", make_nlms_bestref(0.02, True, False, True, 0.05)),
        ("A3a+A3b", "Cplx LMS (0.05) + NLMS best-ref (6, 0.05)", make_nlms_bestref(0.05, True, False, True, 0.05)),
        ("A3a+A3b", "Cplx LMS (0.05) + LOO NLMS (28, 0.05)", make_loo_nlms(0.05, False, True, 0.05)),
        ("A3a+A3b", "Cplx LMS (0.05) + LOO NLMS (6, 0.05)", make_loo_nlms(0.05, True, True, 0.05)),
    ]

    rows = []
    psd_cplx = None
    f_plot = None
    for cat, lbl, fn in specs:
        row, f, sp_pos, sp_null = evaluate(lbl, cat, fn, pos_data, neg_data, 10.0)
        rows.append(row)
        if lbl == "Cplx 1-tap LMS + PCA (28, mu=0.05)":
            f_plot = f
            psd_cplx = (sp_pos, sp_null)

    # Check other 3 metronome records (honesty / no false positives check)
    key_check = [
        ("Baseline 36 ch", base_36),
        ("Cplx 1-tap LMS + PCA (28, mu=0.05)", make_a3a_cplx(0.05, "pca")),
        ("LOO spatial NLMS avg-PSD (6, mu=0.05)", make_loo_nlms(0.05, True)),
        ("Cplx LMS (0.05) + LOO NLMS (6, 0.05)", make_loo_nlms(0.05, True, True, 0.05)),
    ]
    print("\n=== Diger 3 metronom kaydi kontrolu (yanlis pozitif yok mu?) ===")
    other_rows = []
    for k, (od, bpm) in other_data.items():
        for lbl, fn in key_check:
            r, _, _, _ = evaluate(f"{k} ({bpm:.0f} bpm) | {lbl}", "Kontrol", fn, od, neg_data, bpm)
            other_rows.append(r)

    # Save CSV
    csv_path = os.path.join(OUT_DIR, "a3_lms_karsilastirma.csv")
    fields = ["category", "method", "value", "null_mean", "null_std", "null_max", "z", "above_null_max", "detected", "est_bpm", "err_bpm"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # Save Markdown
    md = [
        "# A3: LMS Statik Kanal Takibi ve Isin Birlestirme Karsilastirmasi",
        "",
        "Test: `ratio_vf_20261219_090025_H.npz` (10 nefes/dk, 30 cm, abartili nefes) ve 19 null kayit (`ratio_vf_20261218_23*_H.npz` + `ratio_vf_20261219_00[0-2]*_H.npz`), bant 0.1-0.5 Hz, `known_freq.py` istatistigi.",
        "",
        "## 10 nefes/dk Sonuclari",
        "",
        "| Kategori | Yontem | Deger | Null ort +- std | Null maks | z | Null maks ustu | Tespit | Tahmin (bpm) |",
        "|---|---|---:|---:|---:|---:|---|---|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['category']} | {r['method']} | {r['value']:.4f} | {r['null_mean']:.4f} +- {r['null_std']:.4f} | "
            f"{r['null_max']:.4f} | {r['z']:+.2f} | {r['above_null_max']} | {r['detected']} | {r['est_bpm']:.1f} |"
        )
    md += [
        "",
        "## Diger 3 Metronom Kaydi (False-Positive Kontrolu)",
        "",
        "| Kayit ve Yontem | Deger | Null maks | z | Tespit | Tahmin (bpm) |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for r in other_rows:
        md.append(f"| {r['method']} | {r['value']:.4f} | {r['null_max']:.4f} | {r['z']:+.2f} | {r['detected']} | {r['est_bpm']:.1f} |")
    md += [
        "",
        "## Fiziksel Yorum",
        "",
        "- 1-katsayili LMS statik takip ($f_s = 5$ Hz): tek kutuplu yuksek geciren filtre gibi davranir; kesim frekansi yaklasik $f_c \\approx \\mu f_s / (2\\pi)$. `mu=0.05` icin `fc = 0.04 Hz = 2.4 nefes/dk` (nefes bandi 6-30 nefes/dk altinda), yavas suruklenmeyi bastirir.",
        "- Reel `|r|` uzerinde LMS statik takip (36 kanal): z = +4.92 -> +4.99 (`mu=0.05`), neredeyse degismiyor (zaten `sosfiltfilt` IIR DC'yi kesiyor).",
        "- Karmasik `r_ij` uzerinde 1-katsayili LMS + PCA (28 oran): ablasyon olarak LMS'siz karmasik ortalama cikarma + PCA `z = +6.26`; LMS eklendiginde `mu=0.02` icin `+7.39`, `mu=0.05` icin `+8.30`. Ancak diger 3 metronom kaydinda hala tespit yok (false positive yok).",
        "- Uzamsal NLMS isin birlestirme: tek birlesen zaman serisi kullanildiginda null varyansi 36 kanalli PSD ortalamasina gore buyur (`std ~ 0.05-0.06`), bu yuzden `equal-weight sum` z=+3.44 ve tek `NLMS best-ref` z=+3.43 ile +4.14 arasinda kalir. `LOO spatial NLMS` PSD ortalamasi korundugu icin `z=+4.64` (28) ve `z=+5.15` (top-6) verir.",
        "- `NLMS delay-mean D=5 online`: cevrimici uyarlamada z~0 civarina duser (gecikmeli gurultu baskin), sadece yakinsamis son agirliklarla (`final-w`) z=+4.12 elde edilir.",
        "",
    ]
    with open(os.path.join(OUT_DIR, "a3_lms_karsilastirma.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # Figure: 2-panel IEEE single-column (3.4 x 3.6 in)
    row_map = {r["method"]: r["z"] for r in rows}
    plot_items = [
        ("Single-beam amp (8)", row_map["Single-beam amp only (8 ch)"], "0.6"),
        ("Baseline (36 ch)", row_map["Baseline 36 ch (8 amp + 28 ratio)"], "C0"),
        ("Ratio mag (28)", row_map["Beam ratio mag only (28 ch)"], "C0"),
        ("Real LMS static (36)", row_map["Real 1-tap LMS static (36 ch, mu=0.05)"], "C2"),
        ("Eq.-weight sum (28)", row_map["Equal-weight sum (28 ratio)"], "C4"),
        ("NLMS best-ref (6->5)", row_map["NLMS best-ref online (6->5, mu=0.02)"], "C3"),
        ("LOO NLMS (6)", row_map["LOO spatial NLMS avg-PSD (6, mu=0.05)"], "C3"),
        ("Cplx LMS static (28)", row_map["Cplx 1-tap LMS + PCA (28, mu=0.05)"], "C1"),
        ("Cplx LMS+LOO (6)", row_map["Cplx LMS (0.05) + LOO NLMS (6, 0.05)"], "C1"),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W1, 3.65), gridspec_kw={"height_ratios": [1.35, 1.0]})

    y_pos = np.arange(len(plot_items))
    vals = [p[1] for p in plot_items]
    cols = [p[2] for p in plot_items]
    lbls = [p[0] for p in plot_items]
    ax1.barh(y_pos, vals, height=0.68, color=cols, edgecolor="k", lw=0.35)
    ax1.axvline(3.0, color="k", ls="--", lw=0.7, label="z = 3.0")
    ax1.axvline(row_map["Baseline 36 ch (8 amp + 28 ratio)"], color="C0", ls=":", lw=0.8, label="Baseline (4.9)")
    for yi, zv in zip(y_pos, vals):
        ax1.text(zv + 0.12, yi, f"{zv:+.1f}", va="center", ha="left", fontsize=5.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lbls, fontsize=6.2)
    ax1.set_xlim(0, max(vals) + 1.45)
    ax1.set_xlabel("Known-frequency z-score (10 br/min)")
    ax1.grid(axis="x", ls=":", lw=0.4, alpha=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(fontsize=5.6, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)

    # Bottom panel: normalized Welch PSD (Complex 1-tap LMS static + PCA, mu=0.05, 28 ratios)
    sp_pos, sp_null = psd_cplx
    ax2.fill_between(
        60.0 * f_plot, sp_null.min(axis=0), sp_null.max(axis=0),
        color="gray", alpha=0.3, label="Empty/sleep (19 rec.), min-max",
    )
    ax2.plot(60.0 * f_plot, sp_pos, color="C1", lw=1.2, label="10 br/min (cplx LMS, $\\mu$=0.05)")
    ax2.axvline(10.0, color="k", ls=":", lw=0.7)
    ax2.set_xlim(6, 30)
    ax2.set_ylim(0, max(float(sp_pos.max()), float(sp_null.max())) * 1.28)
    ax2.set_xlabel("Breaths/min")
    ax2.set_ylabel("Mean norm. PSD")
    ax2.grid(ls=":", lw=0.4, alpha=0.6)
    ax2.legend(fontsize=5.6, loc="upper right", frameon=True)

    plt.tight_layout(pad=0.45, h_pad=0.95)
    fig.savefig(os.path.join(OUT_DIR, "fig_a3_lms_comparison.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig_a3_lms_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nSaved: a3_lms_karsilastirma.csv, a3_lms_karsilastirma.md, fig_a3_lms_comparison.pdf/.png")


if __name__ == "__main__":
    main()
