"""A2: Channel impulse response / power delay profile (PDP) via IDFT.

Uses an empty-room H.npz capture (ratio_vf_20261218_233039_H.npz, 1473 bursts),
takes the strongest beam by PSS-based SNR (beam 3, SNR=3.78 dB; also computes
beam 0, highest raw power, SNR=1.72 dB, for reference), and computes the
burst-averaged power delay profile via IDFT.

Outputs (inside ek/):
  - a2_idft_pdp.csv
  - fig_a2_idft_pdp.pdf / .png
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = os.environ.get("PLUTO_DATA", ".")
OUT_DIR = "."
INPUT_FILE = "ratio_vf_20261218_233039_H.npz"

C_LIGHT = 299792458.0   # m/s
DF_SCS = 30e3           # n78 SSB subcarrier spacing (Hz)
FS = 3.84e6             # ADALM-Pluto sample rate (Hz)
NFFT = 128
N_SC = 127
KIDX = np.arange(N_SC) - 64   # matches teslim/beam_ratio.py

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
W1 = 3.4


def compute_pdp(Hb, n_idft=128, window=None):
    """Return burst-averaged normalized PDP (linear) placed on n_idft grid."""
    if window is not None:
        w = window(N_SC)
        H_use = Hb * w[None, :]
    else:
        H_use = Hb
    if n_idft == N_SC:
        h = np.fft.ifft(H_use, n=N_SC, axis=1)
    else:
        grid = np.zeros((len(Hb), n_idft), dtype=np.complex128)
        grid[:, KIDX % n_idft] = H_use
        h = np.fft.ifft(grid, n=n_idft, axis=1)
    return np.mean(np.abs(h) ** 2, axis=0)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, INPUT_FILE)
    d = np.load(path)
    H = d["H"].astype(np.complex128)
    nid2 = int(d["nid2"]) if "nid2" in d else -1
    bursts = len(H)

    pw = np.mean(np.abs(H) ** 2, axis=(0, 2))
    dif = np.mean(np.abs(np.diff(H, axis=2)) ** 2, axis=(0, 2)) / 2.0
    snr = 10.0 * np.log10(pw / dif)
    beam_snr = int(np.argmax(snr))
    beam_pw = int(np.argmax(pw))

    # Resolution calculations
    b_pss = N_SC * DF_SCS              # 3.81 MHz
    dt_pss_ns = 1.0 / b_pss * 1e9      # 262.47 ns
    dd_pss_m = C_LIGHT / b_pss         # 78.69 m
    dt_fs_ns = 1.0 / FS * 1e9          # 260.42 ns
    dd_fs_m = C_LIGHT / FS             # 78.07 m
    t_unamb_us = 1.0 / DF_SCS * 1e6    # 33.33 us
    d_unamb_m = C_LIGHT / DF_SCS       # 9993.1 m

    print(f"File: {INPUT_FILE}, NID2={nid2}, bursts={bursts}")
    print(f"Strongest beam by SNR: {beam_snr} (SNR={snr[beam_snr]:.2f} dB, power={10*np.log10(pw[beam_snr]):.2f} dB)")
    print(f"Strongest beam by power: {beam_pw} (SNR={snr[beam_pw]:.2f} dB, power={10*np.log10(pw[beam_pw]):.2f} dB)")
    print(f"PSS bandwidth: {b_pss/1e6:.2f} MHz (127 x 30 kHz)")
    print(f"Delay resolution (1/B_PSS): {dt_pss_ns:.2f} ns -> path difference {dd_pss_m:.2f} m")
    print(f"Sample spacing (1/fs, 3.84 MS/s): {dt_fs_ns:.2f} ns -> path difference {dd_fs_m:.2f} m")
    print(f"Unambiguous delay span (1/df): {t_unamb_us:.2f} us -> {d_unamb_m:.1f} m (~10 km)")

    # Primary beam (highest SNR)
    pdp_127 = compute_pdp(H[:, beam_snr, :], n_idft=127)
    pdp_128 = compute_pdp(H[:, beam_snr, :], n_idft=128)
    pdp_128_hann = compute_pdp(H[:, beam_snr, :], n_idft=128, window=np.hanning)
    pdp_1024 = compute_pdp(H[:, beam_snr, :], n_idft=1024)
    pdp_1024_hann = compute_pdp(H[:, beam_snr, :], n_idft=1024, window=np.hanning)

    # Reference beam (highest raw power)
    pdp_pw_128 = compute_pdp(H[:, beam_pw, :], n_idft=128)
    pdp_pw_128_hann = compute_pdp(H[:, beam_pw, :], n_idft=128, window=np.hanning)

    # Raw peak index (expected at +2 because beam_ratio.py slices 2 samples inside CP)
    pk_128 = int(np.argmax(pdp_128))
    pk_pw = int(np.argmax(pdp_pw_128))
    pk_127 = int(np.argmax(pdp_127))
    print(f"Raw peak bin: beam {beam_snr} -> {pk_128} (128-pt), {pk_127} (127-pt); beam {beam_pw} -> {pk_pw} (128-pt)")

    # Shift to relative delay centered at peak (tau = 0)
    idx_128 = np.arange(NFFT)
    rel_128 = np.where(idx_128 >= NFFT // 2, idx_128 - NFFT, idx_128)
    # Shift relative to raw peak pk_128 (mod NFFT)
    rel_tap = ((idx_128 - pk_128 + NFFT // 2) % NFFT) - NFFT // 2
    order = np.argsort(rel_tap)
    rel_tap_s = rel_tap[order]
    tau_ns = rel_tap_s * dt_fs_ns
    dist_m = tau_ns * 1e-9 * C_LIGHT

    pdp_128_db = 10.0 * np.log10(pdp_128[order] / pdp_128.max() + 1e-20)
    pdp_128_h_db = 10.0 * np.log10(pdp_128_hann[order] / pdp_128_hann.max() + 1e-20)
    pdp_pw_db = 10.0 * np.log10(pdp_pw_128[order] / pdp_pw_128.max() + 1e-20)
    pdp_pw_h_db = 10.0 * np.log10(pdp_pw_128_hann[order] / pdp_pw_128_hann.max() + 1e-20)

    # Noise floor over |tau| > 4 us
    far_mask = np.abs(tau_ns) > 4000.0
    nf_snr_db = float(10.0 * np.log10(np.median(pdp_128[order][far_mask]) / pdp_128.max()))
    nf_pw_db = float(10.0 * np.log10(np.median(pdp_pw_128[order][far_mask]) / pdp_pw_128.max()))
    nf_snr_hann_db = float(10.0 * np.log10(np.median(pdp_128_hann[order][far_mask]) / pdp_128_hann.max()))
    print(f"Peak-to-noise-floor (|tau| > 4 us): beam {beam_snr} rect={-nf_snr_db:.2f} dB, hann={-nf_snr_hann_db:.2f} dB; beam {beam_pw} rect={-nf_pw_db:.2f} dB")

    # Top taps around peak
    print(f"\nBeam {beam_snr} (max SNR) taps around peak:")
    for t_i, tn, dm, db_r, db_h in zip(rel_tap_s, tau_ns, dist_m, pdp_128_db, pdp_128_h_db):
        if -3 <= t_i <= 6:
            print(f"  tap {t_i:+2d} (tau={tn:+7.1f} ns, d={dm:+6.1f} m): rect={db_r:+6.2f} dB, hann={db_h:+6.2f} dB")

    # Zero-padded 1024-pt grid (8x interpolation) shifted so pk_128 is at tau=0
    n_zp = 1024
    # In 1024-pt grid using KIDX % 1024, sample k corresponds to delay k / (1024 * 30 kHz)
    dt_zp_us = 1.0 / (n_zp * DF_SCS) * 1e6
    # Align to actual raw peak position on 1024 grid
    pk_zp = int(np.argmax(pdp_1024))
    idx_zp = np.arange(n_zp)
    rel_zp = ((idx_zp - pk_zp + n_zp // 2) % n_zp) - n_zp // 2
    ord_zp = np.argsort(rel_zp)
    tau_zp_us = rel_zp[ord_zp] * dt_zp_us
    pdp_zp_db = 10.0 * np.log10(pdp_1024[ord_zp] / pdp_1024.max() + 1e-20)
    pdp_zp_h_db = 10.0 * np.log10(pdp_1024_hann[ord_zp] / pdp_1024_hann.max() + 1e-20)

    # Save CSV
    csv_path = os.path.join(OUT_DIR, "a2_idft_pdp.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "rel_tap", "raw_bin_128", "rel_delay_ns", "excess_path_m",
            f"b{beam_snr}_rect_dB", f"b{beam_snr}_hann_dB",
            f"b{beam_pw}_rect_dB", f"b{beam_pw}_hann_dB",
        ])
        for t_i, raw_b, tn, dm, r3, h3, r0, h0 in zip(
            rel_tap_s, idx_128[order], tau_ns, dist_m, pdp_128_db, pdp_128_h_db, pdp_pw_db, pdp_pw_h_db
        ):
            w.writerow([int(t_i), int(raw_b), f"{tn:.2f}", f"{dm:.2f}", f"{r3:.3f}", f"{h3:.3f}", f"{r0:.3f}", f"{h0:.3f}"])

    # Figure: IEEE single-column (3.4 x 2.2 in)
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    tau_us = tau_ns / 1e3
    zoom = (tau_zp_us >= -1.5) & (tau_zp_us <= 4.5)
    zoom_t = (tau_us >= -1.5) & (tau_us <= 4.5)

    # 8x zero-padded envelope (rect)
    ax.plot(tau_zp_us[zoom], pdp_zp_db[zoom], color="C0", lw=0.85, alpha=0.85, label="IDFT (8x zero-pad)")
    # Discrete 128-pt IDFT taps
    ax.vlines(tau_us[zoom_t], -26, pdp_128_db[zoom_t], color="C1", lw=0.8, alpha=0.7)
    ax.plot(tau_us[zoom_t], pdp_128_db[zoom_t], "o", color="C1", ms=3.2, mec="k", mew=0.35, label="128-pt IDFT taps")
    # Noise floor
    ax.axhline(nf_snr_db, color="0.35", ls="--", lw=0.7, label=f"Noise floor ({nf_snr_db:.1f} dB)")

    ax.set_xlim(-1.5, 4.5)
    ax.set_ylim(-26, 2.2)
    ax.set_xlabel(r"Relative delay $\tau$ ($\mu$s)")
    ax.set_ylabel("Normalized PDP (dB)")
    ax.grid(ls=":", lw=0.4, alpha=0.6)

    # Secondary top axis: excess path length (m)
    def us_to_m(x):
        return x * 1e-6 * C_LIGHT

    def m_to_us(x):
        return x / C_LIGHT * 1e6

    secax = ax.secondary_xaxis("top", functions=(us_to_m, m_to_us))
    secax.set_xlabel("Excess path length (m)", fontsize=7.5)
    secax.tick_params(labelsize=7)

    # Concise resolution annotation
    ax.text(
        0.97, 0.56,
        f"$\\Delta\\tau = {dt_pss_ns:.0f}$ ns\n($\\Delta d \\approx {dd_pss_m:.0f}$ m)\nBeam {beam_snr} ({bursts} bursts)",
        transform=ax.transAxes,
        ha="right", va="center",
        fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", lw=0.5, alpha=0.9),
    )
    ax.legend(fontsize=6.0, loc="upper right", frameon=True)
    plt.tight_layout(pad=0.35)
    fig.savefig(os.path.join(OUT_DIR, "fig_a2_idft_pdp.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig_a2_idft_pdp.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved: a2_idft_pdp.csv, fig_a2_idft_pdp.pdf/.png")


if __name__ == "__main__":
    main()
