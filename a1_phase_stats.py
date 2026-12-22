"""A1: Cross-location phase cancellation statistics (single beam vs beam ratio).

Imports pair_ratio and NBEAM from teslim/dsp_chain.py and replicates the exact
circular std and top-4 SNR beam selection of teslim/phase_stats.py.
Outputs (inside ek/):
  - a1_faz_detay.csv
  - a1_faz_ozet.csv
  - a1_faz_ozet.md
  - fig_a1_phase_locations.pdf / .png
"""
import csv
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = os.environ.get("PLUTO_DATA", ".")
TESLIM_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = "."

sys.path.insert(0, TESLIM_DIR)
from dsp_chain import NBEAM, pair_ratio

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
W1 = 3.4

GROUPS = [
    ("Beykoz Kavacik (kafe)", "2026-11-09", "TT", "ratio_tt_20261109_*_H.npz", "Beykoz\nTT\n9 Nov"),
    ("Beykoz Kavacik (kafe)", "2026-11-09", "VF", "ratio_vf_20261109_*_H.npz", "Beykoz\nVF\n9 Nov"),
    ("Sisli Fulya (kafe)", "2026-11-20", "TT", "ratio_tt_20261120_*_H.npz", "Şişli\nTT\n20 Nov"),
    ("Sisli Fulya (kafe)", "2026-11-20", "VF", "ratio_vf_20261120_*_H.npz", "Şişli\nVF\n20 Nov"),
    ("Maltepe (Yurt odasi, bos oda)", "2026-12-18", "VF", "ratio_vf_20261218_23*_H.npz", "Room A\nVF\n18 Dec"),
    ("Maltepe (Yurt odasi, bos oda)", "2026-12-18", "TT", "ratio_tt_20261218_23*_H.npz", "Room A\nTT\n18 Dec"),
]


def cstd(ph):
    r_mag = np.abs(np.mean(np.exp(1j * ph)))
    return float(np.sqrt(-2.0 * np.log(max(r_mag, 1e-12))))


def find_cfo_from_txt(h_name):
    """Search root .txt logs for CFO and max ADC peak corresponding to h_name."""
    for txt in glob.glob(os.path.join(DATA_DIR, "*.txt")):
        try:
            raw = open(txt, "rb").read()
            text = raw.decode("utf-16") if raw[:2] == b"\xff\xfe" else raw.decode("utf-8", "replace")
        except OSError:
            continue
        if h_name in text:
            m_cfo = re.search(r"CFO=([-\d.]+)\s*kHz", text)
            m_pk = re.search(r"max genlik (\d+)", text)
            return (
                os.path.basename(txt),
                float(m_cfo.group(1)) if m_cfo else None,
                int(m_pk.group(1)) if m_pk else None,
            )
    return None, None, None


def analyze_file(path):
    d = np.load(path)
    H = d["H"]
    T = d["T"]
    nid2 = int(d["nid2"]) if "nid2" in d else -1
    bursts = int(len(H))
    dur = float(T[-1] - T[0]) if len(T) > 1 else 0.0
    pw = np.mean(np.abs(H) ** 2, axis=(0, 2))
    dif = np.mean(np.abs(np.diff(H, axis=2)) ** 2, axis=(0, 2)) / 2.0
    snr = 10.0 * np.log10((pw + 1e-20) / (dif + 1e-20))
    top = np.argsort(snr)[::-1][:NBEAM]
    h = np.mean(H[:, top[0], 61:68], axis=1)
    s1 = cstd(np.angle(h))
    rs = [cstd(np.angle(pair_ratio(H, a, b))) for ii, a in enumerate(top) for b in top[ii + 1 :]]
    med = float(np.median(rs))
    rmin = float(np.min(rs))
    rmax = float(np.max(rs))
    gain = float(s1 / med) if med > 1e-12 else 0.0
    nan_count = int(np.isnan(H).sum() + np.isinf(H).sum())

    # Quality classification
    base = os.path.basename(path)
    txt_name, cfo_khz, peak_adc = find_cfo_from_txt(base)
    if nan_count > 0 or bursts < 50:
        status = "BOZUK"
        note = f"Kullanilamaz ({bursts} burst, sure={dur:.1f}s, NID2={nid2}, maxSNR={snr.max():.1f} dB)"
    elif snr.max() < 1.0:
        status = "COK ZAYIF"
        note = f"Gurultu baskin (maxSNR={snr.max():.1f} dB, top-4<= {snr[top[0]]:.1f} dB)"
    elif snr.max() < 2.0:
        status = "ZAYIF"
        note = f"Dusuk SNR (maxSNR={snr.max():.1f} dB)"
    elif base in ("ratio_vf_20261218_233039_H.npz", "ratio_vf_20261218_233235_H.npz"):
        status = "ISINMA KAYMASI"
        note = f"Pluto isinma CFO kaymasi ({cfo_khz:.1f} kHz); yuksek oran std" if cfo_khz is not None else "Yuksek oran std (CFO kaymasi)"
    else:
        status = "OK"
        note = ""

    return {
        "file": base,
        "txt_log": txt_name or "",
        "nid2": nid2,
        "bursts": bursts,
        "dur_s": round(dur, 1),
        "cfo_khz": "" if cfo_khz is None else round(cfo_khz, 3),
        "peak_adc": "" if peak_adc is None else peak_adc,
        "max_snr_db": round(float(snr.max()), 2),
        "top4_snr_db": "/".join(f"{snr[k]:.1f}" for k in top),
        "single_std_rad": round(s1, 3),
        "ratio_min_rad": round(rmin, 3),
        "ratio_med_rad": round(med, 3),
        "ratio_max_rad": round(rmax, 3),
        "gain_x": round(gain, 2),
        "status": status,
        "note": note,
        "_s1": s1,
        "_med": med,
        "_min": rmin,
        "_max": rmax,
        "_gain": gain,
        "_max_snr": float(snr.max()),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    detail_rows = []
    summary_rows = []

    # Check raw-only 14:xx TT files on 9 Nov (without touching them)
    raw_tt_1109 = sorted(glob.glob(os.path.join(DATA_DIR, "ratio_tt_20261109_*.npy")))
    raw_tt_1109 = [os.path.basename(p) for p in raw_tt_1109 if not p.endswith("_t.npy")]
    h_tt_1109 = {os.path.basename(p).replace("_H.npz", ".npy") for p in glob.glob(os.path.join(DATA_DIR, "ratio_tt_20261109_*_H.npz"))}
    missing_h_tt_1109 = [r for r in raw_tt_1109 if r not in h_tt_1109]
    print("9 Nov TT .npy files without _H.npz:", missing_h_tt_1109)

    for loc, date, op, pat, short_lbl in GROUPS:
        files = sorted(glob.glob(os.path.join(DATA_DIR, pat)))
        rows = []
        for fn in files:
            r = analyze_file(fn)
            r["location"] = loc
            r["date"] = date
            r["operator"] = op
            rows.append(r)
            detail_rows.append(r)

        usable = [r for r in rows if r["status"] != "BOZUK"]
        high_snr = [r for r in usable if r["_max_snr"] >= 1.5]
        s1_arr = np.array([r["_s1"] for r in usable])
        med_arr = np.array([r["_med"] for r in usable])
        gain_arr = s1_arr / med_arr

        # Print per-group info
        print(f"\n=== {loc} | {date} | {op}: total={len(rows)}, usable={len(usable)} ===")
        for r in rows:
            print(
                f"  {r['file']:32s} NID2={r['nid2']} B={r['bursts']:4d} dur={r['dur_s']:4.1f}s "
                f"maxSNR={r['max_snr_db']:4.2f} s1={r['_s1']:.2f} med={r['_med']:.2f} "
                f"[{r['_min']:.2f}-{r['_max']:.2f}] x{r['_gain']:.1f} {r['status']}"
            )
        print(
            f"  USABLE MEAN ({len(usable)}/{len(rows)}): s1={s1_arr.mean():.2f} rad, "
            f"ratio_med={med_arr.mean():.2f} rad (range {med_arr.min():.2f}-{med_arr.max():.2f}), "
            f"gain=x{gain_arr.mean():.1f}"
        )
        if op == "TT" and date == "2026-12-18":
            s1_hi = np.array([r["_s1"] for r in high_snr])
            med_hi = np.array([r["_med"] for r in high_snr])
            print(
                f"  SUBSET maxSNR>=1.5 dB ({len(high_snr)}/{len(rows)}): s1={s1_hi.mean():.2f} rad, "
                f"ratio_med={med_hi.mean():.2f} rad (range {med_hi.min():.2f}-{med_hi.max():.2f}), "
                f"gain=x{(s1_hi/med_hi).mean():.1f}"
            )

        notes = []
        if date == "2026-11-09" and op == "TT" and missing_h_tt_1109:
            notes.append(f"Ek olarak {len(missing_h_tt_1109)} adet 14:xx .npy kaydinda _H.npz yok")
        for r in rows:
            if r["status"] == "BOZUK":
                notes.append(f"Bozuk: {r['file']} ({r['bursts']} burst, NID2={r['nid2']}, maxSNR={r['max_snr_db']} dB) ortalamadan cikarildi")
            elif r["status"] == "COK ZAYIF":
                notes.append(f"Cok zayif: {r['file']} (maxSNR={r['max_snr_db']} dB)")
        if date == "2026-12-18" and op == "TT":
            notes.append(
                f"234306 (0.5 dB) ve 234500 (0.9 dB) zayif; maxSNR>=1.5 dB ({len(high_snr)} kayit): "
                f"tek={np.mean([r['_s1'] for r in high_snr]):.2f}, oran={np.mean([r['_med'] for r in high_snr]):.2f} rad"
            )
        if date == "2026-12-18" and op == "VF":
            notes.append("Ilk 2 kayit (233039, 233235) Pluto isinma CFO kaymasi (29.9->36.4 kHz); oran medyani 1.64 ve 1.07 rad")

        summary_rows.append({
            "location": loc,
            "date": date,
            "operator": op,
            "short_lbl": short_lbl,
            "n_total": len(rows),
            "n_usable": len(usable),
            "single_std_mean": round(float(s1_arr.mean()), 2),
            "ratio_med_mean": round(float(med_arr.mean()), 2),
            "ratio_med_min": round(float(med_arr.min()), 2),
            "ratio_med_max": round(float(med_arr.max()), 2),
            "gain_mean": round(float(gain_arr.mean()), 1),
            "notes": "; ".join(notes),
            "_s1_mean": float(s1_arr.mean()),
            "_s1_std": float(s1_arr.std()),
            "_med_mean": float(med_arr.mean()),
            "_med_std": float(med_arr.std()),
        })

    # KONTROL check: reproduce NOTLAR.md 2.87 / 0.65 / x5.8
    vf18 = [r for r in detail_rows if r["date"] == "2026-12-18" and r["operator"] == "VF"]
    tt20_best = [r for r in detail_rows if r["file"] == "ratio_tt_20261120_150242_H.npz"]
    combo10 = vf18 + tt20_best
    s1_9 = np.mean([r["_s1"] for r in vf18])
    med_9 = np.mean([r["_med"] for r in vf18])
    g_9 = np.mean([r["_s1"] / r["_med"] for r in vf18])
    s1_10 = np.mean([r["_s1"] for r in combo10])
    med_10 = np.mean([r["_med"] for r in combo10])
    g_10 = np.mean([r["_s1"] / r["_med"] for r in combo10])
    print("\n=== KONTROL: NOTLAR.md 2.87 / 0.65 / x5.8 karsilastirmasi ===")
    print(f"  Sadece 18 Ara VF (9 kayit):              tek={s1_9:.2f} rad, oran_med={med_9:.2f} rad, kazanc=x{g_9:.1f}")
    print(f"  9 VF (18 Ara) + 1 TT (20 Kas 150242):    tek={s1_10:.2f} rad, oran_med={med_10:.2f} rad, kazanc=x{g_10:.1f}")
    print(f"  18 Ara VF + 20 Kas TT (150242) disinda 20 Kas TT tek basina: tek={tt20_best[0]['_s1']:.2f} rad, oran_med={tt20_best[0]['_med']:.2f} rad, kazanc=x{tt20_best[0]['_gain']:.1f}")

    # Save CSVs
    det_fields = [
        "location", "date", "operator", "file", "txt_log", "nid2", "bursts", "dur_s",
        "cfo_khz", "peak_adc", "max_snr_db", "top4_snr_db",
        "single_std_rad", "ratio_min_rad", "ratio_med_rad", "ratio_max_rad",
        "gain_x", "status", "note",
    ]
    with open(os.path.join(OUT_DIR, "a1_faz_detay.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=det_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(detail_rows)

    sum_fields = [
        "location", "date", "operator", "n_total", "n_usable",
        "single_std_mean", "ratio_med_mean", "ratio_med_min", "ratio_med_max",
        "gain_mean", "notes",
    ]
    with open(os.path.join(OUT_DIR, "a1_faz_ozet.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary_rows)

    # Save Markdown table
    md_lines = [
        "# A1: Kafe ve Bos Oda Faz Iptali Istatistikleri",
        "",
        "Kullanilan fonksiyonlar: `teslim/dsp_chain.py` (`pair_ratio`, `NBEAM=4`) ve `teslim/phase_stats.py` yontemi (en guclu 4 SNR isininin 6 cifti, dairesel std).",
        "",
        "## Ozet Tablo",
        "",
        "| Yer | Tarih | Operator | Kayit (kullanilabilir/toplam) | Tek isin faz std (rad) | Oran faz std ort. (min-maks, rad) | Kazanc | Not |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for s in summary_rows:
        md_lines.append(
            f"| {s['location']} | {s['date']} | {s['operator']} | {s['n_usable']}/{s['n_total']} | "
            f"{s['single_std_mean']:.2f} | {s['ratio_med_mean']:.2f} ({s['ratio_med_min']:.2f}-{s['ratio_med_max']:.2f}) | "
            f"x{s['gain_mean']:.1f} | {s['notes']} |"
        )

    md_lines += [
        "",
        "## KONTROL: 2.87 / 0.65 / x5.8 Farkinin Nedeni",
        "",
        f"- Sadece 18 Aralik VF (9 kayit): tek isin **{s1_9:.2f} rad**, oran medyani **{med_9:.2f} rad**, kazanc **x{g_9:.1f}**.",
        f"- 18 Aralik VF (9 kayit) + 20 Kasim TT (`ratio_tt_20261120_150242_H.npz`, 1 kayit) birlikte (10 kayit): tek isin **{s1_10:.2f} rad**, oran medyani **{med_10:.2f} rad**, kazanc **x{g_10:.1f}**.",
        "- `NOTLAR.md` icindeki `2.87 rad / 0.65 rad / x5.8` degeri bu 10 kayitlik ortalamadan gelmektedir (TT 20 Kasim tek kayit `x13.2` oldugu icin ortalamayi yukseltiyor).",
        "",
        "## Kayit Bazli Detay Tablo (27 dosya)",
        "",
        "| Yer | Tarih | Op | Dosya | NID2 | Burst | Sure (s) | CFO (kHz) | Max SNR (dB) | Tek isin std | Oran std (min/med/maks) | Kazanc | Durum |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in detail_rows:
        md_lines.append(
            f"| {r['location']} | {r['date']} | {r['operator']} | `{r['file']}` | {r['nid2']} | {r['bursts']} | "
            f"{r['dur_s']:.1f} | {r['cfo_khz']} | {r['max_snr_db']:.1f} | {r['single_std_rad']:.2f} | "
            f"{r['ratio_min_rad']:.2f} / {r['ratio_med_rad']:.2f} / {r['ratio_max_rad']:.2f} | x{r['gain_x']:.1f} | {r['status']} |"
        )

    md_lines += [
        "",
        "## Bozuk / Eksik / Zayif Kayitlar",
        "",
        "- `ratio_tt_20261218_232941_H.npz`: **BOZUK** (yalnizca 2 burst, 4.2 s, yanlis `NID2=1`, max SNR 0.6 dB). Yurt TT ortalamasindan cikarildi (8/9 kullanilabilir).",
        "- `ratio_vf_20261120_150851_H.npz`: **COK ZAYIF** (max SNR 0.4 dB, top-4 isinlarin tamami <= 0.4 dB, oran medyani 1.04 rad; gurultu baskin).",
        "- `ratio_tt_20261218_234306_H.npz` ve `ratio_tt_20261218_234500_H.npz`: dusuk SNR (0.5 ve 0.9 dB), oran medyani 1.06 ve 0.73 rad. `maxSNR >= 1.5 dB` olan 6 TT kaydi icin tek isin 2.44 rad, oran medyani 0.51 rad (x5.2).",
        "- `ratio_vf_20261218_233039_H.npz` ve `233235`: Pluto isinma surecindeki CFO kaymasi nedeniyle oran std 1.64 ve 1.07 rad.",
        "- 9 Kasim 14:xx saatli `ratio_tt_20261109_142145.npy` ve `ratio_tt_20261109_142634.npy` dosyalarinin `_H.npz` ciktisi yok (ham IQ dosyalarina dokunulmadi).",
        "",
    ]
    with open(os.path.join(OUT_DIR, "a1_faz_ozet.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    # Figure: IEEE single-column grouped bar chart
    labels = [s["short_lbl"] for s in summary_rows]
    s1_vals = [s["_s1_mean"] for s in summary_rows]
    med_vals = [s["_med_mean"] for s in summary_rows]
    med_errs = [s["_med_std"] if s["n_usable"] > 1 else 0.0 for s in summary_rows]
    s1_errs = [s["_s1_std"] if s["n_usable"] > 1 else 0.0 for s in summary_rows]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    ax.bar(x - w / 2, s1_vals, w, yerr=s1_errs, capsize=2, color="C0", edgecolor="k", lw=0.4,
           error_kw=dict(lw=0.6), label="Single beam")
    bars_r = ax.bar(x + w / 2, med_vals, w, yerr=med_errs, capsize=2, color="C1", edgecolor="k", lw=0.4,
                    error_kw=dict(lw=0.6), label="Beam ratio (med.)")

    # Mark Sisli VF as very weak (noise-dominated)
    bars_r[3].set_hatch("//")
    bars_r[3].set_alpha(0.75)
    ax.text(3 + w / 2, med_vals[3] + 0.14, "low\nSNR", ha="center", va="bottom", fontsize=5.5, color="C3")

    # Add compact n labels above each pair
    for i, s in enumerate(summary_rows):
        top_y = max(s1_vals[i] + s1_errs[i], med_vals[i] + med_errs[i])
        n_txt = f"n={s['n_usable']}" if s["n_usable"] == s["n_total"] else f"n={s['n_usable']}/{s['n_total']}"
        ax.text(x[i], top_y + 0.1, n_txt, ha="center", va="bottom", fontsize=5.5, color="0.25")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("Circular std. dev. (rad)")
    ax.set_ylim(0, 4.45)
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.5, frameon=True, loc="upper right", ncol=2)
    plt.tight_layout(pad=0.35)
    fig.savefig(os.path.join(OUT_DIR, "fig_a1_phase_locations.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig_a1_phase_locations.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nSaved: a1_faz_detay.csv, a1_faz_ozet.csv, a1_faz_ozet.md, fig_a1_phase_locations.pdf/.png")


if __name__ == "__main__":
    main()
