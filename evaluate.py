# Metronom ve konum taramasi degerlendirmesi.
#
# Karar yontemi: bilinen frekans testi (known_freq.py). Metronom hizi bilindigi icin
# her kanalin normalize Welch spektrumunda o hizin +-0.75 nefes/dk penceresindeki guc
# payi alinir. Ayni deger nefes olmayan kayitlarda (bos oda + uyku) hesaplanip
# z-skoru bulunur. z >= Z_MIN ve deger tum null kayitlarindan buyukse "tespit" sayilir.
#
# Uc kanal grubu ayri ayri raporlanir:
#   hepsi  : 8 isin genligi + 28 oran genligi (raporda kullanilan)
#   genlik : sadece 8 tek isin genligi  (temel yontem, oran yok)
#   oran   : sadece 28 isin orani genligi
# Hiz tahmini: ortalama spektrumun 6-30 nefes/dk icindeki en buyuk tepesi.
#
# Gercek hiz dosya adindan okunur:
#   nefes_vf_15_101530.txt     -> 15 nefes/dk
#   konum_vf_P3_10_102010.txt  -> konum 3, 10 nefes/dk
# Dosya adi yanlissa (or. metronom farkli ayarlandiysa) --truth ile duzeltilir:
#   --truth 090025=10.0,085840=20.08     (H dosyasindaki saat = gercek hiz)
#
#   python evaluate.py --data C:/Users/Emre/pluto nefes_vf_*.txt konum_vf_*.txt
import re
import sys
import glob
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from known_freq import spectra, stat

Z_MIN = 3.0
TOL = 2.0   # nefes/dk


def read_txt(fn):
    b = open(fn, "rb").read()
    t = b.decode("utf-16") if b[:2] == b"\xff\xfe" else b.decode("utf-8", "replace")
    m = re.search(r"(ratio_\w+_H\.npz)", t)
    return m.group(1) if m else None


GROUPS = {"hepsi": None, "genlik": "amp", "oran": "ratio"}


def channel_index():
    """spectra() sirasi: her i icin once genlik(i), sonra oran(i,j>i)."""
    kind = []
    for i in range(8):
        kind.append("amp")
        for j in range(i + 1, 8):
            kind.append("ratio")
    return np.array(kind)


def stats(f, S, bpm):
    k = channel_index()
    out = {}
    for g, sel in GROUPS.items():
        SS = S if sel is None else S[k == sel]
        out[g] = stat(f, SS, bpm)
    return out


def estimate(f, S):
    m = (60 * f >= 6) & (60 * f <= 30)
    P = S.mean(0)
    return 60 * f[m][np.argmax(P[m])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--data", default=".", help="H.npz dosyalarinin klasoru")
    ap.add_argument("--null", default=None,
                    help="null H.npz glob deseni (varsayilan: 18-19 Ara bos oda + uyku)")
    ap.add_argument("--truth", default="", help="saat=gercek_hiz,... duzeltmeleri")
    a = ap.parse_args()

    D = a.data.rstrip("/\\") + "/"
    if a.null:
        null_files = sorted(glob.glob(a.null))
    else:
        null_files = sorted(glob.glob(D + "ratio_vf_20261218_23*_H.npz")) + \
                     sorted(glob.glob(D + "ratio_vf_20261219_00[0-2]*_H.npz"))
    if len(null_files) < 5:
        sys.exit(f"null kaydi az ({len(null_files)}); --null ile verin")
    fix = {}
    for kv in filter(None, a.truth.split(",")):
        k, v = kv.split("=")
        fix[k.strip()] = float(v)

    rows = []
    for fn in a.files:
        base = os.path.basename(fn)
        m = re.match(r"(nefes|konum)_vf_(?:P(\d+)_)?(\d+)_", base)
        if not m:
            print("atlandi (ad bicimi):", base); continue
        hf = read_txt(fn)
        if hf is None:
            print("atlandi (H dosyasi yok, analiz hatasi olabilir):", base); continue
        hp = D + hf
        if not os.path.exists(hp):
            print("atlandi (H bulunamadi):", hf); continue
        hhmmss = hf.split("_")[-2]
        truth = fix.get(hhmmss, float(m.group(3)))
        f, S = spectra(hp)
        rows.append(dict(fn=base, h=hhmmss, kind=m.group(1),
                         pos=int(m.group(2)) if m.group(2) else 0,
                         truth=truth, est=estimate(f, S), st=stats(f, S, truth)))
    if not rows:
        return

    # null dagilimi, her gercek hiz icin ayri (deger hiza bagli)
    nullS = [spectra(fn) for fn in null_files]
    cache = {}

    def null_of(bpm):
        if bpm not in cache:
            cache[bpm] = {g: np.array([stats(f, S, bpm)[g] for f, S in nullS]) for g in GROUPS}
        return cache[bpm]

    print(f"\nnull: {len(null_files)} kayit.  tespit: z >= {Z_MIN} ve tum null kayitlarindan buyuk\n")
    print("kayit (H saati)  konum  gercek  tahmin  hata  |  z hepsi  z genlik  z oran  | tespit")
    for r in rows:
        N = null_of(r["truth"])
        r["z"] = {g: (r["st"][g] - N[g].mean()) / N[g].std() for g in GROUPS}
        r["det"] = {g: (r["z"][g] >= Z_MIN) and (r["st"][g] > N[g].max()) for g in GROUPS}
        err = r["est"] - r["truth"]
        print(f"{r['h']:>8s}          {r['pos']:3d}   {r['truth']:5.1f}   {r['est']:5.1f}  {err:+5.1f} |"
              f"  {r['z']['hepsi']:+6.2f}   {r['z']['genlik']:+6.2f}   {r['z']['oran']:+6.2f}  |"
              f"  {'EVET' if r['det']['hepsi'] else '-'}")

    for name, sel in [("metronom", [r for r in rows if r["kind"] == "nefes"]),
                      ("konum taramasi", [r for r in rows if r["kind"] == "konum"])]:
        if not sel:
            continue
        print(f"\n{name}: {len(sel)} kayit")
        for g in GROUPS:
            det = np.array([r["det"][g] for r in sel])
            ok = det & np.array([abs(r["est"] - r["truth"]) <= TOL for r in sel])
            errs = [abs(r["est"] - r["truth"]) for r, d in zip(sel, det) if d]
            mae = f"{np.mean(errs):.2f}" if errs else "-"
            print(f"  {g:6s}: tespit {det.sum()}/{len(sel)}, kor nokta %{100*np.mean(~ok):.0f}, "
                  f"tespit edilenlerde ort. hata {mae} nefes/dk")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    x = np.arange(len(rows))
    w = 0.27
    for k, g in enumerate(GROUPS):
        ax.bar(x + (k - 1) * w, [r["z"][g] for r in rows], w, label=g)
    ax.axhline(Z_MIN, color="k", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['truth']:.0f}\n{r['h']}" for r in rows], fontsize=7)
    ax.set_ylabel("z (null'a gore)")
    ax.set_xlabel("gercek hiz (nefes/dk) ve kayit saati")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig("fig_degerlendirme.png", dpi=150); plt.close()
    print("\nsekil: fig_degerlendirme.png")


if __name__ == "__main__":
    main()
