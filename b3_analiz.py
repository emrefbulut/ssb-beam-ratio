"""B2-B3: 22 Aralik olcumleri. Yontemler ON_KAYIT.md'deki uc sabit yontem, degistirilmedi.

Kullanim (pluto klasorunden):
  $env:PLUTO_DATA="C:\\Users\\Emre\\pluto"; python b3_analiz.py <phyphox.xlsx>
Hedef hiz = metronom hizi (on kayittaki kural). Telefon hizi ayrica hata hesabi icindir.
"""
import csv, glob, os, sys
import numpy as np, pandas as pd
from scipy import signal
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dsp_chain as dc, known_freq as kf
D = os.path.join(os.environ.get("PLUTO_DATA", "."), "")
SOS = signal.butter(2, (0.1, 0.5), btype="bandpass", fs=dc.FS, output="sos")
MU = 0.05
METRO = [("042352", 10), ("042549", 15), ("042738", 20), ("042918", 10),
         ("043109", 15), ("043257", 20), ("043506", 10)]
KONUM = [("045346", "P1", "front 30 cm"), ("045547", "P2", "left 30 cm"), ("045735", "P3", "right 30 cm"),
         ("045924", "P4", "behind 30 cm"), ("050109", "P5", "front 60 cm"), ("050300", "P6", "front 1 m")]
BOS = ["041019", "041153", "041326"]      # bos oda 4-6'da Vodafone sinyali yoktu, kullanilmadi
NEW = D + "ratio_vf_20261222_%s_H.npz"
OLD = sorted(glob.glob(D + "ratio_vf_20261218_23*_H.npz")) + sorted(glob.glob(D + "ratio_vf_20261219_00[0-2]*_H.npz"))

def wn(y):
    f, P = signal.welch(y, fs=dc.FS, nperseg=min(len(y), 150), noverlap=75, nfft=2048)
    m = (f >= 0.1) & (f <= 0.5)
    return f, P / P[m].sum()

def lms(z):
    w = z[0]; e = np.empty_like(z)
    for n in range(len(z)):
        e[n] = z[n] - w; w = w + MU * e[n]
    return e

def load(fn):
    f, S = kf.spectra(fn, (0.1, 0.5))
    kind = np.array(sum([["a"] + ["r"] * (7 - i) for i in range(8)], []))
    d = np.load(fn); H, T = d["H"], d["T"]
    C, L = [], []
    for i in range(8):
        for j in range(i + 1, 8):
            _, z = dc.to_uniform_and_decimate(T, dc.pair_ratio(H, i, j))
            C.append(wn(signal.sosfiltfilt(SOS, dc.project(z - z.mean())))[1])
            L.append(wn(signal.sosfiltfilt(SOS, dc.project(lms(z))))[1])
    pw = np.mean(np.abs(H)**2, (0, 2)); df = np.mean(np.abs(np.diff(H, axis=2))**2, (0, 2)) / 2
    return dict(f=f, n=len(T), snr=10*np.log10(np.maximum(pw/df - 0, 1e-9)),
                S={"ana": S, "genlik": S[kind == "a"], "oran": S[kind == "r"], "kontrol": np.array(C), "lms": np.array(L)})

def est(f, S):
    m = (60*f >= 6) & (60*f <= 30); return 60*f[m][np.argmax(S.mean(0)[m])]

def phone(xl):
    R = pd.read_excel(xl, "Raw Data"); M = pd.read_excel(xl, "Metadata Time")
    t = R.iloc[:, 0].values; A = R.iloc[:, 1:4].values; wall = np.full(len(t), np.nan)
    for _, r in M[M.event == "START"].iterrows():
        w = pd.Timestamp(r["system time text"][:23]); e0 = r["experiment time"]
        e1 = M[(M["experiment time"] > e0) & (M.event == "PAUSE")]["experiment time"].min()
        m = (t >= e0) & (t <= e1); wall[m] = w.hour*3600 + w.minute*60 + w.second + w.microsecond/1e6 + t[m] - e0
    fs = 1/np.median(np.diff(t)); sos = signal.butter(2, (0.1, 0.5), "band", fs=fs, output="sos")
    def rate(h):
        te = int(h[:2])*3600 + int(h[2:4])*60 + int(h[4:]); m = (wall >= te-45) & (wall <= te)
        cov = m.sum()/(45*fs)
        if cov < 0.5: return np.nan, cov, np.nan
        y = signal.sosfiltfilt(sos, A[m]-A[m].mean(0), axis=0)
        f, P = signal.welch(y, fs, axis=0, nperseg=min(len(y), int(30*fs)), nfft=2**16); P = P.sum(1)
        k = (f >= 0.1) & (f <= 0.5); f, P = 60*f[k], P[k]; i = np.argmax(P)
        o = P[np.abs(f-f[i]) > 3].max()/P[i]          # ikinci tepenin orani
        return f[i], cov, o
    return rate

def main():
    rate = phone(sys.argv[1])
    old = [load(x) for x in OLD]; new = [load(NEW % x) for x in BOS]
    assert len(old) == 19
    rows = []
    recs = [(h, "metronom", b, "front 30 cm") for h, b in METRO] + [(h, p, 10, q) for h, p, q in KONUM]
    recs = [("BOS" + h, "bos", b, "empty") for h in BOS for b in (10, 15, 20)] + recs
    spec = {}
    for h, kind, b, where in recs:
        r = new[BOS.index(h[3:])] if h.startswith("BOS") else load(NEW % h)
        spec[h] = r
        ph, cov, sec = rate(h) if kind != "bos" else (np.nan, 0, np.nan)
        row = dict(H=h, tur=kind, yer=where, hedef=b, telefon=round(ph, 2), kapsam=round(cov, 2), ikinci=round(sec, 2),
                   burst=r["n"], snr_max=round(float(r["snr"].max()), 1))
        for k in ("ana", "genlik", "oran", "kontrol", "lms"):
            v = kf.stat(r["f"], r["S"][k], b)
            o = np.array([kf.stat(x["f"], x["S"][k], b) for x in old]); q = np.array([kf.stat(x["f"], x["S"][k], b) for x in new])
            z = (v-o.mean())/o.std()
            row.update({k+"_v": round(v, 3), k+"_z": round(z, 2), k+"_det": int(z >= 3 and v > o.max()),
                        k+"_bosmax": round(q.max(), 3), k+"_gecti_yeni": int(v > q.max()), k+"_tahmin": round(est(r["f"], r["S"][k]), 2)})
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(HERE, "b3_sonuclar.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print(df[["H","tur","yer","hedef","telefon","kapsam","ikinci","burst","snr_max"]].to_string())
    for k in ("ana", "genlik", "oran", "kontrol", "lms"):
        print("\n", k); print(df[["H","yer","hedef",k+"_v",k+"_z",k+"_det",k+"_bosmax",k+"_gecti_yeni",k+"_tahmin"]].to_string())
    # Sekil: spektrumlar + konum z
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 2.0), gridspec_kw=dict(width_ratios=[1.35, 1]))
    f = old[0]["f"]; m = (60*f >= 6) & (60*f <= 30)
    E = np.array([x["S"]["ana"].mean(0) for x in new])[:, m]
    ax[0].fill_between(60*f[m], 0, E.max(0), color="0.8", label="empty (max)")
    for b, c in ((10, "C1"), (15, "C0"), (20, "C2")):
        P = np.mean([spec[h]["S"]["ana"].mean(0) for h, q in METRO if q == b], 0)[m]
        ax[0].plot(60*f[m], P, c, lw=1, label=str(b)); ax[0].axvline(b, color=c, ls=":", lw=0.6)
    ax[0].set_xlabel("breaths/min"); ax[0].set_ylabel("mean normalized PSD"); ax[0].legend(fontsize=5, frameon=False, loc="upper right", handlelength=1, borderaxespad=0.1); ax[0].set_ylim(0, 0.045)
    q = df[df.tur.str.startswith("P")]
    ax[1].bar(range(6), q.ana_z, color=["C1" if d else "0.6" for d in q.ana_det]); ax[1].axhline(3, color="k", ls="--", lw=0.6)
    ax[1].set_xticks(range(6)); ax[1].set_xticklabels(["F30", "L30", "R30", "B30", "F60", "F100"], fontsize=5.5, rotation=60)
    ax[1].set_ylabel("z"); ax[1].set_xlabel("position")
    plt.tight_layout(pad=0.4)
    for e in ("pdf", "png"): plt.savefig(os.path.join(HERE, "fig_b3_nefes_konum."+e), dpi=300)
main()
