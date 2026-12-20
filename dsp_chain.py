# Solunum isleme zinciri (oneri bolum 3): seyreltme, IIR bant geciren filtre,
# kutup-sifir / kararlilik analizi, Welch spektrumu ve LMS (uyarlanir cizgi
# guclendirici, ALE).
#
# Girdi: beam_ratio.py'nin kaydettigi *_H.npz dosyalari (H: burst x 8 isin x 127
# alt tasiyici, T: burst zamanlari). Ham IQ gerekmez.
#
#   python dsp_chain.py bos ratio_vf_..._H.npz ... -- uyku ratio_vf_..._H.npz ...
#
# Her grup icin tablo basar ve sekilleri fig_*.png olarak kaydeder.
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

FS_BURST = 50.0      # SSB burst hizi (20 ms periyot) = 50 Hz
DEC = 10             # seyreltme orani: 50 Hz -> 5 Hz
FS = FS_BURST / DEC  # solunum isleme hizi (Nyquist 2.5 Hz, nefes bandi <= 0.5 Hz)
BAND = (0.1, 0.5)    # 6-30 nefes/dk (oneride verilen bant)
NBEAM = 4            # en guclu 4 isin -> 6 cift


# ---------------------------------------------------------------- IIR tasarimi
def design_iir(order=2, band=BAND, fs=FS):
    """Butterworth bant geciren. order=2 -> 4. dereceden filtre (4 kutup)."""
    b, a = signal.butter(order, band, btype="bandpass", fs=fs)
    sos = signal.butter(order, band, btype="bandpass", fs=fs, output="sos")
    z, p, k = signal.tf2zpk(b, a)
    return b, a, sos, z, p


def iir_report(fname="fig_iir_kutup_sifir.png"):
    b, a, sos, z, p = design_iir()
    print("IIR: 2. dereceden Butterworth prototip -> 4. dereceden bant geciren,",
          f"bant {BAND[0]}-{BAND[1]} Hz, fs = {FS} Hz")
    print("  pay  b =", np.array2string(b, precision=5))
    print("  payda a =", np.array2string(a, precision=5))
    for i, pk in enumerate(p):
        print(f"  kutup {i}: {pk.real:+.4f} {pk.imag:+.4f}j   |p| = {abs(pk):.4f}")
    print(f"  En buyuk |p| = {np.max(np.abs(p)):.4f} < 1  ->  filtre KARARLI")
    print("  Sifirlar: z = +1 ve z = -1 (DC ve Nyquist'te tam sondurme)")

    w, h = signal.freqz(b, a, worN=4096, fs=FS)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    th = np.linspace(0, 2*np.pi, 400)
    ax[0].plot(np.cos(th), np.sin(th), "k", lw=0.8)
    ax[0].plot(p.real, p.imag, "x", ms=10, mew=2, label="kutup")
    ax[0].plot(z.real, z.imag, "o", ms=9, mfc="none", mew=2, label="sifir")
    ax[0].set_aspect("equal")
    ax[0].set_xlim(-1.2, 1.2); ax[0].set_ylim(-1.2, 1.2)
    ax[0].axhline(0, color="gray", lw=0.5); ax[0].axvline(0, color="gray", lw=0.5)
    ax[0].set_title("Kutup-sifir diyagrami (birim cember)")
    ax[0].legend(loc="lower left")
    ax[1].plot(w, 20*np.log10(np.abs(h) + 1e-12))
    ax[1].plot(w, 40*np.log10(np.abs(h) + 1e-12), "--", label="filtfilt (cift gecis)")
    for f0 in BAND:
        ax[1].axvline(f0, color="gray", ls=":")
    ax[1].axhline(-3, color="r", lw=0.6, ls=":")
    ax[1].set_xlim(0, 1.5); ax[1].set_ylim(-60, 3)
    ax[1].set_xlabel("Frekans (Hz)   [0.25 Hz = 15 nefes/dk]")
    ax[1].set_ylabel("|H(e^jw)| (dB)")
    ax[1].set_title("Genlik yaniti")
    ax[1].legend()
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()
    return b, a


# ---------------------------------------------------------- oran ve sinyaller
def pair_ratio(H, i, j):
    """beam_ratio.py ile ayni capraz carpim kestiricisi."""
    G = H[:, i] * np.conj(H[:, j])
    c = np.mean(G, 0)
    r = np.sum(G * np.conj(c), 1) / np.sum(np.abs(c)**2)
    return r / np.abs(np.mean(r))


def to_uniform_and_decimate(T, x):
    """Duzensiz burst zamanlarindan 50 Hz duzgun izgaraya, sonra 10'a seyreltme.
    signal.decimate once 50 Hz'de alcak geciren (anti-aliasing) FIR uygular,
    sonra her 10 ornekten birini tutar."""
    tg = np.arange(T[0], T[-1], 1/FS_BURST)
    xr = np.interp(tg, T, x.real)
    xi = np.interp(tg, T, x.imag) if np.iscomplexobj(x) else None
    yr = signal.decimate(xr, DEC, ftype="fir", zero_phase=True)
    if xi is None:
        return tg[::DEC][:len(yr)], yr
    yi = signal.decimate(xi, DEC, ftype="fir", zero_phase=True)
    return tg[::DEC][:len(yr)], yr + 1j*yi


def project(z):
    """Karmasik orandan tek gercel sinyal: en buyuk varyans yonu (PCA)."""
    X = np.vstack([z.real - z.real.mean(), z.imag - z.imag.mean()])
    u = np.linalg.svd(X @ X.T)[0][:, 0]
    return u @ X


def welch(x):
    nper = min(len(x), 100)                      # 20 s pencere
    f, P = signal.welch(x, fs=FS, window="hann", nperseg=nper,
                        noverlap=nper//2, nfft=1024, detrend="constant")
    return f, P


def peak_q(f, P, band=BAND):
    m = (f >= band[0]) & (f <= band[1])
    k = np.argmax(P[m])
    return f[m][k], P[m][k] / (np.median(P[m]) + 1e-20)


# ------------------------------------------------------------ LMS (ALE)
def ale_nlms(x, L=24, D=5, mu=0.05):
    """Uyarlanir cizgi guclendirici. x[n]'i D ornek gecikmeli gecmisinden
    (x[n-D] ... x[n-D-L+1]) NLMS ile ongorur. Periyodik (dar bantli) nefes
    bileseni ongorulebilir, beyaz gurultu degil: cikis y nefesi guclendirir.
    D = 5 ornek = 1 s, gurultunun ilinti suresinden uzun, nefes periyodundan kisa."""
    x = x / (np.std(x) + 1e-12)
    w = np.zeros(L)
    y = np.zeros_like(x)
    e = np.zeros_like(x)
    for n in range(D + L, len(x)):
        u = x[n-D-L+1:n-D+1][::-1]
        y[n] = w @ u
        e[n] = x[n] - y[n]
        w += mu * e[n] * u / (u @ u + 1e-6)
    return y, e, w


# ------------------------------------------------------------ bir kayit
def analyze_file(fn, bp_sos):
    d = np.load(fn)
    H, T = d["H"], d["T"]
    out = []
    # Hangi ciftler: PBCH DMRS cozumu, bir sektorun 8 SSB yuvasinin hepsini
    # kullanmadigini gosterdi (bos yuva = sadece gurultu). Bu yuzden isinlari
    # SNR'a gore siralayip en guclu NBEAM isinin tum ciftlerini kullaniyoruz.
    pw = np.mean(np.abs(H)**2, axis=(0, 2))
    dif = np.mean(np.abs(np.diff(H, axis=2))**2, axis=(0, 2)) / 2
    snr = 10*np.log10(pw / dif)
    top = np.argsort(snr)[::-1][:NBEAM]
    pairs = [(a, b) for ii, a in enumerate(top) for b in top[ii+1:]]
    for i, j in pairs:
        r = pair_ratio(H, i, j)
        t5, z = to_uniform_and_decimate(T, r)
        s = project(z)
        s = signal.sosfiltfilt(bp_sos, s)
        out.append(s)
    S = np.array(out)
    psd = []
    for s in S:
        f, P = welch(s)
        psd.append(P / P[(f >= BAND[0]) & (f <= BAND[1])].max())
    psd = np.array(psd)
    comb = psd.mean(0)
    fpk, q = peak_q(f, comb)
    per_pair = [peak_q(f, p) for p in psd]
    return dict(fn=fn, T=T, S=S, f=f, psd=psd, comb=comb, bpm=60*fpk, q=q,
                pairs=per_pair, nid2=int(d["nid2"]) if "nid2" in d else -1,
                dur=T[-1]-T[0])


def group(label, files, sos):
    print(f"\n=== {label}: {len(files)} kayit")
    print("dosya                              NID2  sure(s)  birlesik_bpm  tepe/medyan  "
          "ciftlerin_uzlasmasi")
    res = []
    for fn in files:
        r = analyze_file(fn, sos)
        bp = np.array([60*p[0] for p in r["pairs"]])
        agree = np.mean(np.abs(bp - r["bpm"]) <= 2)    # +-2 bpm icinde ciftlerin orani
        r["agree"] = agree
        print(f"{fn.split('/')[-1][:34]:34s}  {r['nid2']:3d}  {r['dur']:6.1f}   "
              f"{r['bpm']:8.1f}      {r['q']:6.2f}      {agree:4.2f}")
        res.append(r)
    return res


def main():
    args = sys.argv[1:]
    groups, cur = {}, None
    for a in args:
        if a == "--":
            cur = None
            continue
        if cur is None:
            cur = a; groups[cur] = []
        else:
            groups[cur].append(a)
    iir_report()
    sos = design_iir()[2]
    allres = {k: group(k, v, sos) for k, v in groups.items()}

    # Welch karsilastirma sekli
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, rs in allres.items():
        f = rs[0]["f"]
        C = np.array([r["comb"] for r in rs])
        ax.plot(60*f, C.mean(0), lw=2, label=f"{k} (ortalama, {len(rs)} kayit)")
        ax.fill_between(60*f, C.min(0), C.max(0), alpha=0.15)
    ax.axvspan(60*BAND[0], 60*BAND[1], color="gray", alpha=0.08)
    ax.set_xlim(0, 45); ax.set_xlabel("nefes/dk"); ax.set_ylabel("normalize Welch PSD")
    ax.set_title(f"Welch spektrumu, en guclu {NBEAM} isinin cift oranlari birlesik")
    ax.legend(); plt.tight_layout(); plt.savefig("fig_welch_karsilastirma.png", dpi=150)
    plt.close()

    # q dagilimi
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (k, rs) in enumerate(allres.items()):
        qs = [r["q"] for r in rs]
        ax.plot(np.full(len(qs), i) + 0.05*np.random.randn(len(qs)), qs, "o")
    ax.set_xticks(range(len(allres))); ax.set_xticklabels(list(allres))
    ax.axhline(5, color="r", ls="--", lw=0.8, label="belirgin tepe esigi")
    ax.set_ylabel("tepe / bant medyani"); ax.legend()
    plt.tight_layout(); plt.savefig("fig_tepe_orani.png", dpi=150); plt.close()

    # LMS ornegi: her gruptan en yuksek q'lu kayit
    fig, ax = plt.subplots(len(allres), 2, figsize=(11, 3.2*len(allres)), squeeze=False)
    print("\nLMS (ALE) oncesi / sonrasi tepe orani")
    for gi, (k, rs) in enumerate(allres.items()):
        r = max(rs, key=lambda r: r["q"])
        s = r["S"][int(np.argmax([p[1] for p in r["pairs"]]))]
        y, e, w = ale_nlms(s)
        f0, P0 = welch(s / np.std(s)); f1, P1 = welch(y[len(y)//4:])
        b0, q0 = peak_q(f0, P0); b1, q1 = peak_q(f1, P1)
        print(f"  {k}: once {60*b0:5.1f} bpm q={q0:5.2f}   sonra {60*b1:5.1f} bpm q={q1:5.2f}")
        t = np.arange(len(s)) / FS
        ax[gi, 0].plot(t, s / np.std(s), lw=0.8, label="filtre cikisi")
        ax[gi, 0].plot(t, y, lw=1.2, label="ALE cikisi")
        ax[gi, 0].set_title(f"{k}: zaman"); ax[gi, 0].set_xlabel("s"); ax[gi, 0].legend(fontsize=7)
        ax[gi, 1].plot(60*f0, P0/P0.max(), label="once")
        ax[gi, 1].plot(60*f1, P1/P1.max(), label="ALE sonrasi")
        ax[gi, 1].set_xlim(0, 45); ax[gi, 1].set_xlabel("nefes/dk")
        ax[gi, 1].set_title(f"{k}: Welch"); ax[gi, 1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig("fig_lms_ale.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
