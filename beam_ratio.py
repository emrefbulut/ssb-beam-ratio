# Isin basina kanal kestirimi ve komsu isin oraninin faz kararliligi
#
# Kayit + analiz:   python beam_ratio.py tt --gain 45 --seconds 5
# Sadece analiz:    python beam_ratio.py tt --file ratio_tt_20261109_1430.npy
#
# Ne yapar:
#  1) Birkac saniyelik kayit alir (2^20 ornekli tamponlar halinde)
#  2) NID2'yi ve CFO'yu bulur, CFO'yu PSS'in iki yarisiyla ince ayarlar
#  3) Her SSB burst'unun baslangicini 8 isinin toplam korelasyonuyla bulur
#  4) Her isin icin PSS alt tasiyicilarinda kanal H_i(k) = Y(k)/PSS(k)
#  5) Isin cifti icin capraz carpim G(k) = H_i(k) H_j*(k) (faz farki orana
#     esit); her alt tasiyici zaman ortalamasina hizalanip guce gore toplanir
#  6) Komsu ciftler ve en guclu komsu olmayan ciftler icin faz sapmasi
#  7) Bant geciren filtre ve spektrumla solunum bandinda tepe arar
#
# Secenekler: --keep (guc sapmasi elemesini kapatir), --nid2 0/1/2 (hucreyi sabitler), --noraw (ham IQ'yu sil)
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve

OPS = {"tt": 3489.6e6, "vf": 3619.2e6, "tc": 3764.64e6}
FS = 3.84e6
NFFT = 128
BUF = 2**20                       # ~273 ms, her tamponda ~13 burst
# Case C: SSB baslangiclari burst basina gore (ornek), 3.84 MS/s'de
SLOT = np.array([0, 822, 1920, 2742, 3840, 4662, 5760, 6582])
BURST_SPAN = SLOT[-1] + NFFT


def pss_freq(nid2):
    xs = [0, 1, 1, 0, 1, 1, 1]
    for i in range(120):
        xs.append((xs[i + 4] + xs[i]) % 2)
    xs = np.array(xs)
    return 1 - 2 * xs[(np.arange(127) + 43 * nid2) % 127]


KIDX = np.arange(127) - 64        # PSS alt tasiyicilari (merkeze gore)


def pss_time(nid2):
    X = np.zeros(NFFT, complex)
    X[KIDX % NFFT] = pss_freq(nid2)
    t = np.fft.ifft(X)
    return t / np.linalg.norm(t)


def corr(x, tmpl):
    return fftconvolve(x, np.conj(tmpl)[::-1], mode="full")[NFFT - 1:]


def capture(op, gain, seconds, uri):
    import adi
    sdr = adi.Pluto(uri)
    sdr.sample_rate = int(FS)
    sdr.rx_rf_bandwidth = int(FS)
    sdr.rx_lo = int(OPS[op])
    sdr.gain_control_mode_chan0 = "manual"
    sdr.rx_hardwaregain_chan0 = gain
    sdr.rx_buffer_size = BUF
    for _ in range(2):
        sdr.rx()
    nbuf = max(1, int(np.ceil(seconds * FS / BUF)))
    bufs, tstamps = [], []
    t0 = time.perf_counter()
    for _ in range(nbuf):
        tstamps.append(time.perf_counter() - t0)
        bufs.append(sdr.rx().astype(np.complex64))
    try:
        sdr.rx_destroy_buffer()
    except Exception:
        pass
    data = np.stack(bufs)
    peak = np.abs(data).max()
    print(f"{nbuf} tampon kaydedildi, max genlik {peak:.0f}"
          + ("  << KIRPILMA, kazanci dusur" if peak > 2000 else ""))
    fname = f"ratio_{op}_{time.strftime('%Y%m%d_%H%M%S')}.npy"
    np.save(fname, data)
    np.save(fname.replace(".npy", "_t.npy"), np.array(tstamps))
    print("Kayit:", fname)
    return data, np.array(tstamps), fname.replace(".npy", "")


def coarse_search(x, force_nid2=None):
    seg = x[:2**18]
    n = np.arange(len(seg))
    en = fftconvolve(np.abs(seg)**2, np.ones(NFFT), mode="full")[NFFT - 1:] + 1e-12
    best = (0, 0, 0.0)
    for nid2 in (range(3) if force_nid2 is None else [force_nid2]):
        tm = pss_time(nid2)
        for fo in np.arange(-120e3, 120e3 + 1, 5e3):
            c = np.abs(corr(seg * np.exp(-2j*np.pi*fo*n/FS), tm))**2 / en
            if c.max() > best[0]:
                best = (c.max(), nid2, fo)
    _, nid2, fo0 = best
    tm = pss_time(nid2)
    best = (0, fo0)
    for fo in np.arange(fo0 - 3e3, fo0 + 3e3 + 1, 250):
        c = np.abs(corr(seg * np.exp(-2j*np.pi*fo*n/FS), tm))**2 / en
        if c.max() > best[0]:
            best = (c.max(), fo)
    return nid2, best[1]


def find_bursts(y, tm):
    """Burst baslangiclarini 8 isin korelasyon toplamiyla bulur."""
    c2 = np.abs(corr(y, tm))**2
    L = len(c2) - BURST_SPAN
    if L <= 0:
        return []
    s = np.zeros(L)
    for off in SLOT:
        s += c2[off:off + L]
    floor = np.median(s)
    starts = []
    i = 0
    while i < L:
        j = i + np.argmax(s[i:i + 76800]) if i + 76800 <= L else i + np.argmax(s[i:])
        if s[j] > 20 * floor and j >= 2:
            starts.append(j)
        i = j + 70000 if s[j] > 20 * floor else i + 76800
    return starts


def fine_cfo(y, tm, starts):
    acc = 0
    for st in starts:
        for off in SLOT:
            p = st + off
            seg = y[p:p + NFFT]
            if len(seg) < NFFT:
                continue
            a = np.vdot(tm[:64], seg[:64])
            b = np.vdot(tm[64:], seg[64:])
            acc += b * np.conj(a)
    return np.angle(acc) / (2 * np.pi * 64 / FS)


def channels(y, starts, nid2):
    """Her burst ve isin icin H(k), 127 alt tasiyici."""
    P = pss_freq(nid2)
    out = []
    for st in starts:
        Hs = []
        for off in SLOT:
            p = st + off - 2            # CP icine 2 ornek: sadece ortak lineer faz
            seg = y[p:p + NFFT]
            Y = np.fft.fft(seg) / np.sqrt(NFFT)
            Hs.append(Y[KIDX % NFFT] / P)
        out.append(Hs)
    return np.array(out)                # (burst, 8, 127)


QUALITY = {}                      # analyze() doldurur; --noraw karari icin


def cstd(ph):
    """Dairesel standart sapma (rad): sarma (wrap) sorunundan etkilenmez."""
    Rm = np.abs(np.mean(np.exp(1j * ph)))
    return np.sqrt(-2 * np.log(max(Rm, 1e-12)))


def mad(ph):
    """Medyan mutlak sapma (rad): aykiri noktalara dayanikli."""
    d = np.angle(np.exp(1j * (ph - np.angle(np.mean(np.exp(1j * ph))))))
    return np.median(np.abs(d))


def analyze(data, tstamps, title, base=None, reject=True, nid2_force=None):
    nid2, fo = coarse_search(data[0], nid2_force)
    tm = pss_time(nid2)
    n = np.arange(BUF)
    # CFO ince ayar: ilk tampon uzerinden
    y0 = data[0] * np.exp(-2j*np.pi*fo*n/FS)
    st0 = find_bursts(y0, tm)
    fo += fine_cfo(y0, tm, st0)
    print(f"NID2={nid2}, CFO={fo/1e3:.3f} kHz")

    H, T = [], []
    nclip = 0
    for b, x in enumerate(data):
        y = x * np.exp(-2j*np.pi*fo*(n + b*BUF)/FS)
        st = find_bursts(y, tm)
        if not st:
            continue
        # kirpilmis burst'leri at (I veya Q 2047'ye dayaninca faz bozulur)
        n0 = len(st)
        st = [p for p in st if np.max(np.abs(np.r_[x[p:p+BURST_SPAN].real,
                                                   x[p:p+BURST_SPAN].imag])) < 2040]
        nclip += n0 - len(st)
        if not st:
            continue
        H.append(channels(y, st, nid2))
        T.extend(tstamps[b] + np.array(st) / FS)
    H = np.concatenate(H)               # (B, 8, 127)
    T = np.array(T)
    # toplam gucu medyandan 6 dB'den fazla sapan burst'leri at (yanlis zamanlama)
    tot = 10*np.log10(np.mean(np.abs(H)**2, axis=(1, 2)))
    ok = np.abs(tot - np.median(tot)) < 6
    # herhangi bir isin kendi medyaninin 10 dB altina dustuyse de at (ornek kaybi)
    pb = 10*np.log10(np.mean(np.abs(H)**2, axis=2) + 1e-12)          # (B,8)
    ok &= np.all(pb > np.median(pb, 0) - 10, axis=1)
    print(f"{nclip} burst kirpilma yuzunden atildi")
    if not reject:
        print(f"Guc sapmasi elemesi KAPALI ({np.sum(~ok)} burst normalde atilirdi)")
        ok[:] = True
    print(f"{len(H)} temiz burst, {np.sum(~ok)} tanesi guc sapmasi yuzunden atildi")
    H, T = H[ok], T[ok]
    B = len(H)
    print(f"{B} burst analizde ({T[-1]-T[0]:.1f} s)")
    if base:
        np.savez_compressed(base + "_H.npz", H=H.astype(np.complex64), T=T, nid2=nid2)
        print("Kanal kestirimleri kaydedildi:", base + "_H.npz", "(bunu gonderebilirsin)")

    # isin gucu ve basit SNR: komsu alt tasiyicilar arasi fark gurultu olcusu
    pw = np.mean(np.abs(H)**2, axis=2)                           # (B,8)
    dif = np.mean(np.abs(np.diff(H, axis=2))**2, axis=2) / 2     # kanal yavas degisir
    snr = 10*np.log10(np.mean(pw, 0) / np.mean(dif, 0))
    QUALITY.update(bursts=int(B), snr_max=float(np.max(snr)), nid2=int(nid2))
    # tek isin: genlik icin alt tasiyici gucu (zamanlamaya duyarsiz),
    # faz icin merkezdeki alt tasiyicilar (k=-3..3, zamanlama kaymasindan az etkilenir)
    amp = np.sqrt(pw)
    h = np.mean(H[:, :, 61:68], axis=2)
    best = int(np.argmax(np.mean(pw, 0)))

    print("\nIsin  guc(dB)  SNR~(dB)")
    for i in range(8):
        print(f"  {i}   {10*np.log10(np.mean(pw[:, i])):6.1f}   {snr[i]:5.1f}")

    def pair_ratio(i, j):
        # Capraz carpim G = H_i * conj(H_j): faz farki ayni oranla ayni (alici fazi sadelesir),
        # ama sonen (fade) alt tasiyicida patlamaz. Her k icin zaman ortalamasi c(k) ile
        # hizalayip |c(k)| ile agirliklandiririz (MRC benzeri); guclu alt tasiyicilar baskin olur.
        G = H[:, i] * np.conj(H[:, j])                        # (B,127)
        c = np.mean(G, 0)                                     # statik kisim, her k icin
        r = np.sum(G * np.conj(c), 1) / np.sum(np.abs(c)**2)  # k uzerinde hizali toplam
        return r / np.abs(np.mean(r))

    print("\nKomsu isin oranlari, faz sapmasi")
    print("Cift  |z|~1   dairesel_std  medyan_mutlak_sapma  (rad)")
    R = {}
    for i in range(7):
        r = pair_ratio(i, i+1)
        R[f"{i}/{i+1}"] = r
        print(f" {i}/{i+1}  {np.median(np.abs(r)):5.2f}   {cstd(np.angle(r)):6.3f}   {mad(np.angle(r)):6.3f}")

    # komsu olmayan ciftler: iki isin da guclu olanlar (zayif isinin SNR'ine gore)
    far = sorted(((min(snr[i], snr[j]), i, j) for i in range(8) for j in range(i+2, 8)),
                 reverse=True)[:3]
    print("\nEn guclu komsu olmayan ciftler (zayif isinin SNR'ine gore)")
    print("Cift  zayif_SNR  dairesel_std  medyan_mutlak_sapma  (rad)")
    for s_, i, j in far:
        r = pair_ratio(i, j)
        R[f"{i}/{j}"] = r
        print(f" {i}/{j}   {s_:5.1f}     {cstd(np.angle(r)):6.3f}   {mad(np.angle(r)):6.3f}")
    print(f"Tek isin {best}: dairesel std {cstd(np.angle(h[:, best])):.3f} rad"
          " (tamamen rastgele faz icin bu deger buyuk olur, 1.5+)")

    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for i in range(8):
        ax[0].plot(T, 20*np.log10(amp[:, i]), ".", ms=2, label=f"isin {i}")
    ax[0].set_ylabel("|H_i| (dB)")
    ax[0].legend(ncol=8, fontsize=7)
    ax[1].plot(T, np.angle(h[:, best]), ".", ms=2)
    ax[1].set_ylabel(f"isin {best} fazi (rad)")
    ax[1].set_ylim(-np.pi, np.pi)
    for name, r in R.items():
        ax[2].plot(T, np.angle(r), ".", ms=2, label=name)
    ax[2].set_ylabel("H_i/H_j faz sapmasi (rad)")
    ax[2].set_ylim(-np.pi, np.pi)
    ax[2].legend(ncol=10, fontsize=7)
    ax[2].set_xlabel("Zaman (s)")
    fig.suptitle(title)
    plt.tight_layout()
    breathing(H, T, R, amp, title)
    plt.show()


def spectrum(sig, fs):
    """Hann pencereli, sifir doldurmali genlik spektrumu."""
    sig = sig - np.mean(sig)
    w = np.hanning(len(sig))
    nf = 8192
    S = np.abs(np.fft.rfft(sig * w, nf))
    f = np.fft.rfftfreq(nf, 1 / fs)
    return f, S


def breath_peak(f, S, lo=0.1, hi=0.7):
    m = (f >= lo) & (f <= hi)
    k = np.argmax(S[m])
    fpk = f[m][k]
    q = S[m][k] / (np.median(S[m]) + 1e-12)       # tepe / bant medyani
    return fpk, q


def breathing(H, T, R, amp, title):
    """Oranlardan ve tek isin genliklerinden nefes hizi tahmini."""
    from scipy.signal import butter, filtfilt
    fs = 50.0
    tg = np.arange(T[0], T[-1], 1 / fs)
    if tg[-1] - tg[0] < 8:
        print("\nNefes analizi icin en az 8-10 s kayit gerekir.")
        return
    b, a = butter(2, [0.08, 1.0], btype="band", fs=fs)

    print("\nNefes analizi (0.1-0.7 Hz bandinda en guclu tepe)")
    print("Kaynak        bpm    tepe/medyan")
    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    acc = 0
    res = []
    for i, (name, r) in enumerate(R.items()):
        re = np.interp(tg, T, r.real)
        im = np.interp(tg, T, r.imag)
        X = np.vstack([re - re.mean(), im - im.mean()])
        # FarSense benzeri izdusum: en buyuk varyans yonu (PCA)
        u = np.linalg.svd(X @ X.T)[0][:, 0]
        s_ = filtfilt(b, a, u @ X)
        f, S = spectrum(s_, fs)
        fpk, q = breath_peak(f, S)
        res.append((f"oran {name}", fpk, q))
        acc = acc + S / S[(f >= 0.1) & (f <= 0.7)].max()
        ax[0].plot(tg - tg[0], s_ / (np.std(s_) + 1e-12) + 3 * i, lw=0.8)
        ax[1].plot(f, S / S.max(), lw=0.8, label=name)
    for i in range(8):
        a_ = filtfilt(b, a, np.interp(tg, T, 20 * np.log10(amp[:, i])))
        f, S = spectrum(a_, fs)
        fpk, q = breath_peak(f, S)
        res.append((f"genlik {i}", fpk, q))
    for name, fpk, q in res:
        print(f"{name:12s} {60*fpk:5.1f}   {q:6.1f}")
    fpk, q = breath_peak(f, acc)
    print(f"Oranlar birlesik: {60*fpk:.1f} nefes/dk (tepe/medyan {q:.1f})")
    print("Yorum: tepe/medyan 5'in ustu belirgin, 3'un alti zayif sayilir.")
    ax[0].set_xlabel("Zaman (s)")
    ax[0].set_title("Oranlar, izdusum + bant gecirgen (0.08-1 Hz)")
    ax[0].set_yticks([])
    ax[1].plot(f, acc / acc.max(), "k", lw=2, label="birlesik")
    ax[1].set_xlim(0, 1)
    ax[1].set_xlabel("Frekans (Hz)  [0.25 Hz = 15 nefes/dk]")
    ax[1].axvline(0.25, color="gray", ls="--")
    ax[1].legend(ncol=4, fontsize=7)
    fig.suptitle(title + "  nefes analizi")
    plt.tight_layout()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=OPS.keys())
    ap.add_argument("--gain", type=int, default=45)
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--uri", default="ip:192.168.2.1")
    ap.add_argument("--file", help="kayitli .npy dosyasini analiz et")
    ap.add_argument("--keep", action="store_true", help="guc sapmasi elemesini kapat")
    ap.add_argument("--nid2", type=int, choices=[0, 1, 2], help="hucre kimligini sabitle (pss_scan ciktisindaki NID2)")
    ap.add_argument("--noraw", action="store_true", help="ham IQ .npy dosyasini analizden sonra sil (_H.npz kalir)")
    a = ap.parse_args()
    if a.file:
        data = np.load(a.file)
        try:
            ts = np.load(a.file.replace(".npy", "_t.npy"))
        except FileNotFoundError:
            ts = np.arange(len(data)) * BUF / FS
        title = a.file
        base = a.file.replace(".npy", "")
    else:
        data, ts, base = capture(a.op, a.gain, a.seconds, a.uri)
        title = f"{a.op}, kazanc {a.gain} dB"
    try:
        analyze(data, ts, title, base, reject=not a.keep, nid2_force=a.nid2)
    except Exception as e:
        print("ANALIZ HATASI:", repr(e))
    if a.noraw and not a.file:
        # Iyi kayitta ham IQ silinir (_H.npz yeter). Kotu ya da hatali kayitta
        # sonradan yeniden analiz icin saklanir, ama en fazla RAW_CAP tane.
        import os, glob
        del data
        good = QUALITY.get("bursts", 0) >= 300 and QUALITY.get("snr_max", 0) >= 1.5
        kept = [f for f in glob.glob(f"ratio_{a.op}_*.npy") if not f.endswith("_t.npy")
                and f != base + ".npy" and time.time() - os.path.getmtime(f) < 6*3600]
        RAW_CAP = 4
        print(f"Kalite: {QUALITY}  ->  {'IYI' if good else 'ZAYIF'}")
        if good or len(kept) >= RAW_CAP:
            try:
                os.remove(base + ".npy")
                print("Ham kayit silindi:", base + ".npy")
            except OSError as e:
                print("Ham kayit silinemedi:", e)
        else:
            print("Zayif kayit, ham IQ saklandi:", base + ".npy")
