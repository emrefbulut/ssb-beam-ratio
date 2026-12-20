# Isin deseni bir DTFT'dir (oneri: "beam pattern as DTFT").
#
# N elemanli, d = lambda/2 aralikli dogrusal dizi (ULA). n. elemanin agirligi w[n].
# u = sin(theta) yonunde dizi faktoru
#     AF(u) = sum_n w[n] exp(j*pi*n*u)  =  W(e^{j omega}),  omega = pi*u
# yani agirlik dizisinin DTFT'si, omega = pi*sin(theta) noktasinda.
# Esit genlikli, dogrusal fazli agirlik w[n] = exp(-j*pi*n*u_b) icin DTFT,
# u_b'ye kaydirilmis bir Dirichlet cekirdegidir: ana lob genisligi ~ 2/N (u ekseninde).
#
# Baz istasyonunun gercek anten dizisini bilmiyoruz; burada 8 SSB isinini 8 elemanli
# ULA'nin DFT isinlari olarak modelliyoruz (yatay duzlemde 8 yon). Olculen isin
# guclerini (sadece burst icindeki sira = isin numarasi) yanina koyuyoruz.
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 8
u = np.linspace(-1, 1, 2001)
ub = (2*np.arange(N) - (N-1)) / N           # 8 DFT isini, u = -7/8 ... +7/8


def af(ub_, w_taper=None):
    n = np.arange(N)
    w = np.exp(-1j*np.pi*n*ub_)
    if w_taper is not None:
        w = w * w_taper
    return np.abs(np.exp(1j*np.pi*np.outer(u, n)) @ w) / np.abs(np.sum(w_taper if w_taper is not None else np.ones(N)))


def main(files):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    th = np.degrees(np.arcsin(u))
    for b in range(N):
        ax[0].plot(th, 20*np.log10(af(ub[b]) + 1e-6), lw=1.2, label=f"isin {b}")
    ax[0].set_ylim(-35, 1); ax[0].set_xlim(-90, 90)
    ax[0].set_xlabel("aci theta (derece)"); ax[0].set_ylabel("|AF| (dB)")
    ax[0].set_title("8 elemanli ULA, 8 DFT isini: |DTFT{w[n]}|, omega = pi sin(theta)")
    ax[0].legend(ncol=4, fontsize=7)

    if files:
        P = []
        for fn in files:
            H = np.load(fn)["H"]
            P.append(10*np.log10(np.mean(np.abs(H)**2, axis=(0, 2))))
        P = np.array(P)
        P -= P.max(1, keepdims=True)
        ax[1].errorbar(np.arange(N), P.mean(0), yerr=P.std(0), fmt="o-", capsize=4)
        ax[1].set_xlabel("isin numarasi (burst icindeki sira)")
        ax[1].set_ylabel("ortalama guc (dB, en gucluye gore)")
        ax[1].set_title(f"Olculen isin gucleri, {len(files)} kayit")
        ax[1].set_xticks(range(N))
        print("Olculen isin gucleri (dB, ort +- std):")
        for b in range(N):
            print(f"  isin {b}: {P.mean(0)[b]:6.2f} +- {P.std(0)[b]:.2f}")
    # yan lob seviyesi ve ana lob genisligi
    a0 = 20*np.log10(af(0.0) + 1e-9)
    side = a0[np.abs(u) > 2/N].max()
    half = u[a0 > -3]
    print(f"Ana lob -3 dB genisligi (u'da): {half.max()-half.min():.3f}  "
          f"(~{np.degrees(2*np.arcsin((half.max()-half.min())/2)):.1f} derece, broadside)")
    print(f"En yuksek yan lob: {side:.1f} dB  (Dirichlet cekirdegi icin ~ -13 dB)")
    plt.tight_layout(); plt.savefig("fig_isin_deseni_dtft.png", dpi=150); plt.close()


if __name__ == "__main__":
    main(sys.argv[1:])
