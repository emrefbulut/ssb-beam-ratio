# Bilinen frekans testi: metronom hizi biliniyor. Her kanalin normalize Welch
# spektrumunda tam o frekanstaki gucu al, kanallar uzerinde ortala. Ayni istatistigi
# bos oda / uyku kayitlarinda ayni frekansta hesaplayip bos dagilim (null) kur.
import numpy as np, glob
from scipy import signal
import dsp_chain as dc
import os
U=os.path.join(os.environ.get('PLUTO_DATA', '.'), '')   # veri klasoru, varsayilan bu klasor
def spectra(fn, band=(0.1,0.5), hp=None):
    d=np.load(fn); H,T=d['H'],d['T']
    sos=signal.butter(2,band,btype='bandpass',fs=dc.FS,output='sos')
    S=[]
    def sp(x):
        _,y=dc.to_uniform_and_decimate(T,x); y=signal.sosfiltfilt(sos,y-np.mean(y))
        f,P=signal.welch(y,fs=dc.FS,nperseg=min(len(y),150),noverlap=75,nfft=2048)
        m=(f>=band[0])&(f<=band[1]); P=P/np.sum(P[m]); return f,P
    for i in range(8):
        f,P=sp(np.abs(np.mean(H[:,i,40:88],1))); S.append(P)
        for j in range(i+1,8):
            r=dc.pair_ratio(H,i,j)
            f,P=sp(np.abs(r)); S.append(P)
    return f,np.array(S)
def stat(f,S,bpm):
    m=np.abs(60*f-bpm)<=0.75
    return S[:,m].sum(1).mean()   # kanallar ortalamasi, +-0.75 bpm penceredeki guc payi
if __name__=='__main__':
    neg=sorted(glob.glob(U+'ratio_vf_20261218_23*_H.npz'))+sorted(glob.glob(U+'ratio_vf_20261219_00[0-2]*_H.npz'))
    pos={'085121':20,'085348':15,'085840':20,'090025':10}
    for band in [(0.1,0.5),(0.15,0.5)]:
        print('BANT',band)
        NS={b:[] for b in (10,15,20)}
        cache={}
        for fn in neg:
            f,S=spectra(fn,band); 
            for b in NS: NS[b].append(stat(f,S,b))
        for k,t in pos.items():
            f,S=spectra(U+f'ratio_vf_20261219_{k}_H.npz',band)
            v=stat(f,S,t); null=np.array(NS[t])
            z=(v-null.mean())/null.std()
            print(f'  {k} gercek {t}: deger {v:.4f}  null ort {null.mean():.4f} std {null.std():.4f} max {null.max():.4f}  z={z:+.2f}  null icinde sira: {np.mean(null>=v)*100:.0f}% buyuk')
