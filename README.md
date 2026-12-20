# Respiration sensing with 5G SSB beam ratio

Emre Bulut, Istanbul Medipol University, Electrical and Electronics Engineering

[English](#english) | [Türkçe](#türkçe)

---

## English

I try to measure breathing rate with a single ADALM-Pluto, using the SSB signals of commercial 5G base stations. The channel ratio of two SSB beams in the same burst cancels the random phase of the receiver.

### Requirements

Python 3, numpy, scipy, matplotlib. For recording, also pyadi-iio and an ADALM-Pluto connected to the computer.

```
pip install -r requirements.txt
```

The measurement data (`.npy`, `.npz`) is not in the repository because of its size.

### Files

| File | What it does |
|---|---|
| `beam_ratio.py` | Records, finds SSB bursts with the PSS, estimates the channel of each beam, computes beam ratios. Saves the result as `ratio_*_H.npz`. |
| `pss_scan.py` | Scans the three PSS sequences to find the strongest cell (NID2) and the frequency offset. |
| `sss_detect.py` | Finds the full cell ID (PCI) with the SSS. |
| `pbch_dmrs.py` | Finds the SSB indices with the PBCH DMRS. |
| `phase_stats.py` | Compares the circular standard deviation of single-beam phase and beam-ratio phase. |
| `dsp_chain.py` | Decimation, IIR band-pass filter (pole-zero plot), Welch spectrum, LMS. |
| `beam_pattern.py` | Plots the beam pattern as the DTFT of the weights and compares it with measured beam powers. |
| `known_freq.py` | Known-frequency test: power share at the metronome rate, compared with records without breathing. |
| `evaluate.py` | Evaluates metronome and position records: z-score, detection, rate error, blind-spot percentage; compares the ratio with single-beam amplitude. |
| `report_figs.py` | Produces the figures of the report. |

Example commands:

```
python beam_ratio.py vf --gain 54 --seconds 45 --keep --noraw
python sss_detect.py capture_vf_20261218_232902.npy vf
python pbch_dmrs.py capture_vf_....npy 2 608
python phase_stats.py ratio_vf_*_H.npz
python dsp_chain.py empty ratio_vf_20261218_23*_H.npz
python beam_pattern.py ratio_vf_20261218_23*_H.npz
python evaluate.py --data . --truth 085121=20,085840=20.08,090025=10.0 nefes_vf_*.txt
```

`known_freq.py` and `report_figs.py` read the data folder from the `PLUTO_DATA` environment variable. If it is not set, they use their own folder. Comments in the code are in Turkish.

### Main results

- In the empty room (9 VF records), the phase spread of a single beam was 2.83 rad (random) and of the beam ratio 0.69 rad on average (x5.0; 0.24 rad on 20 Nov Türk Telekom).
- Vodafone PCI 606, 607 and 608 are three sectors of the same site. Sector 608 uses SSB 0, 2, 3, 6, 7 and sector 607 uses SSB 4, 5.
- Slow, deep breathing at 10 breaths/min and 30 cm was detected: estimate 10.1, phone accelerometer 10.0, z = 4.9. With only single-beam amplitudes z = 1.6 (no detection), with only ratios z = 6.0.
- Faster breathing, normal breathing at 50 cm and a sleeping person were not detected (SNR 2 to 4 dB).

### Use of AI

I used an AI assistant for parts of the code and the analysis. I checked all the steps and I understand what they do.

---

## Türkçe

Tek bir ADALM-Pluto ile ticari 5G baz istasyonlarının SSB sinyallerinden nefes hızı ölçmeye çalışıyorum. Aynı burst içindeki iki SSB ışınının kanal oranı, alıcının rastgele fazını yok ediyor.

### Gerekenler

Python 3, numpy, scipy, matplotlib. Kayıt almak için ayrıca pyadi-iio ve bilgisayara bağlı bir ADALM-Pluto.

```
pip install -r requirements.txt
```

Ölçüm verileri (`.npy`, `.npz`) boyutları nedeniyle repoda yok.

### Dosyalar

| Dosya | Ne yapar |
|---|---|
| `beam_ratio.py` | Kayıt alır, PSS ile SSB burstlerini bulur, her ışının kanalını kestirir, ışın oranlarını hesaplar. Sonucu `ratio_*_H.npz` olarak kaydeder. |
| `pss_scan.py` | Üç PSS dizisini tarayarak en güçlü hücreyi (NID2) ve frekans kaymasını bulur. |
| `sss_detect.py` | SSS ile tam hücre kimliğini (PCI) bulur. |
| `pbch_dmrs.py` | PBCH DMRS ile SSB indekslerini bulur. |
| `phase_stats.py` | Tek ışın fazı ile ışın oranı fazının dairesel standart sapmasını karşılaştırır. |
| `dsp_chain.py` | Seyreltme, IIR bant geçiren filtre (kutup-sıfır grafiği), Welch spektrumu, LMS. |
| `beam_pattern.py` | Işın desenini ağırlıkların DTFT'si olarak çizer, ölçülen ışın güçleriyle karşılaştırır. |
| `known_freq.py` | Bilinen frekans testi: metronom hızındaki güç payı, nefes olmayan kayıtlarla karşılaştırılır. |
| `evaluate.py` | Metronom ve konum kayıtlarını değerlendirir: z skoru, tespit, hız hatası, kör nokta yüzdesi; oran ile tek ışın genliğini karşılaştırır. |
| `report_figs.py` | Rapordaki şekilleri üretir. |

Örnek komutlar yukarıdaki İngilizce bölümde. `known_freq.py` ve `report_figs.py` veri klasörünü `PLUTO_DATA` ortam değişkeninden okur. Verilmezse bulundukları klasöre bakar.

### Ana sonuçlar

- Boş odada (9 VF kaydı) tek ışın fazının sapması 2.83 rad (rastgele), ışın oranında ortalama 0.69 rad (x5.0; 20 Kasım Türk Telekom kaydında 0.24 rad).
- Vodafone PCI 606, 607 ve 608 aynı sitenin üç sektörü. 608 sektörü SSB 0, 2, 3, 6, 7; 607 sektörü SSB 4, 5 kullanıyor.
- 30 cm'de, 10 nefes/dk yavaş ve derin nefes tespit edildi: tahmin 10.1, telefon ivmeölçeri 10.0, z = 4.9. Sadece tek ışın genliğiyle z = 1.6 (tespit yok), sadece oranla z = 6.0.
- Daha hızlı nefes, 50 cm'de normal nefes ve uyuyan kişi tespit edilemedi (SNR 2 ile 4 dB).

### Yapay zekâ kullanımı

Kodun ve analizin bir kısmında yapay zekâ asistanı kullandım. Bütün adımları kontrol ettim ve ne yaptıklarını biliyorum.
