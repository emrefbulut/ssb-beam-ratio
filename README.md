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
| `report_figs.py`, `rapor_sekil_2_3.py` | Produce figures of the report. |
| `a1_phase_stats.py` | Phase spread in the two cafes and the dormitory room. |
| `a2_idft_pdp.py` | Impulse response (power delay profile) from the IDFT of the channel. |
| `a3_lms_analysis.py` | LMS static-channel tracking and NLMS beam combining. |
| `b3_analiz.py` | Analysis of the 22 December records: detection test, phone reference, position sweep. Results in `b3_sonuclar.csv`. |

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
- Room with good signal (strongest beam 11 to 15 dB SNR, 22 December): deep metronome breathing at 30 cm was detected in 7 of 7 records (10, 15, 20 breaths/min). Largest error against the phone: 0.3 breaths/min.
- Room with weak signal (0.4 to 3.3 dB, 19 December): 1 of 4 metronome records was detected. A sleeping person was not detected.
- Position sweep at 10 breaths/min: detected in front and behind at 30 cm; not detected at the left and right side, at 60 cm and at 1 m (4 of 6 positions blind, one record each).
- Single-beam amplitude alone also detected the 7 records, with a lower mean z (5.4 against 8.9 for the ratios). In the weak-signal record only the ratios detected it (z = 6.0 against 1.6). The ratio did not remove the blind positions.
- All breathing records are deep breathing of one person. Normal breathing was not shown to work.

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
| `report_figs.py`, `rapor_sekil_2_3.py` | Rapordaki şekilleri üretir. |
| `a1_phase_stats.py` | İki kafe ve yurt odasındaki faz sapması. |
| `a2_idft_pdp.py` | Kanalın IDFT'sinden dürtü yanıtı (gecikme profili). |
| `a3_lms_analysis.py` | LMS ile statik kanal takibi ve NLMS ile ışın birleştirme. |
| `b3_analiz.py` | 22 Aralık kayıtlarının analizi: tespit testi, telefon referansı, konum taraması. Sonuçlar `b3_sonuclar.csv` içinde. |

Örnek komutlar yukarıdaki İngilizce bölümde. `known_freq.py` ve `report_figs.py` veri klasörünü `PLUTO_DATA` ortam değişkeninden okur. Verilmezse bulundukları klasöre bakar.

### Ana sonuçlar

- Boş odada (9 VF kaydı) tek ışın fazının sapması 2.83 rad (rastgele), ışın oranında ortalama 0.69 rad (x5.0; 20 Kasım Türk Telekom kaydında 0.24 rad).
- Vodafone PCI 606, 607 ve 608 aynı sitenin üç sektörü. 608 sektörü SSB 0, 2, 3, 6, 7; 607 sektörü SSB 4, 5 kullanıyor.
- Sinyali iyi olan oda (en güçlü ışın 11-15 dB SNR, 22 Aralık): 30 cm'de metronomla derin nefes 7 kaydın 7'sinde tespit edildi (10, 15, 20 nefes/dk). Telefona göre en büyük hata 0.3 nefes/dk.
- Sinyali zayıf olan oda (0.4-3.3 dB, 19 Aralık): 4 metronom kaydının 1'i tespit edildi. Uyuyan kişi tespit edilmedi.
- 10 nefes/dk ile konum taraması: önde ve arkada 30 cm'de tespit edildi; solda, sağda, 60 cm'de ve 1 m'de edilmedi (6 konumun 4'ü kör, her konumda tek kayıt).
- Sadece tek ışın genliği de 7 kaydı tespit etti, ama ortalama z daha düşük (5.4, oranlarda 8.9). Zayıf sinyalli kayıtta sadece oranlar tespit etti (z = 6.0, genlikte 1.6). Oran kör konumları ortadan kaldırmadı.
- Bütün nefes kayıtları tek kişinin derin nefesi. Normal nefeste çalıştığı gösterilmedi.

### Yapay zekâ kullanımı

Kodun ve analizin bir kısmında yapay zekâ asistanı kullandım. Bütün adımları kontrol ettim ve ne yaptıklarını biliyorum.
