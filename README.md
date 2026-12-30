# EntroSketch: Fixed-Memory Byte-Payload Anomaly Detection and Finite-Sample Pure-Noise Screening via Multi-Order Entropy Sketches

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25795211.svg)](https://doi.org/10.5281/zenodo.25795211)

**Pembelajaran Aliran *Byte* Bermemori Tetap $`O((C+1)KM)`$ dengan *Exact Per-Table 2-Hash Document LOO*, *Size-Matched Split-Sample MDL Pure-Noise Guard*, Kalibrasi *Prequential Online SGD*, dan *Zero-Regex Context-Triggered Entropy Masking***

---

## Abstrak

Klasifikasi berbasis kompresi per-kelas waktu-linear $`O(N)`$ telah mapan sejak model bahasa PPM awal (Frank dkk. 2000; Marton dkk. 2005) hingga kompresor kamus `zstd` modern (Zest 2022; LFTC 2025), namun sketsa *byte* *streaming* bermemori tetap masih menghadapi tiga kendala praktis: (1) kalibrasi multi-orde bebas kebocoran tanpa menyisihkan data latih atau membangun ulang kamus; (2) uji *noise* murni sampel-hingga yang tahan terhadap ketimpangan kelas maupun non-normalisasi Count-Min ($`\sum_b P_k \neq 1`$); serta (3) saturasi tabel $`n`$-gram akibat token acak berentropi tinggi (`JSESSIONID`, UUID, token CSRF) pada lalu lintas jaringan nyata (Hadziosmanovic dkk. 2012) tanpa aturan regex spesifik protokol.

Berlandaskan sketsa $`n`$-gram Count-Min (Cormode & Muthukrishnan 2005; Talbot & Osborne 2007; Goyal dkk. 2012) dan uji homogenitas kompresi *split-sample* (Ryabko dkk. 2017), dokumen ini merumuskan **EntroSketch**, pembelajar aliran *byte* bermemori tetap $`O((C+1) K M)`$ yang independen dari $`N`$ dengan pembaruan inkremental $`O(1)`$ per *byte* (`partial_fit`):
1. **Additive 2-Hash Count-Min Multi-Order PPM + Exact Per-Table Document LOO & Warm Prequential Online SGD:** memilih Count-Min aditif standar alih-alih *Conservative Update* (CM-CU) mempertahankan keterbalikan aditif sehingga pengurangan per tabel sebelum operasi $`\min`$ merekonstruksi keadaan LOO eksak ($`P_k^{\text{LOO}} \in (0, 1]`$) untuk kalibrasi LLR multi-orde bebas bocor—**menyamai akurasi luring CM-CU 5-fold CV dari 1 lintasan sketsa saja** (dan menang 7/7 ablasi atas CM-CU + 10% holdout: `+0.07%` hingga `+14.66%`)—dilengkapi *warm-started prequential online SGD* (`online_calibrate=True`) saat `partial_fit`.
2. **Size-Matched Split-Sample MDL Pure-Noise Guard (Teorema 1):** memperluas uji tabel kontingensi biner Ryabko dkk. (2017) ke penghematan bit kontinu berukuran setara dengan kalibrasi Student-$`t`$ Welch--Satterthwaite (inversi kuantil fungsi beta tak-lengkap eksak, $`n_{\min} \ge 18 \Rightarrow m \ge 9`$), dijalankan **sebelum** alokasi sketsa penuh, dengan ekspektasi nol identik ($`\mathbb{E}[\overline{\Delta H}_k \mid \{\tilde{\mathcal{S}}_c\}] \equiv 0`$) dan dibuktikan secara empiris mencegah inflasi *false positive* kemencengan `7--9%` yang muncul saat memakai data mayoritas tak-seimbang (praktisi 99/1 bersinyal diketahui juga dapat mengatur `mdl_gate=False`).
3. **Zero-Regex Context-Triggered Entropy Masking & Log-Sum-Exp Anomaly Pooling:** mempelajari prefiks normal berentropi kondisional tinggi ($`H(B \mid \text{ctx}_K) \ge 3.5`$ bit, ambang *a priori* teori informasi) murni dari *byte* latih normal untuk meringkas token acak/UUID ke satu *byte* sentinel (`0xFE`) tanpa aturan regex—mendongkrak ROC-AUC anomali 61.065 request HTTP CSIC 2010 mentah dari `0.7115` menjadi **`0.9648`** hanya dalam **10 MiB RAM** (`33.8 us/req`)—dipadukan dengan *Log-Sum-Exp window pooling* ($`\tau=0.5`$) yang memangkas korelasi bias panjang hampir separuh.
4. **Adaptor Numerik & Gelombang 1D *Best-Effort* (Lampiran A):** *10-way disjoint Dual-Grid Quantile Byte Codec* dan *delta-bytes* berpenjaga nol-MAD dipisahkan ke Lampiran A agar badan utama makalah fokus penuh pada aliran teks, log, dan jaringan.

---

## 1. Gambaran Arsitektur

```mermaid
flowchart TD
    X["Raw Byte Stream x (UTF-8 / HTTP / Logs / Binary)"] --> SER["1. Ingestion / Optional Mask (Raw Bytes or App. A Codecs)"]
    SER --> MDL{"2. Split-Sample MDL Test (Welch-Satterthwaite Student-t, Free Half-Sketches)"}
    MDL -->|"No Signal (Pure Noise)"| STOP["Skip All Full & Bg Sketches -> Return Class Priors (1/1000 Real Permuted FP)"]
    MDL -->|"Signal Detected"| SK["3. Full 2-Hash Count-Min Multi-Order PPM (Orders 0..K, O((C+1)KM))"]
    SK --> BG["Background Sketch (Pooled All Classes)"]
    SK --> CLS["Per-Class Sketches c = 1..C (N-Independent, partial_fit)"]
    BG --> LOO["4. Exact Per-Table 2-Hash Doc-LOO -> Multi-Order LLR Head (+ Prequential SGD)"]
    CLS --> LOO
    BG --> ANOM["5. Unsupervised Anomaly Score (Context Mask + Global/LSE Window BPB)"]
```

---

## 2. Hasil Eksperimen Utama (Algoritma Terpadu & Baseline Modern)

*Lingkungan pengujian:* AMD Ryzen 5 PRO 3500U (4C/8T, 14 GiB RAM, Linux), Python 3.13.13, NumPy 2.5.3, SciPy 1.18.1, `scikit-learn` 1.9.1, `LightGBM` 4.7.0, `libzstd` 1.6.0 C-native, C++ `Vowpal Wabbit` 9.11.9, dan C++ `FastText` (`-O3 -march=native`, 8T). Bahasa runtime dilabeli eksplisit di seluruh tabel.

### 2.1 20 Newsgroups 20-Kelas Penuh (`N = 18.846`, Tanpa Header/Footer/Kutipan)

| Metode (Seluruh 20 Kelas) | Runtime | RAM Model | Akurasi Uji | Waktu Fit | Waktu Pred |
|---|---|---:|---:|---:|---:|
| Per-Class `zlib(zdict)` (32 KiB/kls) | Py / C zlib | 0.6 MiB | 42.70% | 0.20s | 25.50s |
| Per-Class `zstd` Dict (110 KiB/kls) | Native C `libzstd` | 2.15 MiB | 53.44% | 2.78s | 2.65s |
| `Zest` Telescoping `zstd` (16/64/110K) + LR | C `libzstd` + Py | 3.71 MiB | 54.33% | 23.66s | 7.93s |
| `Vowpal Wabbit` (1-pass, `b=22`, logistic, 2g) | Native C++ VW | 64 MiB | 63.24% | **1.31s** | 0.25s |
| `FastText` (1-pass / 25-ep, subword 3-5g) | Native C++ (8T) | 127.8 MiB | 9.63% / 68.91% | 7.36 / 29.64s | 0.80s |
| Tuned `HashVec(char 1-5g)+SGD(hinge, 1e-5)` | Py / Cython | 80 MiB | 65.94% | 255.54s | 16.56s |
| `Hashed Char N-Gram (1-5g, 2^18)+LinearSVC` | Py / Cython | 40 MiB | 69.38% | 134.55s | 10.08s |
| **EntroSketch (`K=5, b=16`, 1-pass sketches)** | Native Rust (8T) | 105 MiB | **70.31%** | 25.26s | 7.30s |
| **EntroSketch (`K=5, b=17`, 1-pass sketches)** | Native Rust (8T) | 210 MiB | **70.61%** | 30.79s | 12.96s |
| Multi-pass `Vowpal Wabbit` (5-pass, `b=22`, 1g+L2) | Native C++ VW | 64 MiB | 71.07% | 3.48s | **0.14s** |
| Offline `WordTFIDF(30k, 1-2g)+LogReg` | Py / Cython | ~5 MiB | **72.07%** | 58.33s | 2.72s |

### 2.2 Ablasi 7/7 Lengkap: Count-Min Aditif + Exact LOO (1 Lintasan) vs. CM-CU (10% Holdout & 5-Fold CV)

| Dataset & Lebar Sketsa | **Add-CM + Exact LOO (1p)** | Add-CM + 10% | CM-CU + 10% | CM-CU + 5-Fold CV (6p) | LOO vs. 10% / 5-CV |
|---|---:|---:|---:|---:|---:|
| 20NG 6-cls (`N=300, b=16`) | 69.33% | 56.00% | 54.67% | **72.00%** | +14.66% / -2.67% |
| 20NG 6-cls (`N=600, b=16`) | **68.00%** | 64.67% | 65.33% | 64.67% | +2.67% / +3.33% |
| 20NG 6-cls (`N=5.851, b=15`, ketat) | 87.29% | 84.48% | 84.89% | **87.70%** | +2.40% / -0.41% |
| 20NG 6-cls (`N=5.851, b=16`) | 87.90% | 86.06% | 86.47% | **88.93%** | +1.43% / -1.03% |
| 20NG 6-cls (`N=5.851, b=17`) | 87.63% | 87.49% | 87.56% | **87.90%** | +0.07% / -0.27% |
| CSIC 2010 (`N=2.000, b=15`, ketat) | **94.80%** | 82.40% | 82.80% | **94.80%** | +12.00% / 0.00% |
| CSIC 2010 (`N=2.000, b=16`) | **96.00%** | 85.40% | 85.40% | 95.80% | +10.60% / +0.20% |

### 2.3 Ringkasan Lintas-Domain (CSIC 2010, Covariate Shift, Diagnostik BGL, & Audit FWER)

| Benchmark | Baselines | **EntroSketch (Terpadu)** | Temuan Kunci |
|---|---|---|---|
| **CSIC 2010 HTTP** (Sup, 10k) | `zstd`: 77.6% \| VW-char(1p/5p): 94.2/98.1% \| FT-25ep: 97.9% \| **`SVC`: 98.4%** | **97.04%** (`3.18s` / `0.24s` Rust) | `+2.9%` vs 1-pass char-VW; 1-pass vs 25-ep FastText |
| **CSIC 2010 HTTP** (Anom, 61k) | `len`: 0.711 \| `zstd`: 0.878* \| `zlib`: 0.873* \| `Markov-5`: 0.928* | **0.9648*** (`b=17`, 10 MiB) / `0.9461*` (10k) | Zero-param auto-gated mask (`33.8 us/req`) |
| **CSIC Covariate Shift** (`GET->POST`) | HashSGD: `76.5%` \| Beku: `92.5%` \| VW-char: `96.7%` (`96.0%` POST) | **94.80%** (**96.28%** POST, `b=16`) | *Warm SGD* pimpin B1--B3 & POST (`+2.3%` vs beku) |
| **Diagnostik BGL Logs** (2k, 5-seed) | `len`: 0.550 \| `zlib`: 0.902 \| OCSVM: 0.936 \| **`zstd*`: 0.968** | `0.9275` (BPB global, 5 MiB) / `0.883` (LSE) | Batas transfer: auto-mask temukan `-M0-N`/`-M1-N`; krono drift `0.35--0.58` |
| **IID 5-Batch `partial_fit`** | 20% awal -> 4x 20% batch (tanpa riwayat) | CSIC (`b=16`): `90.9%` -> **`92.95%`** \| 20NG (`b=18`): `84.55%` -> **`85.58%`** | *Warm prequential SGD* konsisten naik tanpa *cold-start* |
| **Log-Sum-Exp Pooling** (`tau=0.5`) | `max`: bias `+0.385` \| naif `n_eff`: `-0.827` | **Bias `+0.206`**, **AUC `1.0000`** | Pangkas korelasi panjang hampir separuh |
| **Real LogHub Apache Logs** (2k, 5-seed) | `len`: 0.054 \| `zlib`: 0.946 \| `zstd`/OCSVM: 1.000 | **1.0000 +/- 0.0000** (all 3 pools, 5 MiB) | Severity stripped; beats `zlib` by `+0.054` |
| **Audit Masker (Per-Trigger Alphabet + Length)** | JSON+UUID (`b=15`, terkunci) & Prosa 20NG | `b64_in_hex_trace`: `0.4640` -> **`1.0000`** \| wrong-len hex: **`1.0000`** | Titik buta Base64url tertutup; prosa alami tetap 1.445 pemicu |
| **FWER Permutasi Nyata** (1.000 uji) | Nominal `<= 0.58%` \| Macro-Full tak-seimbang: `7--9/100 FP` | **1/1.000 FP (0.10%, CI `<= 0.56%`)** | *Equal-size* cegah inflasi kemencengan `7--9%` |
| **Raw Binary Protocols** (4 cls) | `gzip+kNN` (550): 62.0% | **99.83%** (`0.35s` Rust) | 5-seed: **99.90% +/- 0.08%** |
| **Batas Lokal: Byte 5 $`\oplus`$ Byte 45** | Model interaksi non-linear global: 100.0% | **50.6%** (batas konteks-$`K`$) | Batas paritas non-lokal |

*(Hasil adaptor tambahan **Dual-Grid Quantile** pada Spambase/Magic/Adult dan **Delta-Bytes** pada UCR `ECG5000` dipaparkan lengkap di **Lampiran A** makalah.)*

---

## 3. Paritas 4-Desimal Python vs. Native Pure-Rust (Isolasi Percepatan Implementasi)

| Benchmark Kanonis | Param | Metrik Py / Rust | Fit Py -> Rust | Pred Py -> Rust | Percepatan |
|---|---|---|---|---|---|
| **Raw Binary Protocols** (4 cls, `N=2.4k`) | `K=4, b=17` | **99.83% / 99.83%** | `0.840s` -> **`0.345s`** | `110.4ms` -> **`20.7ms`** | **2.4x / 5.3x** |
| **Real 20 Newsgroups UTF-8** (6 cls, `N=5.85k`) | `K=5, b=19` | **87.97% / 87.97%** | `42.004s` -> **`9.084s`** | `5.955s` -> **`0.900s`** | **4.6x / 6.6x** |
| **1D Waveforms Delta-Bytes** (4 cls, `N=2k`, Lamp. A) | `K=4, b=17` | **96.00% / 96.00%** | `3.729s` -> **`0.702s`** | `434.4ms` -> **`48.7ms`** | **5.3x / 8.9x** |
| **Real Spambase Dual-Grid** (`N=4.6k, P=57`, Lamp. A) | `K=4, b=18` | **90.96% / 90.96%** | `10.991s` -> **`1.766s`** | `1061.3ms` -> **`89.8ms`** | **6.2x / 11.8x** |
| **HTTP Length-Matched Anomaly** (`2k` / `800`) | `K=5, b=17` | **1.0000 / 1.0000** | `0.721s` -> **`0.218s`** | `70.9ms` -> **`7.6ms`** | **3.3x / 9.3x** |
| **1D Signal Glitch Anomaly** (`1k` / `500`, Lamp. A) | `K=4, b=17` | **0.9989 / 0.9989** | `1.019s` -> **`0.172s`** | `185.8ms` -> **`10.7ms`** | **5.9x / 17.3x** |

---

## 4. Keterbatasan Jujur & Berkas
1. **Konstanta Memori Per Kelas (`21x--42x` vs. TF-IDF Luring):** meski konstan terhadap $`N`$, `16KM` per kelas memakan `105--210 MiB` pada 20 kelas (vs. `~5 MiB` `WordTFIDF+LogReg` dan `2.15 MiB` `zstd`) dan melebihi `1 GiB` untuk $`C \ge 100`$.
2. **Titik Buta Base64url, Prosa Alami, & Stempel Waktu Tanpa Prefiks:** $`\Sigma_{\text{tok}} = \texttt{[0-9A-Za-z\_-]}`$ identik dengan alfabet Base64url (`0.4640` AUC bila muatan disembunyikan eksklusif dalam token), memicu berlebih pada prosa alami (`1.445` pemicu di 20NG mentah), dan tidak menutupi stempel waktu tanpa prefiks (seperti BGL byte-0 Unix epoch/mikrodetik, tempat BPB global mengalahkan jendela lokal dan *drift* 6 bulan menjatuhkan seluruh detektor statis secara kronologis).
3. **Daya Sinyal Lemah Timpang:** $`n_{\min} \ge 18`$ dan *subsampling* setara menukar daya deteksi ekstrem (`1/20` di CSIC 99/1) demi mencegah inflasi *false positive* kemencengan `7--9%`; gunakan `mdl_gate=False` atau uji Fisher-eksak pada sistem keamanan 99/1 bersinyal diketahui.
4. **Konstanta Algoritmik & Horison Lokal:** di Python yang sama, fit EntroSketch `~6.7x` lebih lambat dari `WordTFIDF+LogReg` (`6.28s`), dan konteks lokal terbatas maksimal $`K`$ byte (`50.6%` pada XOR jarak jauh).

- Paper Bahasa Inggris: [entrosketch.tex](./entrosketch.tex) / [entrosketch.pdf](./entrosketch.pdf)
- Paper Bahasa Indonesia: [entrosketch_id.tex](./entrosketch_id.tex) / [entrosketch_id.pdf](./entrosketch_id.pdf)
- Sitasi GitHub/Zenodo: [CITATION.cff](./CITATION.cff)
- Kode Referensi & Reproduksi: [code/entrosketch.py](./code/entrosketch.py), [code/repro_multiseed.py](./code/repro_multiseed.py), [code/bench_entrosketch.py](./code/bench_entrosketch.py)
- DOI Zenodo Resmi: [https://doi.org/10.5281/zenodo.25795211](https://doi.org/10.5281/zenodo.25795211)
