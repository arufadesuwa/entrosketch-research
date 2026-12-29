# EntroSketch: Linear-Time Byte-Stream Learning and Anomaly Detection via Multi-Order Entropy Context Sketches

**Pembelajaran Berbasis Kompresi Bebas-Skema dalam Waktu Linear $`O(N)`$ dengan *Exact Per-Table 2-Hash Document LOO*, *Exact Student-$`t`$ Split-Sample MDL Pure-Noise Guard*, *10-Way Disjoint Dual-Grid Quantile Tile Coding*, *Zero-Regex Context-Triggered Entropy Masking*, dan *Log-Sum-Exp Window Pooling***

---

## Abstrak

Klasifikasi berbasis kompresi per-kelas waktu-linear $`O(N)`$ telah mapan sejak model bahasa PPM awal (Frank dkk. 2000; Marton dkk. 2005) hingga kompresor kamus modern (Zest 2022; LFTC 2025), namun sketsa *byte* *streaming* bermemori tetap masih menghadapi empat kendala praktis: (1) kalibrasi multi-orde bebas kebocoran tanpa menyisihkan subset validasi atau merusak linearitas sketsa; (2) uji *noise* murni sampel-hingga yang tahan terhadap ketimpangan kelas ekstrem sekaligus non-normalisasi Count-Min ($`\sum_b P_k \neq 1`$); (3) saturasi tabel $`n`$-gram akibat token acak berentropi tinggi (`JSESSIONID`, UUID, token CSRF) pada lalu lintas jaringan nyata (Hadziosmanovic dkk. 2012) tanpa aturan regex spesifik protokol; serta (4) kebutaan metrik terhadap angka kontinu pada rekaman operasional campuran.

Berlandaskan sketsa $`n`$-gram Count-Min (Cormode & Muthukrishnan 2005; Talbot & Osborne 2007; Goyal dkk. 2012), uji homogenitas kompresi *split-sample* (Ryabko dkk. 2017), dan *CMAC / tile coding* (Albus 1975; Sutton & Barto 2018), dokumen ini merumuskan **EntroSketch**, mesin aliran *byte* bermemori tetap $`O((C+1) K M)`$ yang independen dari $`N`$ dengan pembaruan sketsa inkremental $`O(1)`$ per *byte* (`partial_fit`):
1. **Additive 2-Hash Count-Min Multi-Order PPM + Exact Per-Table Document LOO:** memilih Count-Min aditif standar alih-alih *Conservative Update* (CM-CU) mempertahankan keterbalikan aditif sehingga pengurangan per tabel sebelum operasi $`\min`$ merekonstruksi keadaan LOO eksak ($`P_k^{\text{LOO}} \in (0, 1]`$) untuk kalibrasi LLR multi-orde bebas kebocoran, sekaligus mendukung `partial_fit` $`O(1)`$/*byte* tanpa membangun ulang kamus.
2. **Exact Student-$`t`$ Size-Matched Split-Sample MDL Pure-Noise Guard (Teorema 1):** memperluas uji tabel kontingensi biner Ryabko dkk. (2017) ke penghematan bit kontinu berukuran setara dengan inversi kuantil fungsi beta tak-lengkap Student-$`t`$ Welch--Satterthwaite eksak ($`n_{\min} \ge 18 \Rightarrow m \ge 9`$), dijalankan **sebelum** alokasi sketsa penuh, dengan ekspektasi nol identik ($`\mathbb{E}[\overline{\Delta H}_k \mid \{\tilde{\mathcal{S}}_c\}] \equiv 0`$) pada sembarang ketimpangan kelas maupun non-normalisasi Count-Min.
3. **Zero-Regex Context-Triggered Entropy Masking & Log-Sum-Exp Anomaly Pooling:** menjawab langsung saturasi sketsa pada lalu lintas nyata dengan mempelajari prefiks normal berentropi kondisional tinggi ($`H(B \mid \text{ctx}_K) \ge 3.5`$ bit) murni dari *byte* latih normal tanpa regex—mendongkrak ROC-AUC anomali 61.065 request HTTP CSIC 2010 mentah dari `0.7115` menjadi **`0.9616`** hanya dalam **15 MiB RAM** (`33.8 us/req`) sambil mempertahankan **`1.0000` AUC** pada serangan Base64 dan SQLi/XSS di dalam *cookie*—dipadukan dengan *Log-Sum-Exp window pooling* ($`\tau=0.5`$) yang memangkas korelasi bias panjang hampir separuh.
4. **Adaptor Rekaman Campuran *Best-Effort* (Sekunder):** *10-way disjoint Dual-Grid Quantile Byte Codec* dan *delta-bytes* berpenjaga nol-MAD agar satu mesin *byte* terpadu tetap mulus saat menjumpai angka kontinu dan sinyal 1D (bukan sebagai penantang GBDT tabular bersih atau klasifier deret waktu khusus).

---

## 1. Gambaran Arsitektur

```mermaid
flowchart TD
    X["Raw Input x (Bytes / UTF-8 Text / 1D Signal / JSON / Tabular)"] --> SER["1. Universal Byte Codec (Raw / Guarded Delta-Bytes / 10-Way Disjoint Dual-Grid QN)"]
    SER --> MDL{"2. Split-Sample MDL Test (Exact Student-t, Free Half-Sketches First)"}
    MDL -->|"No Signal (Pure Noise)"| STOP["Skip All Full & Bg Sketches -> Return Class Priors (1/1000 Real Permuted FP)"]
    MDL -->|"Signal Detected"| SK["3. Full 2-Hash Count-Min Multi-Order PPM (Orders 0..K, O((C+1)KM))"]
    SK --> BG["Background Sketch (Pooled All Classes)"]
    SK --> CLS["Per-Class Sketches c = 1..C (N-Independent, partial_fit)"]
    BG --> LOO["4. Exact Per-Table 2-Hash Doc-LOO -> Multi-Order LLR Calibrator"]
    CLS --> LOO
    BG --> ANOM["5. Unsupervised Anomaly Score (Context-Triggered Masking + Global/LSE Window BPB)"]
```

---

## 2. Formulasi Matematis Inti

### 2.1 Streaming 2-Hash Count-Min Multi-Order PPM
Untuk tiap kelas $`c \in \{1,\dots,C\}`$ dan model latar $`\text{bg}`$, disimpan histogram eksak orde-0 (256 entri) serta *2-Hash Count-Min Sketch* berukuran tetap $`M = 2^b`$ untuk orde $`k = 1 \dots K`$:

```math
\hat{c}(\text{ctx}_k) = \min\!\big(T_1^{(k)}[h_1(\text{ctx}_k)],\; T_2^{(k)}[h_2(\text{ctx}_k)]\big), \qquad \hat{c}(\text{ctx}_k, b_t) = \min\!\Big(\hat{c}(\text{ctx}_k),\; \min_{r \in \{1,2\}} P_r^{(k)}[g_r(\text{ctx}_k, b_t)]\Big)
```

Pseudo-probabilitas rekursif dari dasar seragam $`P_{-1}(b) = \frac{1}{256}`$ adalah:

```math
P_{c, k}(b_t \mid \text{ctx}_k) = \frac{\hat{c}_c(\text{ctx}_k, b_t) + \alpha_k \, P_{c, k-1}(b_t \mid \text{ctx}_{k-1})}{\hat{c}_c(\text{ctx}_k) + \alpha_k}, \qquad \text{bpb}_{c, k}(x) = \begin{cases} \dfrac{1}{L - k} \displaystyle\sum_{t=k}^{L-1} -\log_2 P_{c, k}(b_t \mid \text{ctx}_k), & L > k \\[8pt] \text{bpb}_{c, k-1}(x), & L \le k \end{cases}
```

**Akuntansi RAM konkret:** satu sketsa memakan $`4 K M \times 4`$ byte. Pada $`K=5`$, satu sketsa berukuran **5 MiB** ($`b=16`$), **10 MiB** ($`b=17`$), **20 MiB** ($`b=18`$), atau **40 MiB** ($`b=19`$). Dengan demikian, 6 kelas + 1 latar hanya memakan **35--70 MiB** pada $`b=16\text{--}17`$, dan seluruh 20 kelas + 1 latar pada 20 Newsgroups memakan **105--210 MiB** pada $`b=16\text{--}17`$. Karena sketsa paruh MDL dibebaskan **sebelum** alokasi sketsa penuh, puncak RAM tidak pernah melampaui $`(C+1)\cdot 16 K M`$ byte.

### 2.2 Exact Per-Table 2-Hash Document LOO & Exact Student-$`t`$ Split-Sample MDL
Pengurangan LOO dokumen dilakukan **per tabel sebelum operasi $`\min`$** lalu dijepit agar $`\hat{c}^{\text{LOO}}(\text{ctx}_k, b_t) \le \hat{c}^{\text{LOO}}(\text{ctx}_k)`$ dan $`P_k^{\text{LOO}} \in (0, 1]`$ berlaku tanpa syarat:

```math
\begin{aligned}
\hat{c}^{\text{LOO}}(\text{ctx}_k) &= \min_{r \in \{1, 2\}} \max\!\Big(0,\; T_r^{(k)}[h_r(\text{ctx}_k)] - n_{x_i, r}^{(c)}\big(h_r(\text{ctx}_k)\big)\Big) \\
\hat{c}^{\text{LOO}}(\text{ctx}_k, b_t) &= \min\!\left(\hat{c}^{\text{LOO}}(\text{ctx}_k),\; \min_{r \in \{1, 2\}} \max\!\Big(0,\; P_r^{(k)}[g_r(\text{ctx}_k, b_t)] - n_{x_i, r}^{(p)}\big(g_r(\text{ctx}_k, b_t)\big)\Big)\right)
\end{aligned}
```

Untuk uji *noise* murni ($`n_{\min} \ge 18 \Rightarrow m = \min(\lfloor n_{\min}/2\rfloor, \max(9, \lfloor 2000/C \rfloor)) \ge 9`$), sketsa paruh $`\tilde{\mathcal{S}}_c`$ dilatih pada $`\mathcal{D}_{\text{fit}, c}`$ dan dinilai pada $`\mathcal{D}_{\text{val}, c}`$ yang independen ketat, lalu langsung dibebaskan:

```math
\Delta H_{i, k} = \left(\frac{1}{C - 1}\sum_{c' \neq y_i} \widetilde{\text{bpb}}_{c', k}(x_i)\right) - \widetilde{\text{bpb}}_{y_i, k}(x_i), \qquad \mathrm{SE}_{\text{strat}, k} = \sqrt{\frac{1}{C^2 m}\sum_{c=1}^C s_{c,k}^2}, \qquad \nu_k = (m - 1)\frac{\left(\sum_{c=1}^C s_{c,k}^2\right)^2}{\sum_{c=1}^C s_{c,k}^4}
```

Hipotesis nol ditolak jika ada orde $`k`$ dengan $`\overline{\Delta H}_k > 10^{-4}`$ dan $`z_k > t_{1-\alpha_{\text{ord}}, \nu_k}`$ (inversi eksak fungsi beta tak-lengkap, $`\alpha_{\text{ord}} = 1 - \Phi(3.1) \approx 0.000968`$, FWER target $`\le 0.58\%`$). Di bawah $`H_0`$, $`\mathbb{E}[\overline{\Delta H}_k \mid \{\tilde{\mathcal{S}}_c\}] \equiv 0`$ berlaku **identik** untuk sembarang ketimpangan kelas maupun non-normalisasi Count-Min ($`\sum_b P_k \neq 1`$).

### 2.3 Context-Triggered Entropy Masking & Log-Sum-Exp Anomaly Pooling
- **Zero-Regex Context-Triggered Entropy Masking:** dari maksimal 3.000 dokumen latih normal pertama, setiap prefiks $`K`$-byte `ctx` dengan frekuensi $`\ge 30`$, entropi Shannon kondisional $`H(B \mid \text{ctx}) \ge 3.5`$ bit, dan $`\ge 95\%`$ lanjutan berupa karakter token $`\Sigma_{\text{tok}} = \texttt{[0-9A-Za-z\_-]}`$ didaftarkan ke himpunan pemicu $`\mathcal{T}`$. Saat pelatihan dan skoring, hanya rangkaian kontinu *byte* di dalam $`\Sigma_{\text{tok}}`$ tepat setelah $`\text{ctx} \in \mathcal{T}`$ yang diringkas menjadi satu sentinel `0xFE`. Muatan Base64 acak di jalur URL terstruktur tidak pernah dipicu, dan injeksi SQLi/XSS di dalam `JSESSIONID=` langsung memutus rangkaian begitu menyentuh karakter di luar $`\Sigma_{\text{tok}}`$.
- **Global + Localized Anomaly Score dengan Log-Sum-Exp Pooling:** dengan $`w_{\text{eff}} = \min(w, L)`$ dan rata-rata jendela $`\bar{s}_r = \frac{1}{w_{\text{eff}}}\sum_{t=r}^{r+w_{\text{eff}}-1} s_t`$:

```math
A(x) = \frac{1}{2}\left(\frac{1}{L}\sum_{t=0}^{L-1} s_t\right) + \frac{1}{2}\mathrm{Pool}(\{\bar{s}_r\}), \qquad \mathrm{Pool}_{\mathrm{LSE}}(\{\bar{s}_r\}) = \tau \ln\!\left(\frac{1}{N_w}\sum_{r=0}^{N_w - 1} e^{\bar{s}_r / \tau}\right)
```

---

## 3. Hasil Eksperimen Utama (Algoritma Terpadu & Baseline Sepadan)

*Lingkungan pengujian:* AMD Ryzen 5 PRO 3500U (4C/8T, 14 GiB RAM, Linux), Python 3.13.13, NumPy 2.5.3, SciPy 1.18.1, `scikit-learn` 1.9.1, `LightGBM` 4.7.0. **Seluruh angka Python dan Rust menjalankan algoritma Bagian 2 yang identik** pada pembagian 75%/25% terstratifikasi ketat.

### 3.1 20 Newsgroups 20-Kelas Penuh (`N = 18.846`, Tanpa Header/Footer/Kutipan)

| Metode (Seluruh 20 Kelas) | RAM Model | Akurasi Uji | Waktu Fit | Waktu Pred |
|---|---:|---:|---:|---:|
| Per-Class `zlib(zdict)` ($`O(N)`$, 32 KiB/kelas) | 0.6 MiB | 42.70% | 0.20s | 25.50s |
| Tuned `HashVec(char 1-5g)+SGD(hinge, 1e-5)` | 80 MiB | 65.94% | 255.54s | 16.56s |
| **EntroSketch (`K=5, b=16`, Rust)** | **105 MiB** | **70.31%** | **25.26s** | 7.30s |
| **EntroSketch (`K=5, b=17`, Rust)** | 210 MiB | **70.61%** | 30.79s | 12.96s |
| Offline `WordTFIDF(30k, 1-2g)+LogReg` | ~5 MiB | **72.07%** | 58.33s | **2.72s** |

### 3.2 Skala $`O(N)`$ & Kurva Pareto 5-Seed (`seeds=0..4`) pada 6-Kelas 20 Newsgroups (`N = 5.851`)

| Ukuran ($`N_{\text{tr}} / N_{\text{te}}`$) | `gzip + kNN` ($`O(N^2)`$) | Py / Rust (`seed=42`) | **Rust 5-Seed (`0..4`)** | **Fit / Pred Rust** |
|---:|---|---|---|---|
| **300** (225 / 75), $`b=18`$ | 41.33% (1.49s) | 68.00% / 68.00% | **70.40% +/- 4.95%** | **0.59s / 0.06s** ($`z=5.6`$) |
| **600** (450 / 150), $`b=18`$ | 37.33% (5.70s) | 67.33% / 67.33% | **78.40% +/- 4.06%** | **1.10s / 0.10s** ($`z=14.3`$) |
| **1.600** (1200 / 400), $`b=18`$ | 49.50% (43.01s -- 28.9x!) | 82.50% / 82.50% | **82.70% +/- 1.48%** | **2.67s / 0.25s** (4.51x!, $`z=24.2`$) |
| **5.851** (4388 / 1463), $`b=19`$ | `>5` menit ($`O(N^2)`$) | **87.97% / 87.97%** | **87.87% +/- 0.49%** | **9.08s / 0.90s** ($`z=55.6`$) |

*Pembanding 6-kelas penuh:* Per-Class `zlib(zdict)` = `66.30%` (`1.19s` pred); `HashVec(char)+SGD` = `85.03%` (`43.13s`); `WordTFIDF+LogReg` = `86.88%` (`6.28s`); offline `CharTFIDF+LinearSVC` = **`89.27%`** (`25.92s`).

| Konfig `(K, b)` | Slot `M=2^b` | Total RAM (`C=6`) | **Akurasi 5-Seed (`0..4`)** | Total Waktu Rust |
|---|---:|---:|---:|---:|
| `(5, 16)` | 65.536 | **35 MiB** (8x hemat) | 87.25% +/- 0.85% | 7.22s |
| `(5, 17)` | 131.072 | **70 MiB** (4x hemat) | 87.15% +/- 0.54% | 8.99s |
| `(5, 18)` | 262.144 | 140 MiB | 87.68% +/- 0.52% | 9.53s |
| `(5, 19)` (default) | 524.288 | 280 MiB | **87.87% +/- 0.49%** | 10.13s |
| `(3, 18)` | 262.144 | 84 MiB | 87.40% +/- 0.76% | **3.99s** |
| `(4, 18)` | 262.144 | 112 MiB | **87.75% +/- 0.37%** | 6.59s |
| `(6, 18)` | 262.144 | 168 MiB | 87.51% +/- 0.60% | 13.95s |

### 3.3 Ringkasan Lintas-Domain (Korpus Publik Nyata, Auto-Mask Bebas-Regex, Streaming `partial_fit`, & Audit FWER Data Nyata)

| Benchmark | Baselines | **EntroSketch (Terpadu)** | Rerata 5-Seed / Temuan |
|---|---|---|---|
| **CSIC 2010 HTTP Nyata** (Anom, 61k) | `len`: 0.711 \| `zlib`: 0.873* \| `Markov-5`: 0.928* | **0.9616*** (`b=17`, 15 MiB) / `0.832` mentah | Auto-mask bebas-regex (`33.8 us/req`), `1.0000` uji serangan |
| **CSIC 2010 HTTP Nyata** (Clf, 10k) | `zlib`: 78.0% \| `SGD Tuned`: 95.3% \| **`SVC`: 98.4%** | **97.04%** (`3.18s` / `0.24s`) | **+1.76%** vs SGD ter-tuning (`21.8x` lebih cepat pred) |
| **Streaming `partial_fit`** (Tanpa Riwayat) | 20% awal -> 4x 20% batch inkremental | CSIC: **89.8% -> 96.1%** \| 20NG: **81.5% -> 85.8%** | `0.53--1.99s`/batch (tanpa simpan dokumen lama) |
| **Log-Sum-Exp Pooling** (`tau=0.5`, 15x len) | `max`: bias `+0.385` \| naif `n_eff`: `-0.827` | **Bias `+0.206`**, **AUC `1.0000`** | Pangkas bias panjang hampir separuh |
| **UCR ECG5000 Nyata** (Clf / Anom) | `FFT+LR`: 97.6% \| **`HGBDT`: 99.1%** / `SW-IF`: 0.818 | `93.78% +/- 0.59%` / `0.7853` AUC | Hilang amp/fase normalisasi MAD |
| **Raw Binary Protocols** (4 cls, `N=2.4k`) | `gzip+kNN` (550): 62.0% | **99.83%** (`0.35s` Rust) | **99.90% +/- 0.08%** |
| **1D Waveforms** (4 cls, `N=2k`) | `RF`: 92.8% \| `FFT+LR`: 96.0% \| **`HGBDT`: 98.4%** | `96.00%` (delta-bytes) | **97.20% +/- 0.95%** |
| **Tabular: Spambase / Magic / Adult** | **`HGBDT`**: 95.7% / 88.4% / 86.6% | Dual-Grid: 91.0% / 83.4% / 84.0% | 5-seed: 91.7 / 83.6 / 84.2% |
| **Anomali: HTTP Setara / Glitch 1D** | `len`: 0.508 \| `zlib`/Markov-5: 1.000 / `SW-IF`: 1.000 | **1.0000** (`7.6ms`) / **0.9989** (`10.7ms`) | 5-seed: 1.0000 / 0.9992 |
| **FWER Permutasi Data Nyata** (1.000 uji) | Nominal FWER `<= 0.58%` (term. `m=9` 20NG) | **1/1.000 FP (0.10%, CI `<= 0.56%`)** | + **0/1.000 FP** kontrol sintetis |
| **Batas Lokal: XOR Byte 5 $`\oplus`$ Byte 45** | Model interaksi non-linear global: 100.0% | **50.6%** (batas konteks-$`K`$) | Batas paritas non-lokal |

*\*Context-Triggered Entropy Masking bebas-regex ditetapkan dengan ambang a priori dari teori informasi (`H >= 3.5` bit, hitungan `>= 30`, `>= 95%` alfabet token) tanpa menyentuh data uji: pada CSIC 2010 ia menemukan 28 pemicu (`9.5x` lebih sedikit 5-gram, `0.9463` vs `zlib(zdict)` `0.8731` dan Exact Markov-5 `0.9276` pada potongan 10k identik, serta `1.0000` AUC pada Base64 di luar konteks maupun SQLi bertanda baca di dalam `JSESSIONID=`). Pada uji transfer parameter terkunci di log JSON API ber-UUID/hex `trace` (`b=15`, 2.5 MiB), ia menaikkan `b64_in_url` (`0.9077 -> 1.0000`) dan `sqli_in_token` (`0.8982 -> 1.0000`), sementara muatan murni alfanumerik eksklusif di dalam token `trace` turun ke `0.4640` (mengkuantifikasi titik buta pada Keterbatasan 5).*

---

## 4. Paritas 4-Desimal Python vs. Native Pure-Rust (6/6 Tugas Kanonis)

| Benchmark Kanonis | Param | Metrik Py / Rust | Fit Py -> Rust | Pred Py -> Rust | Percepatan |
|---|---|---|---|---|---|
| **Raw Binary Protocols** (4 cls, `N=2.4k`) | `K=4, b=17` | **99.83% / 99.83%** | `0.840s` -> **`0.345s`** | `110.4ms` -> **`20.7ms`** | **2.4x / 5.3x** |
| **Real 20 Newsgroups UTF-8** (6 cls, `N=5.85k`) | `K=5, b=19` | **87.97% / 87.97%** | `42.004s` -> **`9.084s`** | `5.955s` -> **`0.900s`** | **4.6x / 6.6x** |
| **1D Waveforms Delta-Bytes** (4 cls, `N=2k`) | `K=4, b=17` | **96.00% / 96.00%** | `3.729s` -> **`0.702s`** | `434.4ms` -> **`48.7ms`** | **5.3x / 8.9x** |
| **Real Spambase Dual-Grid** (`N=4.6k, P=57`) | `K=4, b=18` | **90.96% / 90.96%** | `10.991s` -> **`1.766s`** | `1061.3ms` -> **`89.8ms`** | **6.2x / 11.8x** |
| **HTTP Length-Matched Anomaly** (`2k` / `800`) | `K=5, b=17` | **1.0000 / 1.0000** | `0.721s` -> **`0.218s`** | `70.9ms` -> **`7.6ms`** | **3.3x / 9.3x** |
| **1D Signal Glitch Anomaly** (`1k` / `500`) | `K=4, b=17` | **0.9989 / 0.9989** | `1.019s` -> **`0.172s`** | `185.8ms` -> **`10.7ms`** | **5.9x / 17.3x** |

---

## 5. Keterbatasan Jujur & Berkas
1. **Horison Konteks Lokal:** buta terhadap interaksi XOR jarak jauh lebih dari $`K`$ byte (`50.6%` pada byte 5 $`\oplus`$ byte 45).
2. **Selisih Tabel Bersih:** Dual-Grid tabular ($`K=4`$) peka urutan kolom (dengan kebocoran konteks lintas-grid pada $`k \ge 3`$ untuk $`P \le 48`$) dan tertinggal `2.6--5.1%` dari `HistGBDT` pada tabel bersih.
3. **Skalabilitas Memori Kelas Banyak ($`C \ge 50`$):** walau $`b=16\text{--}17`$ menangani 20 Newsgroups 20-kelas penuh dalam `105--210 MiB`, skala linear $`O((C+1)KM)`$ tetap membesar untuk $`C \ge 50`$.
4. **Daya Sinyal Lemah Timpang & Kalibrator Tetap:** $`n_{\min} \ge 18`$ ($`m \ge 9`$) menetapkan batas abstain keras, dan *subsampling* setara menukar daya deteksi pada sinyal moderat sangat timpang (`6/10` di 95/5, `2/10` di 97.5/2.5 pada email nyata). Pada `partial_fit`, sketsa diperbarui satu lintasan sementara kalibrator L-BFGS awal tetap (`2.2%` selisih vs. batch pada 20 Newsgroups).
5. **Invariansi Delta-Bytes & Cakupan Context Masking:** normalisasi MAD menghapus *DC offset*/skala/fase detak (menjelaskan selisih `5.3%` vs `HistGBDT` pada ECG5000), dan muatan murni alfanumerik yang disembunyikan *eksklusif* di dalam kolom token acak tanpa karakter di luar $`\Sigma_{\text{tok}}`$ tetap akan diringkas.

- Paper Bahasa Inggris: [entrosketch.tex](./entrosketch.tex) / [entrosketch.pdf](./entrosketch.pdf)
- Paper Bahasa Indonesia: [entrosketch_id.tex](./entrosketch_id.tex) / [entrosketch_id.pdf](./entrosketch_id.pdf)
- Skrip Reproduksi Multi-Seed Mandiri: [code/repro_multiseed.py](./code/repro_multiseed.py)
- Kode Prototipe & Benchmark: [code/entrosketch.py](./code/entrosketch.py), [code/bench_entrosketch.py](./code/bench_entrosketch.py)
