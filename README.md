# EntroSketch: Linear-Time Multi-Order Byte/Entropy Context-Sketch Learner

**Pembelajaran Berbasis Kompresi Bebas-Skema dalam Waktu Linear $`O(N)`$ dengan *Exact 2-Hash Document LOO*, *Imbalance-Proof Split-Sample MDL Guard*, *Dual-Grid Quantile Tile Coding*, dan Deteksi Anomali Tanpa Label**

---

## Abstrak

Pembelajaran mesin berbasis kompresi (*compression-based learning* seperti `gzip + kNN` via *Normalized Compression Distance*) menarik karena tidak membutuhkan *tokenizer*, kamus tetap, maupun praproses spesifik domain. Namun, pendekatan klasik tersebut terhambat oleh tiga kendala mendasar: (1) kompleksitas inferensi kuadratik $`O(N_{\text{train}} \cdot N_{\text{test}})`$ yang runtuh pada korpus besar; (2) kebutaan total terhadap jarak angka kontinu (ASCII `"99.9"` dan `"100.0"` tidak berbagi satu pun *byte*); serta (3) ketiadaan penjaga *noise* murni yang tahan ketidakseimbangan kelas maupun deteksi anomali terlokalisasi dalam waktu linear.

Berlandaskan sketsa $`n`$-gram Count-Min (Talbot & Osborne 2007; Goyal dkk. 2012) serta *CMAC / tile coding* (Albus 1975; Sutton & Barto 2018), dokumen ini merumuskan **EntroSketch**, algoritma *streaming* berbiaya $`O(N)`$ bermemori $`O(CKM)`$ yang independen dari panjang aliran $`N`$:
1. **Streaming 2-Hash Count-Min Multi-Order PPM/Dirichlet Sketch:** memodelkan konteks *byte* orde $`0 \dots K`$ dengan pelatihan satu lintasan $`O(\text{total bytes})`$ dan inferensi $`O(L \cdot C)`$ yang **independen dari $`N`$**.
2. **Exact Per-Table 2-Hash Document LOO & Imbalance-Proof Split-Sample MDL Guard:** mengurangkan hitungan dokumen secara terpisah per tabel Count-Min sebelum operasi $`\min`$ (menjamin $`P_k^{\text{LOO}} \in (0, 1]`$), dipadukan dengan uji MDL *Size-Matched Split-Sample* yang memiliki ekspektasi nol identik ($`\mathbb{E}[\overline{\Delta H}_k \mid \{\tilde{\mathcal{S}}_c\}] \equiv 0`$) pada sembarang ketidakseimbangan kelas dan sembarang kolisi hash Count-Min.
3. **Adaptive-Tag Dual-Grid Quantile Byte Codec & Delta-Bytes:** *tile coding* kuantil 2-grid dengan tag kolom adaptif 1-byte ($`P \le 96`$) / 2-byte ($`P > 96`$, hingga 9.216 kolom bebas kolisi), plus *delta-bytes* untuk gelombang 1D.
4. **Unsupervised Localized-Surprise Anomaly Detection:** memadukan rata-rata global BPB dengan jendela maksimum $`w_{\text{eff}} = \min(w, L)`$ untuk menangkap injeksi singkat di tengah log/sinyal normal.

---

## 1. Gambaran Arsitektur

```mermaid
flowchart TD
    X["Raw Input x (Bytes / UTF-8 Text / 1D Signal / JSON / Tabular)"] --> SER["1. Universal Byte Codec (Raw / Delta-Bytes / Adaptive Dual-Grid QN)"]
    SER --> SK["2. Streaming 2-Hash Count-Min Multi-Order PPM (Orders 0..K)"]
    SK --> BG["Background Sketch (Pooled All Classes)"]
    SK --> CLS["Per-Class Sketches c = 1..C (O(C K M), N-Independent)"]
    SER --> MDL{"3. Size-Matched Split-Sample MDL Test (z > 3.1)?"}
    MDL -->|"No (Pure Noise)"| STOP["Return Class Priors (0/30 FP across 50/50, 90/10, 95/5)"]
    MDL -->|"Yes"| LOO["4. Exact Per-Table 2-Hash Doc-LOO -> Multi-Order LLR Calibrator"]
    BG --> LOO
    CLS --> LOO
    BG --> ANOM["5. Unsupervised Anomaly Score (0.5 Global + 0.5 Max Window BPB)"]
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

**Akuntansi RAM konkret:** satu sketsa memakan $`4 K M \times 4`$ byte. Pada $`K=5, b=19`$, satu sketsa berukuran **40 MiB** (6 kelas + 1 latar = **280 MiB**; 20 kelas + 1 latar = **840 MiB** vs. `< 1 MiB` untuk bobot linear TF-IDF jarang).

### 2.2 Exact Per-Table 2-Hash Document LOO & Split-Sample MDL Guard
Pengurangan LOO dokumen dilakukan **per tabel sebelum operasi $`\min`$** lalu dijepit agar $`\hat{c}^{\text{LOO}}(\text{ctx}_k, b_t) \le \hat{c}^{\text{LOO}}(\text{ctx}_k)`$ dan $`P_k^{\text{LOO}} \in (0, 1]`$ berlaku tanpa syarat:

```math
\begin{aligned}
\hat{c}^{\text{LOO}}(\text{ctx}_k) &= \min_{r \in \{1, 2\}} \max\!\Big(0,\; T_r^{(k)}[h_r(\text{ctx}_k)] - n_{x_i, r}^{(c)}\big(h_r(\text{ctx}_k)\big)\Big) \\
\hat{c}^{\text{LOO}}(\text{ctx}_k, b_t) &= \min\!\left(\hat{c}^{\text{LOO}}(\text{ctx}_k),\; \min_{r \in \{1, 2\}} \max\!\Big(0,\; P_r^{(k)}[g_r(\text{ctx}_k, b_t)] - n_{x_i, r}^{(p)}\big(g_r(\text{ctx}_k, b_t)\big)\Big)\right)
\end{aligned}
```

Untuk uji *noise* murni yang **tahan ketidakseimbangan kelas (90/10, 95/5) maupun super-normalisasi Count-Min**, tiap kelas dipartisi menjadi dua himpunan lepas berukuran setara $`m = \min(\lfloor n_{\min}/2\rfloor, \max(2, \lfloor 2000/C \rfloor))`$: sketsa paruh $`\tilde{\mathcal{S}}_c`$ dilatih pada $`\mathcal{D}_{\text{fit}, c}`$ dan dinilai pada $`\mathcal{D}_{\text{val}, c}`$ yang independen ketat:

```math
\Delta H_{i, k} = \left(\frac{1}{C - 1}\sum_{c' \neq y_i} \widetilde{\text{bpb}}_{c', k}(x_i)\right) - \widetilde{\text{bpb}}_{y_i, k}(x_i), \qquad \mathrm{SE}_{\text{strat}, k} = \sqrt{\frac{1}{C^2 m}\sum_{c=1}^C \widehat{\text{Var}}_{i \in \mathcal{D}_{\text{val}, c}}(\Delta H_{i, k})}
```

Di bawah $`H_0`$ ($`I(X; Y) = 0`$), bersyarat pada $`\{\tilde{\mathcal{S}}_c\}`$, seluruh $`Cm`$ skor saling independen dan $`\mathbb{E}[\overline{\Delta H}_k \mid \{\tilde{\mathcal{S}}_c\}] \equiv 0`$ **secara identik** untuk sembarang rasio kelas dan kolisi hash! Dengan ambang terkoreksi-Bonferroni $`\tau_{\text{MDL}} = 3.1`$ ($`\alpha_{\text{FWER}} \lesssim 0.006`$), uji ini mencatat **0/30 positif palsu** lintas 90/10 teks, 95/5 teks, dan 50/50 *bytes* acak.

### 2.3 Jalur Numerik (*Dual-Grid Quantile Tile Coding*) & Anomali Lokal
- **Dual-Grid Quantile Codec:** 64-knot *empirical CDF* $`u(v) \in [0, 1)`$ disandikan ke dua grid tergeser setengah bin (`0x1E` vs `0x1F`) dengan tag kolom adaptif **1 byte** saat $`P \le 96`$ (9 byte/fitur) dan **2 byte** saat $`P > 96`$ (9.216 tag unik, 11 byte/fitur). Pada tabel murni dengan $`K = 4`$, ia berperilaku sebagai model densitas kuantil univariat/tetangga-bersebelahan yang peka urutan kolom.
- **Deteksi Anomali Tanpa Label:** memakai profil kejutan adaptif $`b_t = -\log_2 P_{\min(t, K)}(b_t \mid \text{ctx}_{\min(t, K)}(t))`$ untuk $`t = 0 \dots L-1`$ dan lebar jendela efektif $`w_{\text{eff}} = \min(w, L)`$:

```math
A(x) = \frac{1}{2}\left(\frac{1}{L}\sum_{t=0}^{L-1} b_t\right) + \frac{1}{2}\max_{0 \le s \le L - w_{\text{eff}}}\left(\frac{1}{w_{\text{eff}}}\sum_{t=s}^{s+w_{\text{eff}}-1} b_t\right)
```

---

## 3. Hasil Eksperimen Utama (Transparan & Sepadan)

*Lingkungan pengujian:* AMD Ryzen 5 PRO 3500U (4C/8T, 14 GiB RAM, Linux), Python 3.13.13, NumPy 2.5.3, SciPy 1.18.1, `scikit-learn` 1.9.1. Seluruh pembagian 75%/25% terstratifikasi ketat.

### 3.1 Skala $`O(N)`$ & Baseline Teks Kuat pada 6-Kelas 20 Newsgroups
6 kelas tetap: `comp.graphics`, `rec.sport.baseball`, `sci.med`, `sci.space`, `soc.religion.christian`, `talk.politics.guns` ($`N = 5{.}851`$, tanpa *header/footer/quotes*).

| Ukuran ($`N_{\text{tr}} / N_{\text{te}}`$) | `gzip + kNN` ($`O(N^2)`$) | **EntroSketch** ($`O(N)`$, raw UTF-8) | Catatan |
|---:|---|---|---|
| **300** (225 / 75) | 41.33% (1.58s) | **68.00%** (7.48s Py 2-hash, $`z=12.9`$) | +26.7% acc |
| **600** (450 / 150) | 40.7% (3.52s) | **76.7%** (3.78s, $`z=22.4`$) | +36.0% acc |
| **1.600** (1200 / 400) | 50.5% (23.76s -- 6.75x!) | **84.5%** (10.09s -- tepat 2.67x!) | $`O(N)`$ eksak |
| **5.851** (4388 / 1463) | `>5` menit ($`O(N^2)`$) | **87.97%** Py / **87.83%** Rust (**7.15s** Rust) | `z=78.5` |

- **Baseline korpus penuh (transparan):** **`CharTFIDF(1-6g, 100k)+LinearSVC` = 89.27%** (fit `34.19s`, pred `8.96s` — lebih tinggi `+1.30%`, namun luring & 4.8x lebih lambat dilatih dibanding Rust EntroSketch `7.15s`); `WordTFIDF(20k)+LogReg` = `86.12%` (`7.81--10.20s`); `CharTFIDF+ComplementNB` = `84.76%` (`35.21s`); `TFIDF+SVD+HistGBDT` = `82.02%`; `ResoHD` = `77.58%` (dengan kanal hash jarang IDF; `74.2%` dasar).

### 3.2 Ringkasan Lintas-Domain, Ablasi, Anomali, & 30 Uji *Noise* Tak Seimbang

| Benchmark | Baselines | **EntroSketch** | Temuan Kunci |
|---|---|---|---|
| **Raw Binary Protocols** (4 cls, `N=2400`) | `gzip+kNN` (550): 62.0% | **99.83%** (0.37s Rust) | +37.8% acc, $`O(N)`$ |
| **1D Waveforms** (4 cls, `N=2000`) | `RF`: 92.8% \| `FFT+LR`: 96.0% \| **`HGBDT`: 98.4%** | 95.80% (delta-bytes) | Kalahkan RF; di bawah HGBDT |
| **Spambase** (`N=4.6k, P=57`) | ASCII: 89.23% \| **`HGBDT`: 95.66%** | Dual-Grid: 91.57% | +2.34% vs ASCII; -4.1% vs GBDT |
| **MagicTelescope** (`N=19k`) | ASCII: 73.71% \| **`HGBDT`: 88.35%** | Dual-Grid: 83.20% | +9.49% vs ASCII; -5.2% vs GBDT |
| **Adult Raw Dicts** (`N=15k`) | ASCII: 85.31% \| **`HGBDT*`: 86.56%** | Dual-Grid: 84.13% | ASCII tipis di integer |
| **Anomali: HTTP/JSON SQLi/XSS** | `CharTFIDF+IF`: 0.4291 \| `Gzip`: 0.3746 | **ROC-AUC = 1.0000** (0.08s Rust) | Jendela lokal menentukan |
| **Anomali: Glitch Sinyal 1D** | `IF(raw)`: 0.9291 \| `IF(amp+d1+d2)`: 0.9680 | **ROC-AUC = 0.9990** (0.99s) | **+0.031 AUC** sepadan |
| **30 Uji Noise Murni** (90/10, 95/5, 50/50) | FWER nominal $`\le 0.006`$ | **0/30 FP** ($`\max z \le 2.05`$) | Tahan timpang (Adult $`z=37.0`$) |
| **Uji Kejujuran: XOR Byte 5 $`\oplus`$ Byte 45** | **ResoHD**: **100.0%** | **50.6%** (batas lokal) | Saling melengkapi dengan ResoHD |

---

## 4. Benchmark Native Pure-Rust Mandiri & Verifikasi 5-Seed

| Benchmark Kanonis | Param | Metrik Py / Rust | Fit Py -> Rust | Pred Py -> Rust | Percepatan |
|---|---|---|---|---|---|
| **Raw Binary Protocols** (4 cls, `N=2.4k`) | `K=4, b=17` | **99.83% / 99.83%** | `0.609s` -> **`0.345s`** | `142.9ms` -> **`20.4ms`** | **1.8x / 7.0x** |
| **Real 20 Newsgroups UTF-8** (6 cls, `N=5.85k`) | `K=5, b=19` | `87.97% / 87.83%` | `34.260s` -> **`7.153s`** | `6.441s` -> **`1.143s`** | **4.8x / 5.6x** |
| **1D Waveforms Delta-Bytes** (4 cls, `N=2k`) | `K=4, b=17` | **95.80% / 95.80%** | `2.632s` -> **`0.494s`** | `428.5ms` -> **`61.4ms`** | **5.3x / 7.0x** |
| **Real Spambase Dual-Grid** (`N=4.6k, P=57`) | `K=4, b=18` | **91.57% / 91.57%** | `6.157s` -> **`1.289s`** | `891.9ms` -> **`75.3ms`** | **4.8x / 11.8x** |
| **HTTP/JSON Injection Anomaly** (`2k` norm, `800` uji) | `K=5, b=17` | **1.0000 / 1.0000** | `0.396s` -> **`0.071s`** | `62.8ms` -> **`6.9ms`** | **5.6x / 9.1x** |

- **Verifikasi 5-Seed (`code/repro_multiseed.py`, `seeds = 0..4`):**
  - Raw Binary Protocols (`K=4, b=17`): **`99.90% +/- 0.08%`**
  - 1D Waveforms (`K=4, b=17`): **`97.20% +/- 0.95%`**
  - HTTP/JSON Injection Anomaly (`K=5, b=17`): **`1.0000 +/- 0.0000` ROC-AUC**
  - Pure-Noise Balanced 50/50: **5/5 ditolak** (`z` dalam `[-0.74, +1.16]`)
  - Pure-Noise Imbalanced 90/10: **5/5 ditolak** (`z` dalam `[+0.09, +1.46]`)

---

## 5. Keterbatasan Jujur & Berkas
1. Titik buta terhadap interaksi XOR jarak jauh (`> K` byte).
2. Dual-Grid tabular ($`K=4`$) peka urutan kolom dan tertinggal 1.3--5.2% dari `HistGBDT` pada tabel bersih.
3. RAM tumbuh linear terhadap jumlah kelas $`C`$ (`280 MiB` untuk 6 kelas, `840 MiB` untuk 20 kelas pada $`b=19`$).
4. Operasi $`\max_s`$ pada deteksi anomali menimbulkan bias panjang pada log normal dengan panjang sangat heterogen.

- Paper Bahasa Inggris: [entrosketch.tex](./entrosketch.tex) / [entrosketch.pdf](./entrosketch.pdf)
- Paper Bahasa Indonesia: [entrosketch_id.tex](./entrosketch_id.tex) / [entrosketch_id.pdf](./entrosketch_id.pdf)
- Skrip Reproduksi Multi-Seed Mandiri: [code/repro_multiseed.py](./code/repro_multiseed.py)
- Kode Prototipe & Benchmark: [code/entrosketch.py](./code/entrosketch.py), [code/bench_entrosketch.py](./code/bench_entrosketch.py)
