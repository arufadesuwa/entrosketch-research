# EntroSketch: Linear-Time Multi-Order Byte/Entropy Context-Sketch Learner

**Pembelajaran Berbasis Kompresi Bebas-Skema dalam Waktu Linear $`O(N)`$ dengan *Dual-Grid Quantile Byte Coding*, *Exact Document-Level LOO Calibration*, dan Deteksi Anomali Tanpa Label**

---

## Abstrak

Pembelajaran mesin berbasis kompresi (*compression-based learning* seperti `gzip + kNN` via *Normalized Compression Distance*) menarik karena tidak membutuhkan *tokenizer*, kamus tetap, maupun praproses spesifik domain. Namun, pendekatan klasik tersebut terhambat oleh tiga kendala mendasar: (1) kompleksitas inferensi kuadratik $`O(N_{\text{train}} \cdot N_{\text{test}})`$ yang runtuh pada korpus besar; (2) kebutaan total terhadap jarak angka kontinu (misalnya ASCII `"99.9"` dan `"100.0"` tidak berbagi satu pun *byte*); serta (3) tidak adanya penjaga *noise* murni maupun deteksi anomali terlokalisasi dalam waktu linear.

Dokumen ini merumuskan **EntroSketch**, sebuah algoritma pembelajaran *streaming* berbiaya $`O(N)`$ yang bekerja langsung pada aliran *raw bytes* melalui empat inovasi terpadu:
1. **Streaming 2-Hash Count-Min Multi-Order PPM/KT Sketch:** memodelkan konteks *byte* orde $`0 \dots K`$ (1--6 byte) dalam memori tetap $`O(1)`$ per kelas, dengan pelatihan satu lintasan $`O(\text{total bytes})`$ dan inferensi $`O(L \cdot C)`$ yang **independen dari ukuran data latih $`N`$**.
2. **Exact Document-Level Leave-One-Out (LOO) & Unbiased Class-vs-Other MDL Guard:** mengurangkan hitungan n-gram dokumen itu sendiri secara eksak untuk melatih kalibrator *Log-Likelihood Ratio* ($`\text{bpb}_{\text{bg}} - \text{bpb}_c`$) lintas orde sekaligus menolak *noise* acak murni (`os.urandom`) secara deterministik.
3. **Dual-Grid Multi-Resolution Quantile Byte Codec & Delta-Quantized Signal Coding:** menyandikan angka kontinu ke dua grid kuantil bertingkat yang saling bergeser setengah bin agar angka berdekatan selalu berbagi *prefix byte* (dan kebal *skew/outlier*), serta menyandikan sinyal 1D melalui kuantil amplitudo + turunan ke-1 + turunan ke-2.
4. **Unsupervised Localized-Surprise Anomaly Detection:** memadukan rata-rata global *Bits-Per-Byte* dengan *sliding window* maksimum 16-byte untuk menangkap injeksi/korupsi kecil yang tersembunyi di tengah log atau sinyal normal.

Dalam pengujian di 7 skenario nyata dan sintetis, **EntroSketch** mencapai **87,97%** pada *20 Newsgroups* mentah tanpa *tokenizer* (mengalahkan `TFIDF(20k) + LogisticRegression` 86,12% dan `gzip + kNN` yang $`O(N^2)`$), **99,83%** pada 4 kelas protokol paket biner mentah (dalam 0,75 detik Python / 0,37 detik Rust), **95,80%** pada klasifikasi sinyal 1D kontinu berisik (mengalahkan `RandomForest` 92,8%), lonjakan **+9,63%** pada *MagicTelescope* dari serialisasi numerik *Dual-Grid*, **ROC-AUC 1,0000** pada deteksi injeksi log HTTP/JSON dan **0,9990** pada *glitch* sinyal 1D (vs. `IsolationForest` 0,9291), serta penolakan 100% pada jebakan *noise* murni `os.urandom`.

---

## 1. Gambaran Arsitektur

```mermaid
flowchart TD
    X["Raw Input x (Bytes / UTF-8 Text / 1D Signal / JSON / Tabular)"] --> SER["1. Universal Byte Serializer (Raw / Delta-Bytes / Dual-Grid Quantile)"]
    SER --> SK["2. Streaming 2-Hash Count-Min Multi-Order PPM (Orders 0..K)"]
    SK --> BG["Background Sketch (Pooled All Classes)"]
    SK --> CLS["Per-Class Sketches c = 1..C (Fixed O(1) RAM)"]
    BG --> LOO["3. Exact Document-Level LOO Bits-Per-Byte"]
    CLS --> LOO
    LOO --> MDL{"Unbiased Class-vs-Other MDL Check (z > tau)?"}
    MDL -->|"No (Pure Noise)"| STOP["Return Class Priors (Zero Overfitting)"]
    MDL -->|"Yes"| CAL["4. Multi-Order LLR Calibrator (bpb_bg - bpb_c)"]
    BG --> ANOM["5. Unsupervised Anomaly Score (0.5 Global + 0.5 Max Window BPB)"]
```

---

## 2. Formulasi Matematis Inti

### 2.1 Streaming 2-Hash Count-Min Multi-Order PPM
Untuk tiap kelas $`c \in \{1,\dots,C\}`$ dan model latar gabungan $`\text{bg}`$, disimpan histogram eksak orde-0 (256 entri) serta *2-Hash Count-Min Sketch* berukuran tetap $`M = 2^b`$ untuk orde $`k = 1 \dots K`$. Estimasi hitungan konteks $`k`$-byte $`\text{ctx}_k = b_{t-k:t}`$ dan transisi $`(k+1)`$-byte $`(\text{ctx}_k, b_t)`$ diberikan oleh:

```math
\hat{c}(\text{ctx}_k) = \min\!\big(T_1^{(k)}[h_1(\text{ctx}_k)],\; T_2^{(k)}[h_2(\text{ctx}_k)]\big), \qquad \hat{c}(\text{ctx}_k, b_t) = \min\!\Big(\hat{c}(\text{ctx}_k),\; \min_{r \in \{1,2\}} P_r^{(k)}[g_r(\text{ctx}_k, b_t)]\Big)
```

Pseudo-probabilitas rekursif *smoothed PPM / Dirichlet* dari dasar seragam $`P_{-1}(b) = \frac{1}{256}`$ adalah:

```math
P_{c, k}(b_t \mid \text{ctx}_k) = \frac{\hat{c}_c(\text{ctx}_k, b_t) + \alpha_k \, P_{c, k-1}(b_t \mid \text{ctx}_{k-1})}{\hat{c}_c(\text{ctx}_k) + \alpha_k}, \qquad \text{bpb}_{c, k}(x) = \frac{1}{L - k} \sum_{t=k}^{L-1} -\log_2 P_{c, k}(b_t \mid \text{ctx}_k)
```

### 2.2 Exact Document-Level Leave-One-Out & Unbiased MDL Noise Guard
Saat mengevaluasi dokumen latih $`x_i`$ terhadap kelas aslinya $`c = y_i`$, hitungan n-gram milik $`x_i`$ sendiri dikurangkan secara eksak (pada rezim bebas-kolisi, dan terikat konservatif di bawah kolisi hash $`h_1`$) sebelum menghitung $`P_{c,k}`$:

```math
\hat{c}^{\text{LOO}}(\text{ctx}_k) = \max\!\big(0,\; \hat{c}(\text{ctx}_k) - n_{x_i}(\text{ctx}_k)\big), \qquad \hat{c}^{\text{LOO}}(\text{ctx}_k, b_t) = \max\!\big(0,\; \hat{c}(\text{ctx}_k, b_t) - n_{x_i}(\text{ctx}_k, b_t)\big)
```

Untuk mencegah bias ukuran sampel pada $`N/C`$ kecil (ketika model latar memiliki $`C\times`$ lebih banyak data daripada tiap kelas), detektor *noise* murni membandingkan kelas asli melawan rata-rata kelas lain yang berukuran sampel setara:

```math
\Delta H_{i, k}^{\text{LOO}} = \left(\frac{1}{C - 1} \sum_{c' \neq y_i} \text{bpb}_{c', k}(x_i)\right) - \text{bpb}_{y_i, k}^{\text{LOO}}(x_i)
```

Pada *noise* acak murni ($`I(X; Y) = 0`$), $`\mathbb{E}[\Delta H_{i, k}^{\text{LOO}}] \le 0`$ sehingga model menolak *fitting* dan langsung mengembalikan prior kelas. Jika sinyal terdeteksi, kalibrator logistik terregularisasi dipasang di atas matriks penghematan bit lintas-orde $`\Delta_{c,k}(x) = \text{bpb}_{\text{bg}, k}(x) - \text{bpb}_{c, k}(x)`$.

### 2.3 Jalur Numerik: Dual-Grid Quantile Byte Codec & Delta-Bytes
- **Angka kontinu ($`v \in \mathbb{R}`$):** dipetakan lewat 64-knot *empirical CDF* $`u(v) \in [0, 1)`$, lalu disandikan ke **dua grid bertingkat yang saling bergeser setengah bin** dan dipisahkan pada orde $`k \ge 1`$ oleh penanda rekaman berbeda (`0x1E` vs `0x1F`) serta prefix kasar saling lepas (`0x80..0x85` vs `0x88..0x8E`):
  - Grid A: `coarse` (6 bin), `medium` (18 bin), `fine` (64 bin).
  - Grid B (tergeser $`+0.5`$ bin): `coarse` (6 bin), `medium` (18 bin).
  Setiap dua angka berdekatan dengan $`|u(v_1) - u(v_2)| < \frac{1}{12}`$ dijamin berbagi setidaknya satu *prefix byte* kasar pada Grid A atau Grid B sekaligus 100% kebal terhadap *outlier* ekstrem.
- **Sinyal 1D ($`s_1 \dots s_L`$):** dinormalisasi dengan median/MAD lalu disandikan bergantian menjadi `[q_amp, q_d1, q_d2]` (amplitudo, turunan ke-1, turunan ke-2).

### 2.4 Deteksi Anomali Tanpa Label (*Global + Local Surprise Window*)
Untuk model *single-sketch* yang hanya dilatih pada data normal, skor anomali dokumen dengan profil bit per *byte* $`b_t = -\log_2 P(x_t \mid \text{ctx}_t)`$ adalah:

```math
A(x) = \frac{1}{2}\left(\frac{1}{L}\sum_{t=1}^{L} b_t\right) + \frac{1}{2}\max_{1 \le s \le L - w + 1}\left(\frac{1}{w}\sum_{t=s}^{s+w-1} b_t\right)
```

---

## 3. Hasil Eksperimen Utama

### 3.1 Skala $`O(N)`$ vs `gzip + kNN` ($`O(N^2)`$) pada REAL 20 Newsgroups (Raw UTF-8 Bytes)

| Ukuran ($`N_{\text{tr}} / N_{\text{te}}`$) | `gzip + kNN` ($`O(N^2)`$) | **EntroSketch** ($`O(N)`$, raw bytes) | Selisih |
|---:|---|---|---|
| **300** (200 / 100) | 38.0% (1.05s) | **70.0%** (1.95s, $`z=12.7`$) | +32.0% acc |
| **600** (450 / 150) | 40.7% (3.52s) | **76.7%** (3.78s, $`z=22.4`$) | +36.0% acc |
| **1.600** (1200 / 400) | 50.5% (23.76s -- 6.8x!) | **84.5%** (10.09s -- tepat 2.67x!) | +34.0% & 2.4x lbh cepat |
| **5.851** (4388 / 1463) | ~5--30+ menit ($`O(N^2)`$) | **87.97%** (34.01s, $`z=79.3`$) | **+1.85% di atas `TFIDF(20k)+LogReg` (86.12%)!** |

### 3.2 Ringkasan Lintas-Domain & Ablasi

| Benchmark | Baseline | **EntroSketch** | Catatan |
|---|---|---|---|
| **Raw Binary Protocols** (4 kelas, 2.400 paket) | `gzip+kNN` (550 slice): 62.0% | **99.83%** (0.75s Py / 0.37s Rust) | +37.8% akurasi |
| **1D Waveforms** (Sine/Sq/Saw/Chirp + noise) | `RF`: 92.8% \| `HistGBDT`: 98.4% | **95.80%** (delta-bytes) | Kalahkan `RF` +3.0% |
| **Ablasi: REAL Spambase** | ASCII: 89.23% | **Dual-Grid: 91.57%** | **+2.34%** |
| **Ablasi: REAL MagicTelescope** | ASCII: 73.71% | **Dual-Grid: 83.34%** | **+9.63%** |
| **REAL Adult Census (raw `dict`)** | ASCII: **85.31%** | Dual-Grid: 84.03% (AUC 0.898) | ASCII unggul tipis pada integer eksak |
| **Anomali: HTTP/JSON SQLi/XSS** | — | **ROC-AUC = 1.0000** (0.46s Py / 0.08s Rust) | Normal `1.08` vs Anom `13.10` bpb |
| **Anomali: Glitch Sinyal 1D** | `IsolationForest`: 0.9291 | **ROC-AUC = 0.9990** (0.99s) | **+0.070 AUC** vs `IsolationForest` |
| **Jebakan Noise (`os.urandom`)** | Optimal = 50.0% | **`signal_detected = False`** | Nol *overfitting* |
| **Uji Kejujuran: XOR Byte 5 $`\oplus`$ Byte 45** | **ResoHD**: **100.0%** | **50.6%** (`signal_detected = False`) | Saling melengkapi dengan ResoHD |

---

## 4. Benchmark Native Pure-Rust Mandiri & Verifikasi 5-Seed

EntroSketch turut diuji dalam implementasi native pure-Rust mandiri (paralelisme per-dokumen Rayon + kalibrator $`L_2`$ pure-Rust + persistensi biner ringkas) menggunakan generator dan hiperparameter kanonis identik:

| Benchmark Kanonis | Param | Metrik Py / Rust | Fit Py -> Rust | Pred Py -> Rust | Percepatan |
|---|---|---|---|---|---|
| **Raw Binary Protocols** (4 cls, `N=2.4k`) | `K=4, b=17` | **99.83% / 99.83%** | `0.609s` -> **`0.345s`** | `142.9ms` -> **`20.4ms`** | **1.8x / 7.0x** |
| **Real 20 Newsgroups UTF-8** (6 cls, `N=5.85k`) | `K=5, b=19` | **87.97% / 87.83%** | `34.260s` -> **`7.153s`** | `6.441s` -> **`1.143s`** | **4.8x / 5.6x** |
| **1D Waveforms Delta-Bytes** (4 cls, `N=2k`) | `K=4, b=17` | **95.80% / 95.80%** | `2.632s` -> **`0.494s`** | `428.5ms` -> **`61.4ms`** | **5.3x / 7.0x** |
| **Real Spambase Dual-Grid** (`N=4.6k, P=57`) | `K=4, b=18` | **91.57% / 91.57%** | `6.157s` -> **`1.289s`** | `891.9ms` -> **`75.3ms`** | **4.8x / 11.8x** |
| **HTTP/JSON Injection Anomaly** (`2k` norm, `800` uji) | `K=5, b=17` | **1.0000 / 1.0000** | `0.396s` -> **`0.071s`** | `62.8ms` -> **`6.9ms`** | **5.6x / 9.1x** |

- **Verifikasi Statistik 5-Seed (`seeds = 0..4`):**
  - Raw Binary Protocols (`K=4, b=17`): **`99.90% +/- 0.08%`**
  - 1D Waveforms (`K=4, b=17`): **`97.20% +/- 0.95%`**
  - HTTP/JSON Injection Anomaly (`K=5, b=17`): **`1.0000 +/- 0.0000` ROC-AUC**
  - Pure-Noise Guard (`1,000` blok 64-byte acak, `K=5, b=16`): **5/5 ditolak** (`signal_detected = False`, `z` dalam `[-1.06, +0.94]`).

---

## 5. Publikasi & Berkas
- Paper Bahasa Inggris: [entrosketch.tex](./entrosketch.tex) / [entrosketch.pdf](./entrosketch.pdf)
- Paper Bahasa Indonesia: [entrosketch_id.tex](./entrosketch_id.tex) / [entrosketch_id.pdf](./entrosketch_id.pdf)
- Skrip Reproduksi Multi-Seed Mandiri: [code/repro_multiseed.py](./code/repro_multiseed.py)
- Kode Prototipe & Benchmark: [code/entrosketch.py](./code/entrosketch.py), [code/bench_entrosketch.py](./code/bench_entrosketch.py)
