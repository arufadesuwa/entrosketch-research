# EntroSketch: Linear-Time Multi-Order Byte/Entropy Context-Sketch Learner

**Pembelajaran Berbasis Kompresi Bebas-Skema dalam Waktu Linear $`O(N)`$ dengan *Exact 2-Hash Document LOO*, *Memory-Optimal Welch--Satterthwaite Split-Sample MDL Guard*, *Dual-Grid Quantile Tile Coding*, dan Deteksi Anomali Tanpa Label**

---

## Abstrak

Pembelajaran mesin berbasis kompresi (*compression-based learning* seperti `gzip + kNN` via *Normalized Compression Distance*) menarik karena tidak membutuhkan *tokenizer*, kamus tetap, maupun praproses spesifik domain. Namun, pendekatan klasik tersebut terhambat oleh tiga kendala mendasar: (1) kompleksitas inferensi kuadratik $`O(N_{\text{train}} \cdot N_{\text{test}})`$ yang runtuh pada korpus besar; (2) kebutaan total terhadap jarak angka kontinu (ASCII `"99.9"` dan `"100.0"` tidak berbagi satu pun *byte*); serta (3) ketiadaan penjaga *noise* murni yang terkalibrasi di bawah ketidakseimbangan kelas maupun deteksi anomali terlokalisasi dalam waktu linear.

Berlandaskan sketsa $`n`$-gram Count-Min (Talbot & Osborne 2007; Goyal dkk. 2012) serta *CMAC / tile coding* (Albus 1975; Sutton & Barto 2018), dokumen ini merumuskan **EntroSketch**, algoritma *streaming* berbiaya $`O(N)`$ bermemori $`O((C+1) K M)`$ yang independen dari panjang aliran $`N`$:
1. **Streaming 2-Hash Count-Min Multi-Order PPM/Dirichlet Sketch:** memodelkan konteks *byte* orde $`0 \dots K`$ dengan pelatihan satu lintasan $`O(\text{total bytes})`$ dan inferensi $`O(L \cdot C)`$ yang **independen dari $`N`$**.
2. **Exact Per-Table 2-Hash Document LOO & Memory-Optimal Split-Sample MDL Guard (Welch--Satterthwaite):** mengurangkan hitungan dokumen secara terpisah per tabel Count-Min sebelum operasi $`\min`$ (menjamin $`P_k^{\text{LOO}} \in (0, 1]`$), didahului uji MDL *Size-Matched Split-Sample* dengan ambang Student-$`t`$ Welch--Satterthwaite ($`n_{\min} \ge 10`$, $`m \ge 5`$) yang membebaskan sketsa paruh **sebelum** alokasi sketsa penuh (mencegah lonjakan RAM $`2\times`$) dan memiliki ekspektasi nol identik ($`\mathbb{E}[\overline{\Delta H}_k \mid \{\tilde{\mathcal{S}}_c\}] \equiv 0`$) pada sembarang ketimpangan kelas maupun kolisi Count-Min.
3. **Adaptive-Tag Dual-Grid Quantile Byte Codec & Delta-Bytes:** *tile coding* kuantil 2-grid dengan tag kolom adaptif 1-byte ($`P \le 96`$, 9 byte/fitur) / 2-byte ($`P > 96`$, 9.216 tag bebas kolisi, 11 byte/fitur), plus *delta-bytes* untuk gelombang 1D.
4. **Unsupervised Localized-Surprise Anomaly Detection:** memadukan rata-rata global BPB dengan jendela maksimum $`w_{\text{eff}} = \min(w, L)`$ (dengan proteksi $`L=0`$) untuk menangkap injeksi singkat di tengah log/sinyal normal.

---

## 1. Gambaran Arsitektur

```mermaid
flowchart TD
    X["Raw Input x (Bytes / UTF-8 Text / 1D Signal / JSON / Tabular)"] --> SER["1. Universal Byte Codec (Raw / Delta-Bytes / Adaptive Dual-Grid QN)"]
    SER --> MDL{"2. Split-Sample MDL Test (Welch-Satterthwaite t, Free Half-Sketches First)"}
    MDL -->|"No Signal (Pure Noise)"| STOP["Skip Full Class Sketches -> Return Class Priors (1/50 FP incl. m=5 99/1)"]
    MDL -->|"Signal Detected"| SK["3. Full 2-Hash Count-Min Multi-Order PPM (Orders 0..K, O((C+1)KM))"]
    SK --> BG["Background Sketch (Pooled All Classes)"]
    SK --> CLS["Per-Class Sketches c = 1..C (N-Independent)"]
    BG --> LOO["4. Exact Per-Table 2-Hash Doc-LOO -> Multi-Order LLR Calibrator"]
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

**Akuntansi RAM konkret (tanpa lonjakan 2x):** satu sketsa memakan $`4 K M \times 4`$ byte. Pada $`K=5, b=19`$, satu sketsa berukuran **40 MiB** (6 kelas + 1 latar = **280 MiB**; 20 kelas + 1 latar = **840 MiB** vs. `< 1 MiB` untuk bobot linear TF-IDF jarang). Karena sketsa paruh MDL dijalankan lalu **dibebaskan sebelum** alokasi sketsa penuh, puncak RAM pelatihan tidak pernah melampaui $`4(C+1)KM \times 4`$ byte.

### 2.2 Exact Per-Table 2-Hash Document LOO & Welch--Satterthwaite Split-Sample MDL
Pengurangan LOO dokumen dilakukan **per tabel sebelum operasi $`\min`$** lalu dijepit agar $`\hat{c}^{\text{LOO}}(\text{ctx}_k, b_t) \le \hat{c}^{\text{LOO}}(\text{ctx}_k)`$ dan $`P_k^{\text{LOO}} \in (0, 1]`$ berlaku tanpa syarat:

```math
\begin{aligned}
\hat{c}^{\text{LOO}}(\text{ctx}_k) &= \min_{r \in \{1, 2\}} \max\!\Big(0,\; T_r^{(k)}[h_r(\text{ctx}_k)] - n_{x_i, r}^{(c)}\big(h_r(\text{ctx}_k)\big)\Big) \\
\hat{c}^{\text{LOO}}(\text{ctx}_k, b_t) &= \min\!\left(\hat{c}^{\text{LOO}}(\text{ctx}_k),\; \min_{r \in \{1, 2\}} \max\!\Big(0,\; P_r^{(k)}[g_r(\text{ctx}_k, b_t)] - n_{x_i, r}^{(p)}\big(g_r(\text{ctx}_k, b_t)\big)\Big)\right)
\end{aligned}
```

Untuk uji *noise* murni yang tahan ketidakseimbangan kelas maupun kolisi Count-Min, disyaratkan $`n_{\min} \ge 10`$ ($`m = \min(\lfloor n_{\min}/2\rfloor, \max(5, \lfloor 2000/C \rfloor)) \ge 5`$): sketsa paruh $`\tilde{\mathcal{S}}_c`$ dilatih pada $`\mathcal{D}_{\text{fit}, c}`$ dan dinilai pada $`\mathcal{D}_{\text{val}, c}`$ yang independen ketat, lalu langsung dibebaskan. Statistik uji berderajat kebebasan Welch--Satterthwaite $`\nu_k`$ adalah:

```math
\Delta H_{i, k} = \left(\frac{1}{C - 1}\sum_{c' \neq y_i} \widetilde{\text{bpb}}_{c', k}(x_i)\right) - \widetilde{\text{bpb}}_{y_i, k}(x_i), \qquad \mathrm{SE}_{\text{strat}, k} = \sqrt{\frac{1}{C^2 m}\sum_{c=1}^C s_{c,k}^2}, \qquad \nu_k = (m - 1)\frac{\left(\sum_{c=1}^C s_{c,k}^2\right)^2}{\sum_{c=1}^C s_{c,k}^4}
```

dengan proteksi nol-varians ($`\sum_c s_{c,k}^2 \le 10^{-18} \Rightarrow z_k = 0`$) dan penolakan $`H_0`$ jika ada orde $`k`$ yang memenuhi $`\overline{\Delta H}_k > 10^{-4}`$ dan $`z_k > t_{1-\alpha_{\text{ord}}, \nu_k}`$ ($`\alpha_{\text{ord}} = 1 - \Phi(3.1) \approx 0.000968`$, $`\alpha_{\text{FWER}} \le 0.0058`$ asimtotik). Di bawah $`H_0`$, $`\mathbb{E}[\overline{\Delta H}_k \mid \{\tilde{\mathcal{S}}_c\}] \equiv 0`$ berlaku **identik** untuk sembarang ketimpangan kelas maupun super-normalisasi Count-Min; di bawah sinyal nyata berdukungan sama (rezim minim kolisi), $`\overline{\Delta H}_k`$ konvergen ke rata-rata divergensi KL kondisional $`\mathbb{E}_{\text{ctx}_k}[D_{\text{KL}}(P_c(\cdot\mid\text{ctx}_k) \| P_{c'}(\cdot\mid\text{ctx}_k))] > 0`$ (dan divergen sebagai $`\Omega(\log m)`$ pada dukungan terpisah).

### 2.3 Jalur Numerik (*Dual-Grid Quantile Tile Coding*), Delta-Bytes, & Anomali Lokal
- **Dual-Grid Quantile Codec:** 64-knot *empirical CDF* $`u(v) \in [0, 1)`$ disandikan ke dua grid tergeser (`0x1E` vs `0x1F`) dengan tag kolom adaptif **1 byte** saat $`P \le 96`$ ($`t_{1,j} = \text{0x20} + (j \bmod 96)`$, $`t_{2,j} = \text{0x20} + ((7j+13) \bmod 96)`$, selalu berbeda karena $`6j + 13 \not\equiv 0 \pmod{96}`$; 9 byte/fitur) dan **2 byte** base-96 saat $`P > 96`$ (9.216 tag bebas kolisi; 11 byte/fitur). Pada tabel murni dengan $`K = 4`$, ia berperilaku sebagai model densitas kuantil univariat/tetangga-bersebelahan yang peka urutan kolom.
- **Delta-Quantized Byte Coding (Sinyal 1D):** menormalisasi amplitudo via median/MAD $`\mathbf{z}`$, diferensi pertama $`\mathbf{d}_1 = \Delta\mathbf{z}`$ terskala MAD menjadi $`\mathbf{z}_1`$, serta diferensi kedua $`\mathbf{d}_2 = \Delta\mathbf{z}_1`$ terskala MAD menjadi $`\mathbf{z}_2`$, lalu dikuantisasi 16-level ke rentang byte saling lepas.
- **Deteksi Anomali Tanpa Label:** untuk $`L = 0`$ dikembalikan $`A(\emptyset) = 8.0`$; untuk $`L \ge 1`$, dengan profil kejutan $`s_t = -\log_2 P_{\min(t, K)}(b_t \mid \text{ctx}_{\min(t, K)}(t))`$ dan lebar jendela $`w_{\text{eff}} = \min(w, L)`$:

```math
A(x) = \frac{1}{2}\left(\frac{1}{L}\sum_{t=0}^{L-1} s_t\right) + \frac{1}{2}\max_{0 \le r \le L - w_{\text{eff}}}\left(\frac{1}{w_{\text{eff}}}\sum_{t=r}^{r+w_{\text{eff}}-1} s_t\right)
```

---

## 3. Hasil Eksperimen Utama (Algoritma Terpadu & Baseline Sepadan)

*Lingkungan pengujian:* AMD Ryzen 5 PRO 3500U (4C/8T, 14 GiB RAM, Linux), Python 3.13.13, NumPy 2.5.3, SciPy 1.18.1, `scikit-learn` 1.9.1. **Seluruh angka Python dan Rust di bawah ini menjalankan algoritma terpadu Bagian 2 yang identik** (Split-Sample MDL Welch--Satterthwaite + exact per-table 2-hash LOO + tag adaptif) pada pembagian 75%/25% terstratifikasi ketat.

### 3.1 Skala $`O(N)`$ & Baseline Teks Streaming/Luring pada 6-Kelas 20 Newsgroups
6 kelas tetap: `comp.graphics`, `rec.sport.baseball`, `sci.med`, `sci.space`, `soc.religion.christian`, `talk.politics.guns` ($`N = 5{.}851`$, tanpa *header/footer/quotes*).

| Ukuran ($`N_{\text{tr}} / N_{\text{te}}`$) | `gzip + kNN` ($`O(N^2)`$) | Py Acc (Fit / Pred) | **Rust Acc (Fit / Pred)** | MDL $`z`$ |
|---:|---|---|---|---|
| **300** (225 / 75), $`b=18`$ | 41.33% (2.39s) | **68.00%** (4.50s / 0.75s) | **68.00%** (**1.07s / 0.08s**) | 5.6 |
| **600** (450 / 150), $`b=18`$ | 37.33% (9.18s) | **67.33%** (9.14s / 0.72s) | **67.33%** (**1.58s / 0.15s**) | 14.3 |
| **1.600** (1200 / 400), $`b=18`$ | 49.50% (28.42s -- 11.9x!) | **82.50%** (12.95s / 1.83s) | **82.50%** (**3.33s / 0.31s** -- 3.17x!) | 24.2 |
| **5.851** (4388 / 1463), $`b=19`$ | `>5` menit ($`O(N^2)`$) | **87.97%** (43.84s / 6.88s) | **87.97%** (**13.28s / 1.21s**) | 55.6 |

- **Baseline luring (waktu vektorisasi + fit dipisah transparan):** **`CharTFIDF(1-6g, 100k)+LinearSVC` = 89.27%** (`vec=20.86s` + `fit=5.06s`, uji `5.08s+0.04s`); `CharTFIDF+ComplementNB` = `87.29%` (`vec=20.86s` + `fit=0.13s`); `WordTFIDF(20k, 1-2g)+LogReg` = `86.88%` (`vec=2.31s` + `fit=3.97s` = `6.28s` total — lebih cepat dari Rust EntroSketch `13.28s`).
- **Baseline *streaming* tanpa kosakata (*zero-vocab*):** `HashingVectorizer(char 1-6g, 2^19, signed)+SGD(200)` = `85.03%` (`vec=25.97s` + `fit=17.16s`); `HashingVectorizer(raw)+ComplementNB` = `84.76%` (`vec=9.73s` + `fit=0.39s`); `ResoHD` = `77.58%` (kanal IDF 512-dim; `74.2%` dasar).

### 3.2 Ringkasan Lintas-Domain, Anomali (Baseline Sepadan), 5-Seed Nyata, & 50 Uji *Noise*

| Benchmark | Baselines | **EntroSketch (Terpadu)** | Rerata 5-Seed / Temuan |
|---|---|---|---|
| **Raw Binary Protocols** (4 cls, `N=2400`) | `gzip+kNN` (550): 62.0% | **99.83%** (0.47s Rust) | **99.90% +/- 0.08%** |
| **1D Waveforms** (4 cls, `N=2000`) | `RF`: 92.8% \| `FFT+LR`: 96.0% \| **`HGBDT`: 98.4%** | 96.00% (delta-bytes) | **97.20% +/- 0.95%** |
| **Spambase** (`N=4.6k, P=57`) | ASCII: 89.23% \| **`HGBDT`: 95.66%** | Dual-Grid: 91.57% | **92.22% +/- 1.06%** |
| **MagicTelescope** (`N=19k`) | ASCII: 73.71% \| **`HGBDT`: 88.35%** | Dual-Grid: 83.20% | **83.59% +/- 0.35%** |
| **Adult Raw Dicts** (`N=15k`) | ASCII: 85.31% \| **`HGBDT*`: 86.56%** | Dual-Grid: 84.13% | **84.22% +/- 0.34%** |
| **Anomali: HTTP/JSON SQLi/XSS** | `ExactMarkov-5`: 1.0000 \| `OneClassSVM`: 0.8887 | **ROC-AUC = 1.0000** (0.20s Rust) | **1.0000 +/- 0.0000** |
| **Anomali: Glitch Sinyal 1D** | `IF(raw)`: 0.9291 \| `IF(amp+d1+d2)`: 0.9680 | **ROC-AUC = 0.9990** (0.99s) | **+0.031 AUC** sepadan |
| **50 Uji Noise Murni** (incl. $`m=5`$ 99/1) | FWER nominal $`\le 0.006`$ | **1/50 FP (2.0%)** (0/20 di $`m=5`$) | 5/5 daya uji di 99.5/0.5 |
| **Uji Kejujuran: XOR Byte 5 $`\oplus`$ Byte 45** | **ResoHD**: **100.0%** | **50.6%** (batas lokal) | Saling melengkapi |

*Catatan anomali HTTP: panjang terkompresi `Gzip` mentah mencapai 1.0000 semata karena log injeksi 12--20 byte lebih panjang, sedangkan rasio terkompresi `Gzip` terbalik di 0.3746.*

---

## 4. Benchmark Terpadu Python vs. Native Pure-Rust (Paritas 4-Desimal 5/5)

| Benchmark Kanonis | Param | Metrik Py / Rust | Fit Py -> Rust | Pred Py -> Rust | Percepatan |
|---|---|---|---|---|---|
| **Raw Binary Protocols** (4 cls, `N=2.4k`) | `K=4, b=17` | **99.83% / 99.83%** | `1.066s` -> **`0.440s`** | `145.2ms` -> **`28.7ms`** | **2.4x / 5.1x** |
| **Real 20 Newsgroups UTF-8** (6 cls, `N=5.85k`) | `K=5, b=19` | **87.97% / 87.97%** | `43.840s` -> **`13.280s`** | `6.880s` -> **`1.210s`** | **3.3x / 5.7x** |
| **1D Waveforms Delta-Bytes** (4 cls, `N=2k`) | `K=4, b=17` | **96.00% / 96.00%** | `4.280s` -> **`0.905s`** | `474.5ms` -> **`73.5ms`** | **4.7x / 6.5x** |
| **Real Spambase Dual-Grid** (`N=4.6k, P=57`) | `K=4, b=18` | **91.57% / 91.57%** | `9.673s` -> **`2.577s`** | `1060.9ms` -> **`120.7ms`** | **3.8x / 8.8x** |
| **HTTP/JSON Injection Anomaly** (`2k` norm, `800` uji) | `K=5, b=17` | **1.0000 / 1.0000** | `0.734s` -> **`0.184s`** | `98.6ms` -> **`12.1ms`** | **4.0x / 8.2x** |

- **Verifikasi 5-Seed Dataset Nyata (Rust, `seeds=0..4`):** 20 Newsgroups **`87.87% +/- 0.49%`**, Spambase **`92.22% +/- 1.06%`**, MagicTelescope **`83.59% +/- 0.35%`**, Adult Dicts **`84.22% +/- 0.34%`**.

---

## 5. Keterbatasan Jujur & Berkas
1. Titik buta terhadap interaksi XOR jarak jauh (`> K` byte).
2. Dual-Grid tabular ($`K=4`$) peka urutan kolom dan tertinggal 1.3--5.2% dari `HistGBDT` pada tabel bersih.
3. RAM tumbuh linear terhadap jumlah kelas $`C`$ (`280 MiB` untuk 6 kelas, `840 MiB` untuk 20 kelas pada $`b=19`$).
4. Pada ketimpangan kelas ekstrem dengan sinyal lemah dan $`n_{\min}`$ sangat kecil, *subsampling* setara ($`2m \le n_{\min}`$) mengorbankan daya deteksi demi ketakbiasan nol eksak.
5. Operasi $`\max_r`$ pada deteksi anomali menimbulkan bias panjang pada log normal berpanjang sangat heterogen.

- Paper Bahasa Inggris: [entrosketch.tex](./entrosketch.tex) / [entrosketch.pdf](./entrosketch.pdf)
- Paper Bahasa Indonesia: [entrosketch_id.tex](./entrosketch_id.tex) / [entrosketch_id.pdf](./entrosketch_id.pdf)
- Skrip Reproduksi Multi-Seed Mandiri: [code/repro_multiseed.py](./code/repro_multiseed.py)
- Kode Prototipe & Benchmark: [code/entrosketch.py](./code/entrosketch.py), [code/bench_entrosketch.py](./code/bench_entrosketch.py)
