# EntroSketch: Linear-Time Multi-Order Byte/Entropy Context-Sketch Learner

**Pembelajaran Berbasis Kompresi Bebas-Skema dalam Waktu Linear $`O(N)`$ dengan *Exact 2-Hash Document LOO*, *Memory-Optimal Exact Student-$`t`$ Welch--Satterthwaite Split-Sample MDL Guard*, *Globally Disjoint Dual-Grid Quantile Tile Coding*, dan Deteksi Anomali Tanpa Label**

---

## Abstrak

Pembelajaran mesin berbasis kompresi (*compression-based learning* seperti `gzip + kNN` via *Normalized Compression Distance*) menarik karena tidak membutuhkan *tokenizer*, kamus tetap, maupun praproses spesifik domain. Namun, pendekatan klasik tersebut terhambat oleh tiga kendala mendasar: (1) kompleksitas inferensi kuadratik $`O(N_{\text{train}} \cdot N_{\text{test}})`$ yang runtuh pada korpus besar; (2) kebutaan total terhadap jarak angka kontinu (ASCII `"99.9"` dan `"100.0"` tidak berbagi satu pun *byte*); serta (3) ketiadaan penjaga *noise* murni yang terkalibrasi di bawah ketidakseimbangan kelas maupun deteksi anomali terlokalisasi dalam waktu linear.

Berlandaskan sketsa $`n`$-gram Count-Min (Talbot & Osborne 2007; Goyal dkk. 2012) serta *CMAC / tile coding* (Albus 1975; Sutton & Barto 2018), dokumen ini merumuskan **EntroSketch**, algoritma *streaming* berbiaya $`O(N)`$ bermemori $`O((C+1) K M)`$ yang independen dari panjang aliran $`N`$:
1. **Streaming 2-Hash Count-Min Multi-Order PPM/Dirichlet Sketch:** memodelkan konteks *byte* orde $`0 \dots K`$ dengan pelatihan satu lintasan $`O(\text{total bytes})`$ dan inferensi $`O(L \cdot C)`$ yang **independen dari $`N`$**.
2. **Exact Per-Table 2-Hash Document LOO & Memory-Optimal Exact Student-$`t`$ Split-Sample MDL Guard (Welch--Satterthwaite):** mengurangkan hitungan dokumen secara terpisah per tabel Count-Min sebelum operasi $`\min`$ (menjamin $`P_k^{\text{LOO}} \in (0, 1]`$), didahului uji MDL *Size-Matched Split-Sample* dengan inversi kuantil fungsi beta tak-lengkap Student-$`t`$ eksak ($`< 10^{-10}`$ galat numerik untuk semua $`\nu \ge 1`$, pada batas $`n_{\min} \ge 18 \Rightarrow m \ge 9, \nu_k \ge 8`$) yang membebaskan sketsa paruh **sebelum** alokasi sketsa penuh (serta melewatkan alokasi sketsa penuh maupun sketsa latar saat *noise* murni sehingga puncak RAM saat *noise* murni murni $`C`$ sketsa paruh sementara dan RAM tersimpan $`O(C)`$) dan memiliki ekspektasi nol identik ($`\mathbb{E}[\overline{\Delta H}_k \mid \{\tilde{\mathcal{S}}_c\}] \equiv 0`$) pada sembarang ketimpangan kelas maupun kolisi Count-Min.
3. **Order-0-Disjoint Dual-Grid Quantile Byte Codec & Boundary-Guarded Delta-Bytes:** *tile coding* kuantil 2-grid yang mempartisi 255 *byte* tak-nol (`0x01..0xFF`) ke dalam **10 himpunan peran yang saling lepas bebas-*aliasing* di seluruh orde $`k \ge 0`$** (1-byte tag saat $`P \le 48`$, 9 byte/fitur; 2-byte tag saat $`P > 48`$ dengan `t_hi` pada `0x01..0x1D` $`\cup`$ `0xF2..0xFF` yang terpisah penuh dari `t_lo`, hingga 2.064 kolom unik, 11 byte/fitur; bebas kebocoran konteks lintas-grid pada $`k \le 2`$ untuk $`P \le 48`$ atau $`k \le 3`$ untuk $`P > 48`$), plus *delta-bytes* berperekat batas dan penjaga nol-MAD untuk gelombang 1D.
4. **Unsupervised Localized-Surprise Anomaly Detection:** memadukan rata-rata global BPB dengan jendela maksimum $`w_{\text{eff}} = \min(w, L)`$ (dengan proteksi $`L=0`$) untuk menangkap injeksi singkat di tengah log/sinyal normal—diverifikasi ketat pada injeksi HTTP/JSON **berpanjang setara** (*length-matched*, di mana `len(doc)` memiliki AUC `0.5075`).

---

## 1. Gambaran Arsitektur

```mermaid
flowchart TD
    X["Raw Input x (Bytes / UTF-8 Text / 1D Signal / JSON / Tabular)"] --> SER["1. Universal Byte Codec (Raw / Guarded Delta-Bytes / Disjoint Dual-Grid QN)"]
    SER --> MDL{"2. Split-Sample MDL Test (Exact Student-t, Free Half-Sketches First)"}
    MDL -->|"No Signal (Pure Noise)"| STOP["Skip All Full & Bg Sketches -> Return Class Priors (0/1000 FP incl. m=10 99/1)"]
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

**Akuntansi RAM konkret (tanpa lonjakan 2x):** satu sketsa memakan $`4 K M \times 4`$ byte. Pada $`K=5, b=19`$, satu sketsa berukuran **40 MiB** (6 kelas + 1 latar = **280 MiB**; 20 kelas + 1 latar = **840 MiB** vs. `< 1 MiB` untuk bobot linear TF-IDF jarang). Karena sketsa paruh MDL dijalankan lalu **dibebaskan sebelum** alokasi sketsa penuh maupun sketsa latar, puncak RAM saat sinyal terdeteksi adalah $`4(C+1)KM \times 4`$ byte, sedangkan saat *noise* murni terdeteksi puncak RAM hanya $`C`$ sketsa paruh sementara (**240 MiB** untuk 6 kelas) dan model akhir hanya menyimpan vektor prior kelas $`O(C)`$.

### 2.2 Exact Per-Table 2-Hash Document LOO & Exact Student-$`t`$ Split-Sample MDL
Pengurangan LOO dokumen dilakukan **per tabel sebelum operasi $`\min`$** lalu dijepit agar $`\hat{c}^{\text{LOO}}(\text{ctx}_k, b_t) \le \hat{c}^{\text{LOO}}(\text{ctx}_k)`$ dan $`P_k^{\text{LOO}} \in (0, 1]`$ berlaku tanpa syarat:

```math
\begin{aligned}
\hat{c}^{\text{LOO}}(\text{ctx}_k) &= \min_{r \in \{1, 2\}} \max\!\Big(0,\; T_r^{(k)}[h_r(\text{ctx}_k)] - n_{x_i, r}^{(c)}\big(h_r(\text{ctx}_k)\big)\Big) \\
\hat{c}^{\text{LOO}}(\text{ctx}_k, b_t) &= \min\!\left(\hat{c}^{\text{LOO}}(\text{ctx}_k),\; \min_{r \in \{1, 2\}} \max\!\Big(0,\; P_r^{(k)}[g_r(\text{ctx}_k, b_t)] - n_{x_i, r}^{(p)}\big(g_r(\text{ctx}_k, b_t)\big)\Big)\right)
\end{aligned}
```

Untuk uji *noise* murni yang tahan ketidakseimbangan kelas maupun kolisi Count-Min, disyaratkan $`n_{\min} \ge 18`$ ($`m = \min(\lfloor n_{\min}/2\rfloor, \max(9, \lfloor 2000/C \rfloor)) \ge 9 \Rightarrow \nu_k \ge m - 1 \ge 8`$): sketsa paruh $`\tilde{\mathcal{S}}_c`$ dilatih pada $`\mathcal{D}_{\text{fit}, c}`$ dan dinilai pada $`\mathcal{D}_{\text{val}, c}`$ yang independen ketat, lalu langsung dibebaskan. Statistik uji berderajat kebebasan Welch--Satterthwaite $`\nu_k`$ adalah:

```math
\Delta H_{i, k} = \left(\frac{1}{C - 1}\sum_{c' \neq y_i} \widetilde{\text{bpb}}_{c', k}(x_i)\right) - \widetilde{\text{bpb}}_{y_i, k}(x_i), \qquad \mathrm{SE}_{\text{strat}, k} = \sqrt{\frac{1}{C^2 m}\sum_{c=1}^C s_{c,k}^2}, \qquad \nu_k = (m - 1)\frac{\left(\sum_{c=1}^C s_{c,k}^2\right)^2}{\sum_{c=1}^C s_{c,k}^4}
```

dengan proteksi nol-varians ($`\sum_c s_{c,k}^2 \le 10^{-18} \Rightarrow z_k = 0`$) dan penolakan $`H_0`$ jika ada orde $`k`$ yang memenuhi $`\overline{\Delta H}_k > 10^{-4}`$ dan $`z_k > t_{1-\alpha_{\text{ord}}, \nu_k}`$, di mana kuantil kritis $`t_{1-\alpha_{\text{ord}}, \nu_k}`$ dihitung secara **eksak** melalui inversi fungsi beta tak-lengkap teregularisasi $`I_{\nu_k/(\nu_k+t^2)}(\nu_k/2, 1/2) = 2\alpha_{\text{ord}}`$ ($`\alpha_{\text{ord}} = 1 - \Phi(3.1) \approx 0.000968`$, galat numerik $`< 10^{-10}`$; FWER asimtotik $`\le 0.0058`$ via CLT, dan aproksimasi dua-momen Behrens--Fisher terkalibrasi baik di bawah galat dalam-stratum Gaussian—eksak bila varians stratum sama—serta aproksimatif pada BPB teks miring sebelum CLT bekerja). Di bawah $`H_0`$, $`\mathbb{E}[\overline{\Delta H}_k \mid \{\tilde{\mathcal{S}}_c\}] \equiv 0`$ berlaku **identik** untuk sembarang ketimpangan kelas maupun sub-/super-normalisasi Count-Min ($`\sum_b P_k \neq 1`$ karena tabel konteks dan transisi terpisah); pada $`m_{\text{fit}}`$ tetap dengan $`m_{\text{val}} \to \infty`$ berlaku $`z_k \xrightarrow{d} \mathcal{N}(0, 1)`$ (sedangkan kasus terkopel $`m_{\text{fit}} = m_{\text{val}} = m \to \infty`$ mensyaratkan kondisi Lindeberg *triangular-array* karena $`\sigma_{c,k}^2(m) \to 0`$). Di bawah sinyal nyata berdukungan sama (rezim minim kolisi $`M \to \infty`$ lebih dulu), $`\overline{\Delta H}_k`$ konvergen ke rata-rata divergensi KL kondisional $`\mathbb{E}_{\text{ctx}_k}[D_{\text{KL}}(P_c(\cdot\mid\text{ctx}_k) \| P_{c'}(\cdot\mid\text{ctx}_k))] > 0`$, dan bila suatu transisi $`(\text{ctx}_k, b)`$ berpeluang positif di $`P_c`$ namun nol di $`P_{c'}`$ pada konteks bersama $`\pi_{c'}^{(k)}(\text{ctx}_k) > 0`$ (atau $`k=0`$) maka $`\overline{\Delta H}_k = \Omega(\log m)`$, sedangkan untuk konteks eksklusif $`\pi_{c'}^{(k)}(\text{ctx}_k)=0`$ ($`\text{ctx}_k = (b_1,\dots,b_k)`$), mengambil prefiks terpanjang sepanjang $`j \in \{0,\dots,k-1\}`$ dengan $`\pi_{c'}^{(j)}(b_1,\dots,b_j) > 0`$ membuat transisi orde-$`j`$ $`(b_1,\dots,b_j) \to b_{j+1}`$ berpeluang nol di $`P_{c'}`$ pada konteks bersama sehingga $`\overline{\Delta H}_j = \Omega(\log m)`$ dengan $`\mathrm{SE}_{\text{strat},j} = O(\log m / \sqrt{m}) \Rightarrow z_j = \Omega(\sqrt{m}) \to +\infty`$, menjamin $`\max_{0 \le j \le k} z_j \to +\infty`$ di semua kasus.

### 2.3 Jalur Numerik (*10-Way Disjoint Dual-Grid Tile Coding*), Guarded Delta-Bytes, & Anomali Lokal
- **10-Way Disjoint Dual-Grid Quantile Codec:** 64-knot *empirical CDF* $`u(v) \in [0, 1 - 10^{-6}]`$ (dijepit ketat $`< 1`$ dengan indeks bin dibatasi pada $`\{5, 17, 63\}`$ dan $`\{6, 18\}`$) mempartisi 255 *byte* tak-nol (`0x01..0xFF`) ke dalam **10 selang peran yang saling lepas berpasangan di setiap orde $`k \ge 0`$**: penanda `0x1E`/`0x1F`, kasar A `0x80..0x85` (6), kasar B `0x86..0x8C` (7), sedang A `0x8D..0x9E` (18), sedang B `0x9F..0xB1` (19), dan halus A `0xB2..0xF1` (64), ditambah ruang tag kolom:
  - $`P \le 48`$ (**1-byte tag**, 9 byte/fitur): $`t_{1,j} = [\text{0x20} + j]`$ (`0x20..0x4F`) dan $`t_{2,j} = [\text{0x50} + j]`$ (`0x50..0x7F`), menjamin $`t_{1,j'} \neq t_{2,j}`$ untuk setiap $`(j, j')`$.
  - $`P > 48`$ (**2-byte tag**, hingga $`43 \times 48 = 2{.}064`$ kolom unik bebas kolisi, 11 byte/fitur): $`t_{1,\text{lo},j} \in [\text{0x20}, \text{0x4F}]`$, $`t_{2,\text{lo},j} \in [\text{0x50}, \text{0x7F}]`$, dan *byte* tag depan $`t_{\text{hi},j}`$ diambil dari ruang khusus $`[\text{0x01}, \text{0x1D}] \cup [\text{0xF2}, \text{0xFF}]`$ (43 nilai) sehingga $`t_{\text{hi}}`$ tidak pernah bertabrakan dengan $`t_{1,\text{lo}}`$ maupun $`t_{2,\text{lo}}`$ pada orde $`k=1`$. Pada tabel murni dengan $`K = 4`$, ia berperilaku sebagai model densitas kuantil univariat/tetangga-bersebelahan yang peka urutan kolom.
- **Boundary- & Zero-MAD-Guarded Delta-Quantized Byte Coding (Sinyal 1D):** untuk sinyal pendek $`L < 3`$ dikembalikan `[0x00]`. Untuk $`L \ge 3`$, skala MAD dilindungi oleh $`+ 10^{-6}`$ terhadap pembagian nol pada sinyal konstan/gelombang kotak bebas-*noise* ($`\hat{\sigma}_0 = 1.4826\,\text{MAD}(\mathbf{x}) + 10^{-6}`$), dan kedua turunan diberi *padding* nol di $`t=0`$ ($`d_{1,0} = 0`$, $`d_{1,t} = z_t - z_{t-1}`$; $`d_{2,0} = 0`$, $`d_{2,t} = z_{1,t} - z_{1,t-1}`$) sehingga ketiga kanal sejajar tepat sepanjang $`L`$ dan di-*interleave* menjadi $`3L`$ byte ke rentang saling lepas (`0x20..0x2F`, `0x40..0x4F`, `0x60..0x6F`).
- **Deteksi Anomali Tanpa Label:** untuk $`L = 0`$ dikembalikan $`A(\emptyset) = 8.0`$; untuk $`L \ge 1`$, dengan profil kejutan $`s_t = -\log_2 P_{\min(t, K)}(b_t \mid \text{ctx}_{\min(t, K)}(t))`$ dan lebar jendela $`w_{\text{eff}} = \min(w, L)`$:

```math
A(x) = \frac{1}{2}\left(\frac{1}{L}\sum_{t=0}^{L-1} s_t\right) + \frac{1}{2}\max_{0 \le r \le L - w_{\text{eff}}}\left(\frac{1}{w_{\text{eff}}}\sum_{t=r}^{r+w_{\text{eff}}-1} s_t\right)
```

---

## 3. Hasil Eksperimen Utama (Algoritma Terpadu & Baseline Sepadan)

*Lingkungan pengujian:* AMD Ryzen 5 PRO 3500U (4C/8T, 14 GiB RAM, Linux), Python 3.13.13, NumPy 2.5.3, SciPy 1.18.1, `scikit-learn` 1.9.1. **Seluruh angka Python dan Rust di bawah ini menjalankan algoritma terpadu Bagian 2 yang identik** (Split-Sample MDL Student-$`t`$ eksak + exact per-table 2-hash LOO + tag Dual-Grid saling lepas global) pada pembagian 75%/25% terstratifikasi ketat.

### 3.1 Skala $`O(N)`$, Rerata 5-Seed, & Baseline Teks Streaming/Luring pada 6-Kelas 20 Newsgroups
6 kelas tetap: `comp.graphics`, `rec.sport.baseball`, `sci.med`, `sci.space`, `soc.religion.christian`, `talk.politics.guns` ($`N = 5{.}851`$, tanpa *header/footer/quotes*).

| Ukuran ($`N_{\text{tr}} / N_{\text{te}}`$) | `gzip + kNN` ($`O(N^2)`$) | Py / Rust (`seed=42`) | **Rust 5-Seed (`0..4`)** | **Fit / Pred Rust** |
|---:|---|---|---|---|
| **300** (225 / 75), $`b=18`$ | 41.33% (1.49s) | 68.00% / 68.00% | **70.40% +/- 4.95%** | **0.59s / 0.06s** ($`z=5.6`$) |
| **600** (450 / 150), $`b=18`$ | 37.33% (5.70s) | 67.33% / 67.33% | **78.40% +/- 4.06%** | **1.10s / 0.10s** ($`z=14.3`$) |
| **1.600** (1200 / 400), $`b=18`$ | 49.50% (43.01s -- 28.9x!) | 82.50% / 82.50% | **82.70% +/- 1.48%** | **2.67s / 0.25s** (4.51x!, $`z=24.2`$) |
| **5.851** (4388 / 1463), $`b=19`$ | `>5` menit ($`O(N^2)`$) | **87.97% / 87.97%** | **87.87% +/- 0.49%** | **9.08s / 0.90s** ($`z=55.6`$) |

- **Baseline luring (waktu vektorisasi + fit dipisah transparan):** **`CharTFIDF(1-6g, 100k)+LinearSVC` = 89.27%** (`vec=20.86s` + `fit=5.06s`, uji `5.08s+0.04s`); `CharTFIDF+ComplementNB` = `87.29%` (`vec=20.86s` + `fit=0.13s`); `WordTFIDF(20k, 1-2g)+LogReg` = `86.88%` (`vec=2.31s` + `fit=3.97s` = `6.28s` total — lebih cepat dari Rust EntroSketch `9.08s`).
- **Baseline *streaming* tanpa kosakata (*zero-vocab*):** `HashingVectorizer(char 1-6g, 2^19, signed)+SGD(200)` = `85.03%` (`vec=25.97s` + `fit=17.16s`); `HashingVectorizer(raw)+ComplementNB` = `84.76%` (`vec=9.73s` + `fit=0.39s`); `ResoHD` = `77.58%` (kanal IDF 512-dim; `74.2%` dasar).

#### Kurva Pareto RAM--Akurasi--Latensi pada 20 Newsgroups Penuh (`N=5.851`, Rust)
*(Default `K=5, b=19` ditetapkan a priori sebelum sapuan — nol test-set tuning.)*

| Konfig `(K, b)` | Slot `M=2^b` | Total RAM (`C=6`) | Akurasi Uji | Total Waktu (Fit+Pred) |
|---|---:|---:|---:|---:|
| `(5, 16)` | 65.536 | **35 MiB** (8x hemat) | 87.83% | 7.22s |
| `(5, 17)` | 131.072 | **70 MiB** (4x hemat) | **88.38%** | 8.99s |
| `(5, 18)` | 262.144 | 140 MiB | 87.29% | 9.53s |
| `(5, 19)` (default) | 524.288 | 280 MiB | 87.97% | 10.13s |
| `(3, 18)` | 262.144 | 84 MiB | **88.11%** | **3.99s** |
| `(4, 18)` | 262.144 | 112 MiB | 87.35% | 6.59s |
| `(6, 18)` | 262.144 | 168 MiB | 87.42% | 13.95s |

### 3.2 Ringkasan Lintas-Domain (Korpus Non-Tabular Publik Nyata + Kontrol Sintetis) & 1.000 Uji *Noise*

| Benchmark | Baselines | **EntroSketch (Terpadu)** | Rerata 5-Seed / Temuan |
|---|---|---|---|
| **CSIC 2010 HTTP Nyata** (Clf, 10k) | `HashVec+SGD`: 79.16% \| **`TFIDF+SVC`: 98.36%** | **97.04%** (`3.18s` / `0.24s`) | **+17.88%** vs streaming, 9--11x cepat |
| **CSIC 2010 HTTP Nyata** (Anom, 61k) | `len`: 0.711 \| `zlib(zdict)`: 0.835 / 0.856* | **0.8321** (`b=20`) / **0.9336*** (`b=19`) | **+0.077 AUC***, 2.1x cepat (`30 us/req`) |
| **UCR ECG5000 Nyata** (Clf, 5-seed) | `FFT+LR`: 97.6% \| **`HGBDT`: 99.1%** | 93.78% +/- 0.59% (`1.66s`) | Konfirmasi hilang amp/fase delta-bytes |
| **UCR ECG5000 Nyata** (Anom, AUC) | `AR(4)`: 0.309 \| `SW-IF`: 0.818 \| **`Flat IF`: 0.948** | 0.7853 (`0.61s`) | Delta-bytes invarian-geser |
| **Raw Binary Protocols** (4 cls, `N=2400`) | `gzip+kNN` (550): 62.0% | **99.83%** (0.35s Rust) | **99.90% +/- 0.08%** |
| **1D Waveforms** (4 cls, `N=2000`) | `RF`: 92.8% \| `FFT+LR`: 96.0% \| **`HGBDT`: 98.4%** | 96.00% (delta-bytes) | **97.20% +/- 0.95%** |
| **Spambase** (`N=4.6k, P=57 > 48`) | ASCII: 89.23% \| **`HGBDT`: 95.66%** | Dual-Grid (2B tag): 90.96% | **91.73% +/- 1.10%** |
| **MagicTelescope** (`N=19k, P=10 <= 48`) | ASCII: 73.71% \| **`HGBDT`: 88.35%** | Dual-Grid (1B tag): 83.43% | **83.58% +/- 0.32%** |
| **Adult Raw Dicts** (`N=15k`) | ASCII: 85.31% \| **`HGBDT*`: 86.56%** | Dual-Grid: 83.97% | **84.16% +/- 0.33%** |
| **Anomali: HTTP Panjang-Setara** | `len`: 0.5075 \| `zlib(zdict)` / `Markov-5`: 1.0000 | **ROC-AUC = 1.0000** (7.6ms pred) | **1.0000 +/- 0.0000** (`w=8..32`) |
| **Anomali: Glitch Sinyal 1D** | `IF(datar)`: 0.9680 \| `SW-IF` / `AR(4)`: 1.0000 | **ROC-AUC = 0.9989** (10.7ms pred) | **0.9992 +/- 0.0003** |
| **1.000 Uji Noise Murni** (incl. $`m=10`$ 99/1) | FWER nominal $`\le 0.58\%`$ | **0/1.000 FP (0.00%)** (CI $`\le 0.37\%`$) | 5/5 daya uji di 99.5/0.5 |
| **Uji Kejujuran: XOR Byte 5 $`\oplus`$ Byte 45** | **ResoHD**: **100.0%** | **50.6%** (batas lokal) | Saling melengkapi |

*Catatan anomali HTTP panjang-setara: setiap payload injeksi ditempatkan menggantikan substring berpanjang persis sama di dalam log normal yang panjangnya bervariasi lebar (`72..148` byte), sehingga `len(doc)` tidak memiliki jalan pintas (`AUC = 0.5075`), sementara `CharTFIDF(2-5g)+OneClassSVM` terbalik di `0.1717` karena $`n`$-gram injeksi baru dibuang sebagai out-of-vocabulary dan normalisasi $`L_2`$ membesarkan bobot boilerplate normal sisanya.*

---

## 4. Benchmark Terpadu Python vs. Native Pure-Rust (Paritas 4-Desimal 6/6)

| Benchmark Kanonis | Param | Metrik Py / Rust | Fit Py -> Rust | Pred Py -> Rust | Percepatan |
|---|---|---|---|---|---|
| **Raw Binary Protocols** (4 cls, `N=2.4k`) | `K=4, b=17` | **99.83% / 99.83%** | `0.840s` -> **`0.345s`** | `110.4ms` -> **`20.7ms`** | **2.4x / 5.3x** |
| **Real 20 Newsgroups UTF-8** (6 cls, `N=5.85k`) | `K=5, b=19` | **87.97% / 87.97%** | `42.004s` -> **`9.084s`** | `5.955s` -> **`0.900s`** | **4.6x / 6.6x** |
| **1D Waveforms Delta-Bytes** (4 cls, `N=2k`) | `K=4, b=17` | **96.00% / 96.00%** | `3.729s` -> **`0.702s`** | `434.4ms` -> **`48.7ms`** | **5.3x / 8.9x** |
| **Real Spambase Dual-Grid** (`N=4.6k, P=57`) | `K=4, b=18` | **90.96% / 90.96%** | `10.991s` -> **`1.766s`** | `1061.3ms` -> **`89.8ms`** | **6.2x / 11.8x** |
| **HTTP Length-Matched Anomaly** (`2k` / `800`) | `K=5, b=17` | **1.0000 / 1.0000** | `0.721s` -> **`0.218s`** | `70.9ms` -> **`7.6ms`** | **3.3x / 9.3x** |
| **1D Signal Glitch Anomaly** (`1k` / `500`) | `K=4, b=17` | **0.9989 / 0.9989** | `1.019s` -> **`0.172s`** | `185.8ms` -> **`10.7ms`** | **5.9x / 17.3x** |

- **Verifikasi 5-Seed Dataset Nyata (Rust, `seeds=0..4`):** 20 Newsgroups **`87.87% +/- 0.49%`**, Spambase **`91.73% +/- 1.10%`**, MagicTelescope **`83.58% +/- 0.32%`** *(pada `seed=42`, `83.43%` Rust vs `83.24%` Py karena perbedaan PRNG `SplitMix64` vs `PCG64` pada subsampling 4.000 dokumen kalibrator LLR saat $`N_{\text{train}} > 4.000`$)*, Adult Dicts **`84.16% +/- 0.33%`** (`seed=42`: `83.97% / 83.97%` identik Py & Rust).

---

## 5. Keterbatasan Jujur & Berkas
1. Titik buta terhadap interaksi XOR jarak jauh (`> K` byte).
2. Dual-Grid tabular ($`K=4`$) peka urutan kolom (dengan kebocoran konteks lintas-grid pada $`k \ge 3`$ untuk $`P \le 48`$) dan tertinggal 2.6--5.1% dari `HistGBDT` pada tabel bersih (1.25% pada Adult memakai ASCII mentah).
3. RAM tumbuh linear terhadap jumlah kelas $`C`$ (`280 MiB` untuk 6 kelas, `840 MiB` untuk 20 kelas pada $`b=19`$, meski $`b=16\text{--}17`$ mempertahankan `87.83--88.38%` pada 20 Newsgroups dalam `35--70 MiB`), dan token acak berentropi tinggi (seperti *cookie* `JSESSIONID` 32-byte pada CSIC 2010 mentah) dapat menjenuhkan sketsa sempit bila tidak disamarkan atau diperbesar ke $`b \ge 19\text{--}20`$.
4. Syarat $`n_{\min} \ge 18`$ ($`m \ge 9`$) menetapkan batas abstain keras (`signal_detected = false`) bila kelas paling minoritas memiliki `< 18` sampel latih, dan pada ketimpangan kelas ekstrem dengan sinyal lemah, *subsampling* setara ($`2m \le n_{\min}`$) mengorbankan daya deteksi demi ketakbiasan nol eksak.
5. Operasi $`\max_r`$ pada deteksi anomali menimbulkan bias panjang pada log normal berpanjang sangat heterogen, sedangkan *delta-bytes* MAD per-sampel menghapus *DC offset*/skala dan memperbesar derau $`< 10^{-5}`$ pada segmen datar.

- Paper Bahasa Inggris: [entrosketch.tex](./entrosketch.tex) / [entrosketch.pdf](./entrosketch.pdf)
- Paper Bahasa Indonesia: [entrosketch_id.tex](./entrosketch_id.tex) / [entrosketch_id.pdf](./entrosketch_id.pdf)
- Skrip Reproduksi Multi-Seed Mandiri: [code/repro_multiseed.py](./code/repro_multiseed.py)
- Kode Prototipe & Benchmark: [code/entrosketch.py](./code/entrosketch.py), [code/bench_entrosketch.py](./code/bench_entrosketch.py)
