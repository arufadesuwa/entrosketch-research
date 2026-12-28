"""
Standalone Multi-Seed Statistical Verification Script for EntroSketch.

Uses the standalone Python/NumPy reference implementation in `code/entrosketch.py`
and canonical generators in `code/bench_entrosketch.py` with zero external
packages beyond numpy and scikit-learn.

Usage:
    python code/repro_multiseed.py [--seeds 0 1 2 3 4]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_entrosketch as be
from entrosketch import EntroSketchAnomalyDetector, EntroSketchClassifier


def run_multi_seed_verification(seeds: List[int]) -> None:
    print(f"=== EntroSketch Multi-Seed Statistical Verification (seeds={seeds}) ===")
    bin_accs, sig_accs, anom_aucs, lm_aucs = [], [], [], []
    noise_bal_flags, noise_bal_zs = [], []
    noise_imb_flags, noise_imb_zs = [], []

    for s in seeds:
        X, y = be.make_binary_protocols(2400, seed=s)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=s, stratify=y)
        m = EntroSketchClassifier(max_order=4, sketch_bits=17).fit(X_tr, y_tr)
        bin_accs.append(float(accuracy_score(y_te, m.predict(X_te))))

        X, y = be.make_1d_signals(2000, 128, seed=s)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=s, stratify=y)
        m = EntroSketchClassifier(max_order=4, sketch_bits=17).fit(X_tr, y_tr)
        sig_accs.append(float(accuracy_score(y_te, m.predict(X_te))))

        norm_tr, test_docs, y_anom = be.make_http_anomaly_logs(seed=s)
        det = EntroSketchAnomalyDetector(max_order=5, sketch_bits=17, window_size=16).fit(norm_tr)
        anom_aucs.append(float(roc_auc_score(y_anom, det.score_samples(test_docs))))

        lm_tr, lm_te, y_lm = be.make_length_matched_http_anomaly_logs(seed=s)
        det_lm = EntroSketchAnomalyDetector(max_order=5, sketch_bits=17, window_size=16).fit(lm_tr)
        lm_aucs.append(float(roc_auc_score(y_lm, det_lm.score_samples(lm_te))))

        rng = np.random.default_rng(1000 + s)
        docs_n = [rng.integers(0, 256, size=64, dtype=np.uint8).tobytes() for _ in range(1000)]
        y_n = rng.integers(0, 2, size=1000)
        mn = EntroSketchClassifier(max_order=5, sketch_bits=16).fit(docs_n, y_n)
        noise_bal_flags.append(bool(mn.signal_detected_))
        noise_bal_zs.append(round(float(mn.mdl_z_score_), 2))

        # 90/10 imbalanced pure-noise structured text test (verifies size-matched split-sample MDL guard)
        rng_i = np.random.default_rng(2000 + s)
        vocab = [b"GET ", b"POST ", b"/api/v1/", b"status=200 ", b"uid=", b"lat=", b"ok\n", b"host=web "]
        docs_i = [b"".join(vocab[j] for j in rng_i.integers(0, len(vocab), size=14)) for _ in range(2000)]
        y_i = (rng_i.random(2000) < 0.10).astype(int)
        mi = EntroSketchClassifier(max_order=5, sketch_bits=16).fit(docs_i, y_i)
        noise_imb_flags.append(bool(mi.signal_detected_))
        noise_imb_zs.append(round(float(mi.mdl_z_score_), 2))

    print(f"Raw Binary Protocols (K=4,b=17): {np.mean(bin_accs):.4f} +/- {np.std(bin_accs):.4f} | per-seed={[round(v, 4) for v in bin_accs]}")
    print(f"1D Waveforms         (K=4,b=17): {np.mean(sig_accs):.4f} +/- {np.std(sig_accs):.4f} | per-seed={[round(v, 4) for v in sig_accs]}")
    print(f"HTTP/JSON Anomalies  (K=5,b=17): {np.mean(anom_aucs):.4f} +/- {np.std(anom_aucs):.4f} | per-seed={[round(v, 4) for v in anom_aucs]}")
    print(f"HTTP Length-Matched  (K=5,b=17): {np.mean(lm_aucs):.4f} +/- {np.std(lm_aucs):.4f} | per-seed={[round(v, 4) for v in lm_aucs]}")
    print(f"Pure-Noise Balanced (50/50)    : signal_detected={noise_bal_flags} | z={noise_bal_zs}")
    print(f"Pure-Noise Imbalanced (90/10)  : signal_detected={noise_imb_flags} | z={noise_imb_zs}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone multi-seed verification for EntroSketch.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Random seeds to evaluate")
    args = parser.parse_args()
    run_multi_seed_verification(args.seeds)


if __name__ == "__main__":
    main()
