"""
EntroSketch: Linear-Time Multi-Order Byte/Entropy Context-Sketch Learner
Zero-schema O(N) compression-based ML with:
  1. Pure raw-byte streaming Count-Min Multi-Order PPM/KT Context Sketch (O(N) train, O(L*C) predict —
     replaces O(N^2) gzip+kNN!).
  2. Exact Document-Level Leave-One-Out (LOO) Bits-Per-Byte + Background-Subtracted LLR Calibration
     + Shannon MDL Pure-Noise Detector (empirical Mutual Information bit-gain).
  3. Dual-Grid Hierarchical Multi-Resolution Quantile Byte Serialization so continuous numbers
     preserve smooth metric distance inside a pure byte compressor (plus delta-byte coding for 1D signals!).
  4. Built-in Unsupervised Anomaly Detector combining global BPB + sliding local-surprise window BPB.
  5. Single-pass online streaming partial_fit().
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression


# ---------------------------------------------------------------------------
# Fast vectorized 64-bit SplitMix hashing for byte n-grams (C-speed in NumPy)
# ---------------------------------------------------------------------------

_SENTINEL = np.uint64(256)  # Out-of-band document delimiter (never collides with bytes 0..255!)
_M1 = np.uint64(0x9E3779B97F4A7C15)
_M2 = np.uint64(0xBF58476D1CE4E5B9)
_M3 = np.uint64(0x94D049BB133111EB)
_BASE = np.uint64(263)


def _betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b) via Lentz continued fraction (~1e-14)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc_reg(b, a, 1.0 - x)
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d0 = 1.0 - qab * x / qap
    d = 1.0 / (math.copysign(max(abs(d0), 1e-30), d0) if d0 != 0.0 else 1e-30)
    h = d
    for m in range(1, 101):
        m2 = 2.0 * m
        aa1 = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa1 * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa1 / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa2 = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa2 * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa2 / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return min(1.0, max(0.0, front * h))


def _student_t_crit(z: float, df: float) -> float:
    """Exact Student-t upper-tail critical value t_{1 - alpha, df} where alpha = 1 - Phi(z)."""
    if z <= 0.0:
        return 0.0
    nu = max(1.0, float(df))
    if nu > 1e7:
        return float(z)
    alpha = min(0.499999, max(1e-15, 0.5 * math.erfc(z / math.sqrt(2.0))))
    a = 0.5 * nu
    lo = float(z)
    hi = max(16.0, float(z) * 4.0)
    while 0.5 * _betainc_reg(a, 0.5, nu / (nu + hi * hi)) > alpha and hi < 1e12:
        lo = hi
        hi *= 2.0
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if 0.5 * _betainc_reg(a, 0.5, nu / (nu + mid * mid)) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _mix64(x: np.ndarray, seed: np.uint64) -> np.ndarray:
    z = (x ^ seed) * _M1
    z = (z ^ (z >> np.uint64(30))) * _M2
    z = (z ^ (z >> np.uint64(27))) * _M3
    return z ^ (z >> np.uint64(31))


# ---------------------------------------------------------------------------
# Dual-Grid Hierarchical Multi-Resolution Quantile Byte Serializer
# ---------------------------------------------------------------------------

class NumericQuantileByteCodec:
    """
    Maps continuous numbers into a 9-byte (P <= 48) or 11-byte (P > 48) Dual-Grid hierarchical
    byte stream partitioning {0x01..0xFF} into 10 pairwise-disjoint role intervals across all
    orders k >= 0 (up to 43 * 48 = 2,064 unique collision-free columns):
      - t_hi (P > 48): [0x01..0x1D] U [0xF2..0xFF] (43 bytes)
      - Markers      : 0x1E (Grid A), 0x1F (Grid B)
      - t_1 / t_{1,lo}: [0x20..0x4F] (48 bytes) | t_2 / t_{2,lo}: [0x50..0x7F] (48 bytes)
      - Coarse       : [0x80..0x85] (Grid A, 6) | [0x86..0x8C] (Grid B, 7)
      - Medium       : [0x8D..0x9E] (Grid A, 18)| [0x9F..0xB1] (Grid B, 19)
      - Fine         : [0xB2..0xF1] (Grid A, 64)
    """

    def __init__(self, n_knots: int = 64):
        self.n_knots = n_knots

    def fit(self, values: np.ndarray) -> "NumericQuantileByteCodec":
        finite = values[np.isfinite(values)]
        if len(finite) < 4:
            self.xs_ = np.array([0.0, 1.0], dtype=np.float64)
            self.ps_ = np.array([0.5, 0.5], dtype=np.float64)
            return self
        qs = np.linspace(0.002, 0.998, self.n_knots)
        raw_x = np.quantile(finite, qs)
        uniq_x = np.unique(raw_x)
        if len(uniq_x) < 2:
            self.xs_ = np.array([uniq_x[0], uniq_x[0] + 1.0], dtype=np.float64)
            self.ps_ = np.array([0.5, 0.5], dtype=np.float64)
            return self
        s_fin = np.sort(finite)
        p_l = np.searchsorted(s_fin, uniq_x, side="left")
        p_r = np.searchsorted(s_fin, uniq_x, side="right")
        self.xs_ = uniq_x.astype(np.float64)
        self.ps_ = np.clip(0.5 * (p_l + p_r) / len(finite), 0.0, 0.999999).astype(np.float64)
        return self

    def encode_scalar(self, val: float, key_tag: int, wide_tag: bool = False) -> bytes:
        u = float(np.interp(val, self.xs_, self.ps_)) if math.isfinite(val) else 0.5
        # Exact 10-way disjoint partition of 0x01..0xFF across all orders k >= 0!
        c_a = int(min(5, u * 6.0))
        m_a = int(min(17, u * 18.0))
        f_a = int(min(63, u * 64.0))
        c_b = int(min(6, u * 6.0 + 0.5))
        m_b = int(min(18, u * 18.0 + 0.5))
        if not wide_tag:
            rem = key_tag % 48
            return bytes([
                0x1E, 0x20 + rem, 0x80 + c_a, 0x8D + m_a, 0xB2 + f_a,
                0x1F, 0x50 + rem, 0x86 + c_b, 0x9F + m_b,
            ])
        idx = key_tag % (43 * 48)
        h = idx // 48
        t_hi = (0x01 + h) if h < 29 else (0xF2 + (h - 29))
        rem = idx % 48
        return bytes([
            0x1E, t_hi, 0x20 + rem, 0x80 + c_a, 0x8D + m_a, 0xB2 + f_a,
            0x1F, t_hi, 0x50 + rem, 0x86 + c_b, 0x9F + m_b,
        ])


def encode_signal_to_bytes(sig: np.ndarray) -> bytes:
    """
    Encode a 1D continuous waveform/time-series into delta-quantized bytes capturing
    amplitude, 1st derivative (velocity/frequency), and 2nd derivative (curvature)!
    """
    arr = np.asarray(sig, dtype=np.float64).ravel()
    if len(arr) < 3:
        return b"\x00"
    m = float(np.median(arr))
    sd = float(1.4826 * np.median(np.abs(arr - m))) + 1e-6
    z = np.clip((arr - m) / sd, -3.0, 3.0)
    d1 = np.diff(z, prepend=z[0])
    d1_sd = float(1.4826 * np.median(np.abs(d1))) + 1e-6
    z1 = np.clip(d1 / d1_sd, -3.0, 3.0)
    d2 = np.diff(z1, prepend=z1[0])
    d2_sd = float(1.4826 * np.median(np.abs(d2))) + 1e-6
    z2 = np.clip(d2 / d2_sd, -3.0, 3.0)

    b0 = np.clip(((z + 3.0) / 6.0 * 16.0).astype(np.int32), 0, 15) + 0x20
    b1 = np.clip(((z1 + 3.0) / 6.0 * 16.0).astype(np.int32), 0, 15) + 0x40
    b2 = np.clip(((z2 + 3.0) / 6.0 * 16.0).astype(np.int32), 0, 15) + 0x60
    interleaved = np.empty(len(arr) * 3, dtype=np.uint8)
    interleaved[0::3] = b0
    interleaved[1::3] = b1
    interleaved[2::3] = b2
    return interleaved.tobytes()


class UniversalByteSerializer:
    """
    Converts ANY input (raw bytes, raw str, 1D signal tuple, dict/JSON, tabular 2D array)
    into a clean byte stream while preserving continuous numeric distance!
    """

    def __init__(self, numeric_aware: bool = True, max_bytes: int = 8192):
        self.numeric_aware = numeric_aware
        self.max_bytes = max_bytes
        self.codecs_: Dict[str, NumericQuantileByteCodec] = {}
        self.key_ids_: Dict[str, int] = {}

    def _get_key_id(self, k: str) -> int:
        kid = self.key_ids_.get(k)
        if kid is None:
            kid = len(self.key_ids_)
            self.key_ids_[k] = kid
        return kid

    def _collect_dict_nums(self, obj: Any, prefix: str, out: Dict[str, List[float]]) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                self._collect_dict_nums(v, f"{prefix}.{k}" if prefix else str(k), out)
        elif isinstance(obj, (int, float, np.integer, np.floating)) and not isinstance(obj, bool):
            fv = float(obj)
            if math.isfinite(fv):
                out[prefix].append(fv)

    def _serialize_dict(self, obj: Any, prefix: str, parts: List[bytes]) -> None:
        if obj is None:
            return
        if isinstance(obj, dict):
            for k in sorted(obj.keys(), key=str):
                self._serialize_dict(obj[k], f"{prefix}.{k}" if prefix else str(k), parts)
        elif isinstance(obj, bool):
            parts.append(f"\x1c{prefix}={'T' if obj else 'F'}".encode("utf-8"))
        elif isinstance(obj, (int, float, np.integer, np.floating)):
            fv = float(obj)
            if not math.isfinite(fv):
                return
            if self.numeric_aware and prefix in self.codecs_:
                kid = self._get_key_id(prefix)
                parts.append(self.codecs_[prefix].encode_scalar(fv, kid, wide_tag=(len(self.codecs_) > 48)))
            else:
                parts.append(f"\x1c{prefix}={fv:.4g}".encode("utf-8"))
        elif isinstance(obj, bytes):
            parts.append(b"\x1c" + prefix.encode("utf-8") + b"=" + obj[: self.max_bytes])
        elif isinstance(obj, str):
            parts.append(f"\x1c{prefix}={obj}".encode("utf-8", errors="ignore"))
        elif isinstance(obj, (list, tuple, set, frozenset)):
            items = sorted(obj, key=str) if isinstance(obj, (set, frozenset)) else obj
            parts.append(f"\x1c{prefix}=[".encode("utf-8"))
            for item in items[:64]:
                self._serialize_dict(item, prefix, parts)
            parts.append(b"]")
        else:
            parts.append(f"\x1c{prefix}={obj}".encode("utf-8", errors="ignore"))

    def fit_transform(self, X: Any) -> List[bytes]:
        if isinstance(X, np.ndarray) and X.ndim == 2 and np.issubdtype(X.dtype, np.number):
            X_arr = np.asarray(X, dtype=np.float64)
            P = X_arr.shape[1]
            self.is_tabular_ = True
            if self.numeric_aware:
                for j in range(P):
                    k = f"f{j}"
                    self._get_key_id(k)
                    self.codecs_[k] = NumericQuantileByteCodec(64).fit(X_arr[:, j])
            return self.transform(X_arr)

        self.is_tabular_ = False
        if len(X) > 0 and isinstance(X[0], dict) and self.numeric_aware:
            num_vals: Dict[str, List[float]] = defaultdict(list)
            for rec in X:
                self._collect_dict_nums(rec, "", num_vals)
            for k, vals in num_vals.items():
                self._get_key_id(k)
                self.codecs_[k] = NumericQuantileByteCodec(64).fit(np.asarray(vals, dtype=np.float64))
        return self.transform(X)

    def transform(self, X: Any) -> List[bytes]:
        if isinstance(X, np.ndarray) and X.ndim == 2 and np.issubdtype(X.dtype, np.number):
            X_arr = np.asarray(X, dtype=np.float64)
            N, P = X_arr.shape
            out: List[bytes] = []
            if self.numeric_aware:
                # Vectorized quantile lookup for speed!
                u_mat = np.empty((N, P), dtype=np.float64)
                for j in range(P):
                    codec = self.codecs_[f"f{j}"]
                    col = X_arr[:, j]
                    u_mat[:, j] = np.interp(np.where(np.isfinite(col), col, codec.xs_[len(codec.xs_) // 2]), codec.xs_, codec.ps_)
                c_a = np.minimum(5, (u_mat * 6.0).astype(np.int32)) + 0x80
                m_a = np.minimum(17, (u_mat * 18.0).astype(np.int32)) + 0x8D
                f_a = np.minimum(63, (u_mat * 64.0).astype(np.int32)) + 0xB2
                c_b = np.minimum(6, (u_mat * 6.0 + 0.5).astype(np.int32)) + 0x86
                m_b = np.minimum(18, (u_mat * 18.0 + 0.5).astype(np.int32)) + 0x9F
                if P <= 48:
                    buf = np.empty((N, P, 9), dtype=np.uint8)
                    rems = np.array([j % 48 for j in range(P)], dtype=np.uint8)
                    tags1 = 0x20 + rems
                    tags2 = 0x50 + rems
                    buf[:, :, 0] = 0x1E
                    buf[:, :, 1] = tags1[None, :]
                    buf[:, :, 2] = c_a
                    buf[:, :, 3] = m_a
                    buf[:, :, 4] = f_a
                    buf[:, :, 5] = 0x1F
                    buf[:, :, 6] = tags2[None, :]
                    buf[:, :, 7] = c_b
                    buf[:, :, 8] = m_b
                    flat = buf.reshape(N, P * 9)
                else:
                    buf = np.empty((N, P, 11), dtype=np.uint8)
                    idx = np.array([j % (43 * 48) for j in range(P)], dtype=np.int32)
                    h = idx // 48
                    t_hi = np.where(h < 29, 0x01 + h, 0xF2 + (h - 29)).astype(np.uint8)
                    rems = (idx % 48).astype(np.uint8)
                    t1_lo = 0x20 + rems
                    t2_lo = 0x50 + rems
                    buf[:, :, 0] = 0x1E
                    buf[:, :, 1] = t_hi[None, :]
                    buf[:, :, 2] = t1_lo[None, :]
                    buf[:, :, 3] = c_a
                    buf[:, :, 4] = m_a
                    buf[:, :, 5] = f_a
                    buf[:, :, 6] = 0x1F
                    buf[:, :, 7] = t_hi[None, :]
                    buf[:, :, 8] = t2_lo[None, :]
                    buf[:, :, 9] = c_b
                    buf[:, :, 10] = m_b
                    flat = buf.reshape(N, P * 11)
                for i in range(N):
                    out.append(flat[i].tobytes()[: self.max_bytes])
            else:
                for i in range(N):
                    s = " ".join(f"f{j}={X_arr[i, j]:.4g}" for j in range(P))
                    out.append(s.encode("ascii")[: self.max_bytes])
            return out

        out = []
        for item in X:
            if isinstance(item, (bytes, bytearray)):
                out.append(bytes(item[: self.max_bytes]))
            elif isinstance(item, str):
                out.append(item.encode("utf-8", errors="ignore")[: self.max_bytes])
            elif isinstance(item, tuple) and len(item) == 2 and item[0] == "signal":
                out.append(encode_signal_to_bytes(item[1])[: self.max_bytes])
            elif isinstance(item, np.ndarray) and item.ndim == 1:
                out.append(encode_signal_to_bytes(item)[: self.max_bytes])
            elif isinstance(item, dict):
                parts: List[bytes] = []
                self._serialize_dict(item, "", parts)
                out.append(b"".join(parts)[: self.max_bytes])
            else:
                out.append(str(item).encode("utf-8", errors="ignore")[: self.max_bytes])
        return out


# ---------------------------------------------------------------------------
# Streaming 2-Hash Count-Min Multi-Order PPM Byte Context Sketch
# ---------------------------------------------------------------------------

class ByteContextSketch:
    """
    Fixed-memory O(1)-RAM streaming multi-order byte language model (orders 0..max_order).
    Uses exact counts for order 0 (256 bytes) and 2-hash Count-Min Sketches for orders 1..K,
    computing recursive smoothed PPM/KT probabilities in fully vectorized NumPy!
    """

    def __init__(self, max_order: int = 5, sketch_bits: int = 18):
        self.max_order = max_order
        self.sketch_bits = sketch_bits
        self.table_size = 1 << sketch_bits
        self.mask = np.uint64(self.table_size - 1)

        # Order 0: exact byte histogram
        self.c0_ = np.zeros(256, dtype=np.uint32)
        self.total_bytes_: int = 0

        # Orders 1..max_order: 2-hash Count-Min tables for context counts & (context, byte) pair counts
        self.ctx_t1_ = [np.zeros(self.table_size, dtype=np.uint32) for _ in range(max_order)]
        self.ctx_t2_ = [np.zeros(self.table_size, dtype=np.uint32) for _ in range(max_order)]
        self.pair_t1_ = [np.zeros(self.table_size, dtype=np.uint32) for _ in range(max_order)]
        self.pair_t2_ = [np.zeros(self.table_size, dtype=np.uint32) for _ in range(max_order)]

        # Smooth Dirichlet/KT backoff alphas (higher base prevents over-betting on 1-count random collisions!)
        base_alphas = [1.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.2, 1.0]
        self.alphas_ = [base_alphas[min(k, len(base_alphas) - 1)] for k in range(max_order + 1)]

    @staticmethod
    def _concat_docs(docs: Sequence[bytes], pad: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Concatenate docs separated by `pad` out-of-band SENTINEL (256) tokens so rolling
        n-grams NEVER cross document boundaries! Returns (arr_u64, doc_slices).
        """
        total_len = sum(len(d) + pad for d in docs)
        buf = np.full(total_len, _SENTINEL, dtype=np.uint64)
        slices = np.empty((len(docs), 2), dtype=np.int64)
        pos = 0
        for i, d in enumerate(docs):
            n = len(d)
            if n > 0:
                buf[pos : pos + n] = np.frombuffer(d, dtype=np.uint8)
            slices[i, 0] = pos
            slices[i, 1] = pos + n
            pos += n + pad
        return buf, slices

    def _compute_order_hashes(self, buf: np.ndarray) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """
        Vectorized rolling hashes for orders 1..max_order on concatenated buffer.
        Returns (valid_byte_mask, list of (valid_mask_k, ctx_hash_k, pair_hash_k) for k=1..max_order).
        """
        valid0 = buf < _SENTINEL
        L = len(buf)
        results: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if L <= 1:
            return valid0, results

        # Rolling polynomial hash over valid (non-sentinel) windows
        ctx_h = buf[:-1].copy()
        ctx_valid = valid0[:-1].copy()
        for k in range(1, self.max_order + 1):
            if L <= k:
                break
            nxt = buf[k:]
            nxt_valid = valid0[k:]
            # Position valid iff all k context bytes AND next byte are < 256
            v_mask = ctx_valid & nxt_valid
            pair_h = ctx_h * _BASE + nxt
            results.append((v_mask, ctx_h, pair_h))
            # Advance rolling hash for order k+1
            if k < self.max_order and L > k + 1:
                ctx_h = pair_h[:-1]
                ctx_valid = v_mask[:-1]
        return valid0, results

    def update(self, docs: Sequence[bytes]) -> "ByteContextSketch":
        """Single-pass vectorized O(total bytes) streaming update!"""
        if not docs:
            return self
        pad = self.max_order + 1
        buf, _ = self._concat_docs(docs, pad)
        valid0, order_hashes = self._compute_order_hashes(buf)

        # Order 0 exact update
        b0 = buf[valid0].astype(np.int64)
        if len(b0) > 0:
            self.c0_ += np.bincount(b0, minlength=256).astype(np.uint32)
            self.total_bytes_ += int(len(b0))

        # Orders 1..K Count-Min update
        for idx, (v_mask, ctx_h, pair_h) in enumerate(order_hashes):
            if not np.any(v_mask):
                continue
            ch = ctx_h[v_mask]
            ph = pair_h[v_mask]
            k_seed = np.uint64(((idx + 1) * 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF)

            h1_c = (_mix64(ch, k_seed ^ _M1) & self.mask).astype(np.int64)
            h2_c = (_mix64(ch, k_seed ^ _M2) & self.mask).astype(np.int64)
            h1_p = (_mix64(ph, k_seed ^ _M3) & self.mask).astype(np.int64)
            h2_p = (_mix64(ph, k_seed ^ (_M1 ^ _M3)) & self.mask).astype(np.int64)

            self.ctx_t1_[idx] += np.bincount(h1_c, minlength=self.table_size).astype(np.uint32)
            self.ctx_t2_[idx] += np.bincount(h2_c, minlength=self.table_size).astype(np.uint32)
            self.pair_t1_[idx] += np.bincount(h1_p, minlength=self.table_size).astype(np.uint32)
            self.pair_t2_[idx] += np.bincount(h2_p, minlength=self.table_size).astype(np.uint32)
        return self

    def decay(self, gamma: float) -> "ByteContextSketch":
        """Exponentially decay all sketch counters in-place (0 < gamma <= 1) for non-stationary streams."""
        if gamma >= 1.0:
            return self
        self.c0_ = np.floor(self.c0_ * gamma).astype(np.uint32)
        self.total_bytes_ = int(np.sum(self.c0_))
        for idx in range(self.max_order):
            self.ctx_t1_[idx] = np.floor(self.ctx_t1_[idx] * gamma).astype(np.uint32)
            self.ctx_t2_[idx] = np.floor(self.ctx_t2_[idx] * gamma).astype(np.uint32)
            self.pair_t1_[idx] = np.floor(self.pair_t1_[idx] * gamma).astype(np.uint32)
            self.pair_t2_[idx] = np.floor(self.pair_t2_[idx] * gamma).astype(np.uint32)
        return self

    def score_docs_bpb(
        self,
        docs: Sequence[bytes],
        leave_one_out: bool = False,
        return_local_max: bool = False,
        window_size: int = 16,
        lse_tau: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Compute multi-order Bits-Per-Byte matrix of shape (N, max_order + 1) for all docs in O(total bytes)!
        When leave_one_out=True, subtracts each document's own transition counts for exact zero-leakage LOO!
        """
        N = len(docs)
        K = self.max_order
        if N == 0:
            return np.zeros((0, K + 1), dtype=np.float64), (np.zeros(0) if return_local_max else None)

        pad = K + 1
        buf, slices = self._concat_docs(docs, pad)
        L = len(buf)
        valid0, order_hashes = self._compute_order_hashes(buf)

        # Build doc_id array for fast vectorized per-document LOO & mean reduction!
        doc_ids = np.full(L, -1, dtype=np.int64)
        for i in range(N):
            s, e = slices[i, 0], slices[i, 1]
            doc_ids[s:e] = i

        # Order 0 probability at every valid byte position
        p_curr = np.full(L, 1.0 / 256.0, dtype=np.float64)
        v0_idx = np.flatnonzero(valid0)
        b0 = buf[v0_idx].astype(np.int64)
        c0_pair = self.c0_[b0].astype(np.float64)
        c0_ctx = np.full(len(v0_idx), float(self.total_bytes_), dtype=np.float64)

        if leave_one_out and len(v0_idx) > 0:
            # Subtract each doc's own byte counts & doc length cleanly!
            d0 = doc_ids[v0_idx]
            doc_lens = (slices[:, 1] - slices[:, 0]).astype(np.float64)
            c0_ctx = np.maximum(0.0, c0_ctx - doc_lens[d0])
            # Count occurrences of (doc_id, byte) within each doc
            pair_keys0 = d0 * 256 + b0
            uniq0, inv0, cnt0 = np.unique(pair_keys0, return_inverse=True, return_counts=True)
            c0_pair = np.maximum(0.0, c0_pair - cnt0[inv0])
            c0_pair = np.minimum(c0_pair, c0_ctx)

        a0 = self.alphas_[0]
        p_curr[v0_idx] = (c0_pair + a0 * (1.0 / 256.0)) / (c0_ctx + a0)

        bpb_mat = np.full((N, K + 1), 8.0, dtype=np.float64)
        bits0 = -np.log2(np.clip(p_curr[v0_idx], 1e-12, 1.0))
        d0 = doc_ids[v0_idx]
        cnt_d0 = np.bincount(d0, minlength=N)
        sum_d0 = np.bincount(d0, weights=bits0, minlength=N)
        nonzero0 = cnt_d0 > 0
        bpb_mat[nonzero0, 0] = sum_d0[nonzero0] / cnt_d0[nonzero0]

        # Recursive interpolated PPM for orders 1..K
        for idx, (v_mask, ctx_h, pair_h) in enumerate(order_hashes):
            k = idx + 1
            pos = np.flatnonzero(v_mask)  # byte target is at index pos + k
            if len(pos) == 0:
                bpb_mat[:, k] = bpb_mat[:, k - 1]
                continue
            target_pos = pos + k
            ch = ctx_h[pos]
            ph = pair_h[pos]
            k_seed = np.uint64((k * 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF)

            h1_c = (_mix64(ch, k_seed ^ _M1) & self.mask).astype(np.int64)
            h2_c = (_mix64(ch, k_seed ^ _M2) & self.mask).astype(np.int64)
            h1_p = (_mix64(ph, k_seed ^ _M3) & self.mask).astype(np.int64)
            h2_p = (_mix64(ph, k_seed ^ (_M1 ^ _M3)) & self.mask).astype(np.int64)

            if leave_one_out:
                dk = doc_ids[target_pos]
                # Exact per-table 2-hash LOO count subtraction BEFORE Count-Min min()!
                # Pack (doc_id, table_slot) into unique uint64 keys (supports sketch_bits <= 24)
                dk_u = dk.astype(np.uint64) << np.uint64(24)
                _, inv_c1, cnt_c1 = np.unique(dk_u | (h1_c.astype(np.uint64) & np.uint64(0xFFFFFF)), return_inverse=True, return_counts=True)
                _, inv_c2, cnt_c2 = np.unique(dk_u | (h2_c.astype(np.uint64) & np.uint64(0xFFFFFF)), return_inverse=True, return_counts=True)
                _, inv_p1, cnt_p1 = np.unique(dk_u | (h1_p.astype(np.uint64) & np.uint64(0xFFFFFF)), return_inverse=True, return_counts=True)
                _, inv_p2, cnt_p2 = np.unique(dk_u | (h2_p.astype(np.uint64) & np.uint64(0xFFFFFF)), return_inverse=True, return_counts=True)

                c_ctx1 = np.maximum(0.0, self.ctx_t1_[idx][h1_c].astype(np.float64) - cnt_c1[inv_c1])
                c_ctx2 = np.maximum(0.0, self.ctx_t2_[idx][h2_c].astype(np.float64) - cnt_c2[inv_c2])
                c_ctx = np.minimum(c_ctx1, c_ctx2)

                c_pair1 = np.maximum(0.0, self.pair_t1_[idx][h1_p].astype(np.float64) - cnt_p1[inv_p1])
                c_pair2 = np.maximum(0.0, self.pair_t2_[idx][h2_p].astype(np.float64) - cnt_p2[inv_p2])
                c_pair = np.minimum(c_pair1, c_pair2)
            else:
                c_ctx = np.minimum(self.ctx_t1_[idx][h1_c], self.ctx_t2_[idx][h2_c]).astype(np.float64)
                c_pair = np.minimum(self.pair_t1_[idx][h1_p], self.pair_t2_[idx][h2_p]).astype(np.float64)

            c_pair = np.minimum(c_pair, c_ctx)
            ak = self.alphas_[k]
            p_prev = p_curr[target_pos]
            p_new = (c_pair + ak * p_prev) / (c_ctx + ak)
            p_curr[target_pos] = p_new

            bits_k = -np.log2(np.clip(p_new, 1e-12, 1.0))
            dk = doc_ids[target_pos]
            cnt_dk = np.bincount(dk, minlength=N)
            sum_dk = np.bincount(dk, weights=bits_k, minlength=N)
            nz = cnt_dk > 0
            bpb_mat[nz, k] = sum_dk[nz] / cnt_dk[nz]
            bpb_mat[~nz, k] = bpb_mat[~nz, k - 1]

        local_max: Optional[np.ndarray] = None
        if return_local_max:
            all_bits = -np.log2(np.clip(p_curr, 1e-12, 1.0))
            local_max = np.empty(N, dtype=np.float64)
            w = max(4, window_size)
            for i in range(N):
                s, e = slices[i, 0], slices[i, 1]
                seg = all_bits[s:e]
                if len(seg) <= w:
                    local_max[i] = float(np.mean(seg)) if len(seg) > 0 else 8.0
                else:
                    cs = np.cumsum(np.insert(seg, 0, 0.0))
                    win_means = (cs[w:] - cs[:-w]) / w
                    if lse_tau is not None and lse_tau > 0.0:
                        m_val = float(np.max(win_means)) / lse_tau
                        pooled = lse_tau * (m_val + math.log(float(np.mean(np.exp(win_means / lse_tau - m_val)))))
                    else:
                        pooled = float(np.max(win_means))
                    local_max[i] = 0.5 * float(np.mean(seg)) + 0.5 * pooled

        return bpb_mat, local_max


# ---------------------------------------------------------------------------
# EntroSketchClassifier (O(N) MDL + Background LLR Calibration + Noise Guard)
# ---------------------------------------------------------------------------

class EntroSketchClassifier:
    """
    Linear-Time Byte/Entropy Context-Sketch Classifier:
      - O(N) single-pass training, O(L * C) inference (independent of training set size N!).
      - Accepts raw bytes, raw str, 1D signals, nested JSON/dicts, or tabular matrices!
      - Automatic Shannon MDL pure-noise detector via exact Leave-One-Out Bit-Gain.
      - Built-in unsupervised anomaly scoring (`anomaly_score(X)`).
    """

    def __init__(
        self,
        max_order: int = 5,
        sketch_bits: int = 18,
        numeric_aware: bool = True,
        max_bytes: int = 8192,
        calibrate: bool = True,
        mdl_z_threshold: float = 3.1,
        mdl_gate: bool = True,
        online_calibrate: bool = False,
    ):
        self.max_order = max_order
        self.sketch_bits = sketch_bits
        self.numeric_aware = numeric_aware
        self.max_bytes = max_bytes
        self.calibrate = calibrate
        self.mdl_z_threshold = mdl_z_threshold
        self.mdl_gate = mdl_gate
        self.online_calibrate = online_calibrate

    def _extract_llr_features(
        self, docs: Sequence[bytes], y_idx_for_loo: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute background-subtracted multi-order bit-savings features:
          LLR_{c, k}(x) = bpb_bg_k(x) - bpb_c_k(x)
        Returns (features (N, C*(K+1)), bpb_bg (N, K+1), bpb_classes (N, C, K+1)).
        """
        N = len(docs)
        C = len(self.classes_)
        K1 = self.max_order + 1
        is_loo = y_idx_for_loo is not None

        bpb_bg, _ = self.bg_sketch_.score_docs_bpb(docs, leave_one_out=is_loo)
        bpb_cls = np.empty((N, C, K1), dtype=np.float64)

        for c in range(C):
            if is_loo:
                # Only subtract LOO counts for docs belonging to class c!
                mask_c = y_idx_for_loo == c
                idx_c = np.flatnonzero(mask_c)
                idx_not = np.flatnonzero(~mask_c)
                if len(idx_c) > 0:
                    bpb_cls[idx_c, c], _ = self.class_sketches_[c].score_docs_bpb(
                        [docs[i] for i in idx_c], leave_one_out=True
                    )
                if len(idx_not) > 0:
                    bpb_cls[idx_not, c], _ = self.class_sketches_[c].score_docs_bpb(
                        [docs[i] for i in idx_not], leave_one_out=False
                    )
            else:
                bpb_cls[:, c], _ = self.class_sketches_[c].score_docs_bpb(docs, leave_one_out=False)

        # Positive LLR = class c compresses this document BETTER than global background!
        llr = bpb_bg[:, None, :] - bpb_cls  # (N, C, K+1)
        return llr.reshape(N, C * K1), bpb_bg, bpb_cls

    def fit(self, X: Any, y: np.ndarray) -> "EntroSketchClassifier":
        y_arr = np.asarray(y)
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        C = len(self.classes_)
        N = len(y_idx)

        self.serializer_ = UniversalByteSerializer(numeric_aware=self.numeric_aware, max_bytes=self.max_bytes)
        docs = self.serializer_.fit_transform(X)

        self.priors_ = np.bincount(y_idx, minlength=C).astype(np.float64) / max(1, N)

        # Step 1 (Memory-Optimal Order): Run Exact Size-Matched Split-Sample MDL Pure-Noise Test
        # BEFORE allocating full sketches, then free half-sketches immediately so peak RAM stays
        # bounded at O((C+1) K M) rather than doubling!
        counts = np.bincount(y_idx, minlength=C)
        n_min = int(np.min(counts)) if C > 0 else 0
        self.class_sketches_ = []
        self.calibrator_: Optional[LogisticRegression] = None

        self.bg_sketch_: Optional[ByteContextSketch] = None
        if self.mdl_gate:
            if C < 2 or n_min < 18:
                self.mdl_bit_gain_ = 0.0
                self.mdl_z_score_ = 0.0
                self.mean_bg_bpb_ = 8.0
                self.signal_detected_ = False
                return self

            rng_mdl = np.random.default_rng(42)
            m_half = min(n_min // 2, max(9, 2000 // C))
            val_docs: List[bytes] = []
            val_y_list: List[int] = []
            half_sketches: List[ByteContextSketch] = []
            for c in range(C):
                idx_c_all = np.flatnonzero(y_idx == c)
                perm_c = rng_mdl.permutation(idx_c_all)
                fit_c = [docs[int(i)] for i in perm_c[:m_half]]
                val_c = [docs[int(i)] for i in perm_c[m_half : 2 * m_half]]
                half_sketches.append(ByteContextSketch(self.max_order, self.sketch_bits).update(fit_c))
                val_docs.extend(val_c)
                val_y_list.extend([c] * m_half)

            val_y = np.asarray(val_y_list, dtype=int)
            K1 = self.max_order + 1
            bpb_mdl = np.empty((len(val_docs), C, K1), dtype=np.float64)
            for c in range(C):
                bpb_mdl[:, c], _ = half_sketches[c].score_docs_bpb(val_docs, leave_one_out=False)
            del half_sketches  # Free half-sketches BEFORE allocating full sketches!

            true_bpb = bpb_mdl[np.arange(len(val_y)), val_y, :]
            sum_all_bpb = np.sum(bpb_mdl, axis=1)
            other_mean_bpb = (sum_all_bpb - true_bpb) / max(1, C - 1)
            gains_per_order = other_mean_bpb - true_bpb
            order_means = np.mean(gains_per_order, axis=0)

            # Stratified within-class variance + Welch-Satterthwaite Student-t critical value!
            stratum_vars = np.empty((C, K1), dtype=np.float64)
            for c in range(C):
                stratum_vars[c] = np.var(gains_per_order[val_y == c], axis=0, ddof=1)
            sum_v = np.sum(stratum_vars, axis=0)
            sum_v2 = np.sum(stratum_vars * stratum_vars, axis=0)

            order_zs = np.zeros(K1, dtype=np.float64)
            order_pass = np.zeros(K1, dtype=bool)
            for k in range(K1):
                if sum_v[k] <= 1e-18:
                    order_zs[k] = 0.0
                    continue
                se_k = math.sqrt(sum_v[k] / (C * C * m_half))
                z_k = float(order_means[k] / se_k)
                nu_k = (m_half - 1.0) * (sum_v[k] * sum_v[k]) / max(sum_v2[k], 1e-36)
                t_crit_k = _student_t_crit(self.mdl_z_threshold, nu_k)
                order_zs[k] = z_k
                order_pass[k] = bool(order_means[k] > 1e-4 and z_k > t_crit_k)

            self.mdl_bit_gain_ = float(np.max(order_means))
            self.mdl_z_score_ = float(np.max(order_zs))
            self.signal_detected_ = bool(np.any(order_pass))

            if not self.signal_detected_:
                self.mean_bg_bpb_ = 8.0
                return self
        else:
            self.mdl_bit_gain_ = 0.0
            self.mdl_z_score_ = 0.0
            self.signal_detected_ = C >= 2
            if not self.signal_detected_:
                self.mean_bg_bpb_ = 8.0
                return self

        # Step 2: Allocate full sketches ONLY when signal is detected (after half-sketches freed!)
        self.bg_sketch_ = ByteContextSketch(self.max_order, self.sketch_bits).update(docs)

        for c in range(C):
            docs_c = [docs[i] for i in range(N) if y_idx[i] == c]
            self.class_sketches_.append(ByteContextSketch(self.max_order, self.sketch_bits).update(docs_c))

        # Step 3: Exact per-table 2-hash LOO LLR calibration (subsample up to 4000 docs)
        if N > 4000:
            rng = np.random.default_rng(42)
            cal_idx = rng.choice(N, size=4000, replace=False)
            cal_docs = [docs[i] for i in cal_idx]
            cal_y = y_idx[cal_idx]
        else:
            cal_docs = docs
            cal_y = y_idx

        X_llr, bpb_bg, _ = self._extract_llr_features(cal_docs, y_idx_for_loo=cal_y)
        self.mean_bg_bpb_ = float(np.mean(bpb_bg[:, -1]))
        if self.calibrate:
            self.calibrator_ = LogisticRegression(C=1.0, max_iter=500)
            self.calibrator_.fit(X_llr, cal_y)

        return self

    @staticmethod
    def _prequential_sgd_step(
        calibrator: LogisticRegression,
        X: np.ndarray,
        y: np.ndarray,
        lr: float = 0.05,
        l2: float = 1e-3,
        batch_size: int = 32,
        epochs: int = 2,
    ) -> None:
        """Warm-started mini-batch online logistic SGD on LogisticRegression weights."""
        rng = np.random.default_rng(42)
        W = calibrator.coef_.copy()
        b = calibrator.intercept_.copy()
        N = len(y)
        if N == 0:
            return
        is_binary = W.shape[0] == 1
        for _ in range(epochs):
            perm = rng.permutation(N)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                xb = X[idx]
                yb = y[idx]
                bs = float(len(idx))
                if is_binary:
                    z = np.clip(xb @ W[0] + b[0], -30.0, 30.0)
                    p = 1.0 / (1.0 + np.exp(-z))
                    diff = (p - yb.astype(np.float64)) / bs
                    gW = diff @ xb + l2 * W[0]
                    gb = float(np.sum(diff))
                    gn = float(np.linalg.norm(gW))
                    if gn > 5.0:
                        gW *= 5.0 / gn
                    W[0] -= lr * gW
                    b[0] -= lr * gb
                else:
                    z = xb @ W.T + b[None, :]
                    z -= np.max(z, axis=1, keepdims=True)
                    ez = np.exp(z)
                    p = ez / np.sum(ez, axis=1, keepdims=True)
                    p[np.arange(len(idx)), yb] -= 1.0
                    p /= bs
                    gW = p.T @ xb + l2 * W
                    gb = np.sum(p, axis=0)
                    gn = float(np.linalg.norm(gW))
                    if gn > 5.0:
                        gW *= 5.0 / gn
                    W -= lr * gW
                    b -= lr * gb
        calibrator.coef_ = W
        calibrator.intercept_ = b

    def partial_fit(self, X_new: Any, y_new: np.ndarray) -> "EntroSketchClassifier":
        """True O(bytes) streaming update of background/class sketches (+ optional warm prequential SGD)!"""
        docs = self.serializer_.transform(X_new)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[v] for v in np.asarray(y_new)], dtype=int)
        # Prequential online calibrator update BEFORE inserting new docs (strictly leakage-free!)
        if self.online_calibrate and self.calibrator_ is not None and self.bg_sketch_ is not None:
            X_preq, _, _ = self._extract_llr_features(docs, y_idx_for_loo=None)
            self._prequential_sgd_step(self.calibrator_, X_preq, y_idx)
        if self.bg_sketch_ is not None:
            self.bg_sketch_.update(docs)
        for c in range(len(self.class_sketches_)):
            docs_c = [docs[i] for i in range(len(docs)) if y_idx[i] == c]
            if docs_c:
                self.class_sketches_[c].update(docs_c)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        docs = self.serializer_.transform(X)
        N = len(docs)
        if not self.signal_detected_:
            # Pure-noise guard: return exact class priors (zero overfitting!)
            return np.tile(self.priors_, (N, 1))

        X_llr, _, bpb_cls = self._extract_llr_features(docs, y_idx_for_loo=None)
        if self.calibrator_ is not None:
            return self.calibrator_.predict_proba(X_llr)

        # Pure uncalibrated MDL softmax over highest-order bits
        scores = -bpb_cls[:, :, -1] + np.log2(np.clip(self.priors_, 1e-9, 1.0))[None, :]
        scores -= np.max(scores, axis=1, keepdims=True)
        ex = np.exp(np.clip(scores * 2.0, -40.0, 40.0))
        return ex / np.sum(ex, axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def anomaly_score(self, X: Any, window_size: int = 16) -> np.ndarray:
        """Unsupervised anomaly score = combined global + localized surprise Bits-Per-Byte!"""
        docs = self.serializer_.transform(X)
        if self.bg_sketch_ is None:
            return np.full(len(docs), 8.0, dtype=np.float64)
        _, local_score = self.bg_sketch_.score_docs_bpb(docs, leave_one_out=False, return_local_max=True, window_size=window_size)
        assert local_score is not None
        return local_score


class ContextEntropyMasker:
    """
    Zero-regex, protocol-agnostic Context-Triggered High-Entropy Run Masker.
    Learns fixed-length byte prefixes whose normal next-byte conditional Shannon entropy
    H(B | ctx) >= entropy_threshold (e.g., random session IDs, UUIDs, auth tokens), and
    collapses only contiguous alphanumeric/token runs [0-9A-Za-z_-] immediately following
    those learned normal prefixes into a single sentinel byte (0xFE).
    """

    TOKEN_BYTES = frozenset(b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-")

    def __init__(
        self,
        prefix_len: int = 5,
        entropy_threshold: float = 3.5,
        min_count: int = 30,
        min_token_frac: float = 0.95,
        max_fit_docs: int = 3000,
    ):
        self.prefix_len = prefix_len
        self.entropy_threshold = entropy_threshold
        self.min_count = min_count
        self.min_token_frac = min_token_frac
        self.max_fit_docs = max_fit_docs
        self.triggers_: set[bytes] = set()
        self.trigger_alpha_: Dict[bytes, frozenset[int]] = {}
        self.trigger_len_bounds_: Dict[bytes, Tuple[int, int]] = {}

    def fit(self, normal_docs: Sequence[bytes]) -> "ContextEntropyMasker":
        ctx_counts: Dict[bytes, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        p = self.prefix_len
        fit_docs = normal_docs[: self.max_fit_docs]
        for doc in fit_docs:
            n = len(doc)
            for i in range(p, n):
                ctx_counts[doc[i - p : i]][doc[i]] += 1
        triggers: set[bytes] = set()
        for ctx, cnts in ctx_counts.items():
            tot = sum(cnts.values())
            if tot < self.min_count:
                continue
            h_cond = -sum((c / tot) * math.log2(c / tot) for c in cnts.values())
            tok_frac = sum(c for b, c in cnts.items() if b in self.TOKEN_BYTES) / tot
            if h_cond >= self.entropy_threshold and tok_frac >= self.min_token_frac:
                triggers.add(ctx)
        self.triggers_ = triggers
        # Learn per-trigger normal alphabet Sigma_ctx and run-length bounds [L_min, L_max]
        alpha_acc: Dict[bytes, set[int]] = defaultdict(set)
        len_min: Dict[bytes, int] = {}
        len_max: Dict[bytes, int] = {}
        toks = self.TOKEN_BYTES
        if triggers:
            for doc in fit_docs:
                i, n = 0, len(doc)
                while i < n:
                    i += 1
                    if i >= p:
                        ctx = doc[i - p : i]
                        if ctx in triggers:
                            j = i
                            while j < n and doc[j] in toks:
                                alpha_acc[ctx].add(doc[j])
                                j += 1
                            rlen = j - i
                            if rlen > 0:
                                len_min[ctx] = min(len_min.get(ctx, rlen), rlen)
                                len_max[ctx] = max(len_max.get(ctx, rlen), rlen)
                                i = j
        self.trigger_alpha_ = {
            c: (frozenset(alpha_acc[c]) if (c in len_min and len_min[c] == len_max[c] and alpha_acc[c]) else toks)
            for c in triggers
        }
        self.trigger_len_bounds_ = {
            c: ((len_min[c], len_max[c]) if (c in len_min and len_min[c] == len_max[c]) else (1, 1 << 20))
            for c in triggers
        }
        return self

    def transform(self, docs: Sequence[bytes]) -> List[bytes]:
        if not self.triggers_:
            return list(docs)
        p = self.prefix_len
        trigs = self.triggers_
        alphas = self.trigger_alpha_
        bounds = self.trigger_len_bounds_
        out: List[bytes] = []
        for doc in docs:
            res = bytearray()
            i, n = 0, len(doc)
            while i < n:
                res.append(doc[i])
                i += 1
                if len(res) >= p:
                    ctx = bytes(res[-p:])
                    if ctx in trigs:
                        allowed = alphas[ctx]
                        lo, hi = bounds[ctx]
                        j = i
                        while j < n and doc[j] in allowed:
                            j += 1
                        rlen = j - i
                        if rlen > 0:
                            res.append(0xFE if lo <= rlen <= hi else 0xFD)
                            i = j
            out.append(bytes(res))
        return out


class EntroSketchAnomalyDetector:
    """Unsupervised O(N) byte/entropy anomaly detector (fit ONLY on normal records!)."""

    def __init__(
        self,
        max_order: int = 5,
        sketch_bits: int = 18,
        numeric_aware: bool = True,
        window_size: int = 16,
        context_mask: bool = False,
        pooling: str = "max",
        lse_tau: float = 0.5,
    ):
        self.max_order = max_order
        self.sketch_bits = sketch_bits
        self.numeric_aware = numeric_aware
        self.window_size = window_size
        self.context_mask = context_mask
        self.pooling = pooling
        self.lse_tau = lse_tau

    def _pool_scores(self, docs: Sequence[bytes], leave_one_out: bool) -> np.ndarray:
        if self.pooling == "global":
            bpb_mat, _ = self.sketch_.score_docs_bpb(docs, leave_one_out=leave_one_out, return_local_max=False)
            return bpb_mat[:, -1]
        tau = self.lse_tau if self.pooling == "lse" else None
        _, scores = self.sketch_.score_docs_bpb(
            docs,
            leave_one_out=leave_one_out,
            return_local_max=True,
            window_size=self.window_size,
            lse_tau=tau,
        )
        assert scores is not None
        return scores

    def fit(self, X_normal: Any) -> "EntroSketchAnomalyDetector":
        self.serializer_ = UniversalByteSerializer(numeric_aware=self.numeric_aware)
        docs = self.serializer_.fit_transform(X_normal)
        self.masker_: Optional[ContextEntropyMasker] = None
        if self.context_mask:
            self.masker_ = ContextEntropyMasker(prefix_len=self.max_order).fit(docs)
            docs = self.masker_.transform(docs)
        self.sketch_ = ByteContextSketch(self.max_order, self.sketch_bits).update(docs)
        scores_loo = self._pool_scores(docs[: min(len(docs), 2000)], leave_one_out=True)
        self.normal_mean_bpb_ = float(np.mean(scores_loo))
        self.normal_std_bpb_ = float(np.std(scores_loo)) + 1e-6
        return self

    def score_samples(self, X: Any) -> np.ndarray:
        """Higher score = MORE anomalous (higher surprise Bits-Per-Byte!)."""
        docs = self.serializer_.transform(X)
        if self.masker_ is not None:
            docs = self.masker_.transform(docs)
        return self._pool_scores(docs, leave_one_out=False)

    def score_and_update(
        self,
        X_batch: Any,
        decay: float = 0.90,
        z_gate: float = 3.0,
    ) -> np.ndarray:
        """Prequential streaming anomaly scoring + rolling exponential decay update (zero label leakage!)."""
        docs = self.serializer_.transform(X_batch)
        if self.masker_ is not None:
            docs = self.masker_.transform(docs)
        scores = self._pool_scores(docs, leave_one_out=False)
        # Gate out extreme anomalies before updating so attacks do not poison the normal sketch
        thresh = self.normal_mean_bpb_ + z_gate * self.normal_std_bpb_
        keep = [docs[i] for i in range(len(docs)) if scores[i] <= thresh]
        if keep:
            self.sketch_.decay(decay).update(keep)
            kept_sc = scores[scores <= thresh]
            self.normal_mean_bpb_ = 0.7 * self.normal_mean_bpb_ + 0.3 * float(np.mean(kept_sc))
            self.normal_std_bpb_ = max(0.05, 0.7 * self.normal_std_bpb_ + 0.3 * float(np.std(kept_sc)))
        return scores
