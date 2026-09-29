"""Information dynamics on discretised cell types.

Active information storage (AIS) and transfer entropy (TE) follow Lizier's
formulation with a finite history length k. Probabilities are plug-in
estimates computed separately for each cell over the recorded time window,
so a cell whose type never changes has zero AIS (its next state carries no
surprise for its own history to resolve), which matches the interpretation
used in the paper. Estimates from short windows carry a positive bias; all
comparisons in the analysis are between equal-length windows.

Spatial entropy (SE) is the Shannon entropy of the cell-type distribution
over the grid at one time step.
"""
from __future__ import annotations

import numpy as np

from .nca import GRID, N_TYPES, NEIGH_IDX, OFFGRID


def _hist_codes(types: np.ndarray, k: int) -> np.ndarray:
    """types: (T, N). Returns (T-k, N) integer codes of the k-step history preceding each t >= k."""
    T = types.shape[0]
    codes = np.zeros((T - k, types.shape[1]), dtype=np.int64)
    for j in range(k):
        codes = codes * N_TYPES + types[j:T - k + j]
    return codes


def _mi_per_column(a: np.ndarray, b: np.ndarray, cond: np.ndarray | None = None) -> np.ndarray:
    """Per-column (per-cell) plug-in mutual information I(a;b | cond) in bits. a, b, cond: (M, N) ints."""
    M, N = a.shape
    out = np.zeros(N)
    for n in range(N):
        if cond is None:
            c = np.zeros(M, dtype=np.int64)
        else:
            c = cond[:, n]
        # encode triples compactly
        A, B, Cc = a[:, n], b[:, n], c
        ka, kb = A.max() + 1, B.max() + 1
        joint = (Cc * ka + A) * kb + B
        _, jc = np.unique(joint, return_counts=True)
        _, ac = np.unique(Cc * ka + A, return_counts=True)
        _, bc = np.unique(Cc * kb + B, return_counts=True)
        _, cc = np.unique(Cc, return_counts=True)
        H = lambda cnt: -(cnt / M * np.log2(cnt / M)).sum()
        # I(A;B|C) = H(A,C) + H(B,C) - H(A,B,C) - H(C)
        out[n] = H(ac) + H(bc) - H(jc) - H(cc)
    return np.maximum(out, 0.0)


def active_information_storage(types: np.ndarray, k: int = 2) -> tuple[float, np.ndarray]:
    """Return (mean AIS in bits over cells, per-cell AIS as a GRID x GRID map)."""
    past = _hist_codes(types, k)
    nxt = types[k:]
    per_cell = _mi_per_column(past, nxt)
    return float(per_cell.mean()), per_cell.reshape(GRID, GRID)


def transfer_entropy(types: np.ndarray, k: int = 2) -> tuple[float, np.ndarray]:
    """Mean TE (bits) from each in-grid Moore neighbour into a cell, conditioned on the cell's own history."""
    T = types.shape[0]
    past = _hist_codes(types, k)
    nxt = types[k:]
    src_all = types[k - 1:T - 1]
    acc = np.zeros(types.shape[1]); cnt = np.zeros(types.shape[1])
    for nb in range(NEIGH_IDX.shape[1]):
        valid = ~OFFGRID[:, nb]
        src = src_all[:, np.clip(NEIGH_IDX[:, nb], 0, None)]
        te = _mi_per_column(src[:, valid], nxt[:, valid], cond=past[:, valid])
        acc[valid] += te; cnt[valid] += 1
    per_cell = acc / cnt
    return float(per_cell.mean()), per_cell.reshape(GRID, GRID)


def spatial_entropy(types_t: np.ndarray) -> float:
    counts = np.bincount(types_t.ravel(), minlength=N_TYPES).astype(float)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())
