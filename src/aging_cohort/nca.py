"""Neural cellular automaton (NCA) for homeostatic morphogenesis.

Re-implements the model of Pio-Lopez, Hartl & Levin (2025), "Aging as a loss
of goal-directedness", Advanced Science, doi:10.1002/advs.202509872.

A 16x16 grid of identical cells. Each cell holds a 4-channel state: three
cell-type indicator channels (background, face, organ) and one hidden
channel for free communication. Each cell runs the same tiny recurrent
network, sees only its 8 Moore neighbours, and proposes an action that is
added to its own state. Nothing in the cell encodes time or age.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GRID = 16
N_CELLS = GRID * GRID
C = 4            # state channels: 3 type indicators + 1 hidden
N_TYPES = 3
E = 8            # sensor embedding size
H = 8            # controller hidden size
STATE_CLIP = 3.0
ACTION_CLIP = 1.0
BOUNDARY_VALUE = -1.0   # value seen in the hidden channel beyond the grid edge
DEV_STEPS = 35          # developmental window used for selection
DEFAULT_NOISE = 0.125

# Parameter layout ---------------------------------------------------------
N_SENSOR = C * E + E
N_CTRL_IN = E + C + H
N_CTRL = N_CTRL_IN * H + H
N_OUT = H * C + C
N_FUNCTIONAL = N_SENSOR + N_CTRL + N_OUT     # "functional genes": the shared cell network
N_STRUCTURAL = N_CELLS                       # "structural genes": each cell's initial hidden-channel value
N_PARAMS = N_FUNCTIONAL + N_STRUCTURAL

# Moore neighbourhood offsets (row, col)
OFFSETS = np.array([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)])
N_NEIGH = len(OFFSETS)


def make_target() -> np.ndarray:
    """16x16 smiley face. 0 = background, 1 = face, 2 = organ (eyes, mouth)."""
    t = np.zeros((GRID, GRID), dtype=np.int64)
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    cy, cx = 7.5, 7.5
    face = (yy - cy) ** 2 + (xx - cx) ** 2 <= 6.6 ** 2
    t[face] = 1
    # eyes: 2x2 blocks
    t[4:6, 4:6] = 2
    t[4:6, 10:12] = 2
    # mouth: a smile arc
    for x in range(4, 12):
        y = 10 + (1 if x in (4, 11) else 0) + (0 if x in (5, 6, 9, 10) else 0)
        y = 10 if 5 <= x <= 10 else 9
        t[y, x] = 2
    t[11, 6:10] = 2
    t[10, 5] = 2
    t[10, 10] = 2
    t[9, 4] = 2
    t[9, 11] = 2
    return t


TARGET = make_target()

ORGAN_MASKS = {
    "left_eye": np.zeros((GRID, GRID), bool),
    "right_eye": np.zeros((GRID, GRID), bool),
    "mouth": np.zeros((GRID, GRID), bool),
}
ORGAN_MASKS["left_eye"][4:6, 4:6] = True
ORGAN_MASKS["right_eye"][4:6, 10:12] = True
ORGAN_MASKS["mouth"] = (TARGET == 2) & ~ORGAN_MASKS["left_eye"] & ~ORGAN_MASKS["right_eye"]


def boundary_of(mask: np.ndarray) -> np.ndarray:
    """Cells adjacent (Moore) to a mask but not inside it."""
    grown = np.zeros_like(mask)
    for dy, dx in OFFSETS:
        grown |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return grown & ~mask


ORGAN_BOUNDARIES = {k: boundary_of(v) for k, v in ORGAN_MASKS.items()}

# Selection weights. Organ cells are 20 of 256; without extra weight evolution settles on the
# featureless-face attractor the paper describes (Fig. 2D) and never grows eyes or a mouth.
# Weighting organ cells is a documented departure from the paper's unweighted count.
ORGAN_WEIGHT = 4.0
CELL_WEIGHTS = np.where(TARGET == 2, ORGAN_WEIGHT, 1.0)
MAX_FITNESS = float(CELL_WEIGHTS.sum())


def unpack(theta: np.ndarray) -> dict[str, np.ndarray]:
    """Split a genome into functional (network) and structural (initial state) genes."""
    theta = np.asarray(theta)
    init_hidden = theta[N_FUNCTIONAL:]
    theta = theta[:N_FUNCTIONAL]
    i = 0
    Ws = theta[i:i + C * E].reshape(C, E); i += C * E
    bs = theta[i:i + E]; i += E
    W1 = theta[i:i + N_CTRL_IN * H].reshape(N_CTRL_IN, H); i += N_CTRL_IN * H
    b1 = theta[i:i + H]; i += H
    W2 = theta[i:i + H * C].reshape(H, C); i += H * C
    b2 = theta[i:i + C]; i += C
    assert i == N_FUNCTIONAL
    return dict(Ws=Ws, bs=bs, W1=W1, b1=b1, W2=W2, b2=b2, init_hidden=init_hidden)


def _neighbor_index():
    """Precompute, for each cell, the flat index of each neighbour (or -1 off-grid)."""
    idx = np.full((GRID, GRID, N_NEIGH), -1, dtype=np.int64)
    for k, (dy, dx) in enumerate(OFFSETS):
        for y in range(GRID):
            for x in range(GRID):
                ny, nx = y + dy, x + dx
                if 0 <= ny < GRID and 0 <= nx < GRID:
                    idx[y, x, k] = ny * GRID + nx
    return idx.reshape(N_CELLS, N_NEIGH)


NEIGH_IDX = _neighbor_index()
OFFGRID = NEIGH_IDX < 0
_BOUNDARY_STATE = np.zeros(C); _BOUNDARY_STATE[C - 1] = BOUNDARY_VALUE


@dataclass
class NCA:
    """One organism: parameters plus mutable state."""
    theta: np.ndarray
    rng: np.random.Generator
    noise: float = DEFAULT_NOISE
    state: np.ndarray = field(init=False)
    hidden: np.ndarray = field(init=False)
    open_gj: np.ndarray = field(init=False)   # (N_CELLS, N_NEIGH) bool, False = blocked
    t: int = 0

    def __post_init__(self):
        self.params = unpack(self.theta)
        self.reset()

    def primordial_state(self) -> np.ndarray:
        """Initial (embryonic) cell states: type channels zero, hidden channel from the structural genes."""
        s = np.zeros((N_CELLS, C))
        s[:, C - 1] = np.clip(self.params["init_hidden"], -STATE_CLIP, STATE_CLIP)
        return s

    def reset(self):
        self.state = self.primordial_state()
        self.hidden = np.zeros((N_CELLS, H))
        self.open_gj = np.ones((N_CELLS, N_NEIGH), bool)
        self.t = 0

    def set_theta(self, theta: np.ndarray):
        self.theta = theta
        self.params = unpack(theta)

    # -- dynamics ----------------------------------------------------------
    def perceive(self) -> np.ndarray:
        """Average sensor embedding of open, in-grid neighbours; boundary cells
        contribute a fixed boundary state so cells can locate the edge."""
        p = self.params
        nb = self.state[np.clip(NEIGH_IDX, 0, None)]           # (N, 8, C)
        nb = np.where(OFFGRID[..., None], _BOUNDARY_STATE, nb)
        emb = np.tanh(nb @ p["Ws"] + p["bs"])                  # (N, 8, E)
        w = self.open_gj.astype(float)[..., None]
        denom = np.maximum(w.sum(1), 1.0)
        return (emb * w).sum(1) / denom                        # (N, E)

    def step(self, competency: float = 1.0):
        p = self.params
        ctx = self.perceive()
        z = np.concatenate([ctx, self.state, self.hidden], axis=1)
        self.hidden = np.tanh(z @ p["W1"] + p["b1"])
        action = np.tanh(self.hidden @ p["W2"] + p["b2"]) * ACTION_CLIP
        if competency < 1.0:
            keep = self.rng.random(N_CELLS) <= competency
            action = action * keep[:, None]
        noise = self.rng.normal(0.0, self.noise, size=self.state.shape) if self.noise > 0 else 0.0
        self.state = np.clip(self.state + action + noise, -STATE_CLIP, STATE_CLIP)
        self.t += 1

    # -- readouts ----------------------------------------------------------
    def types(self) -> np.ndarray:
        return np.argmax(self.state[:, :N_TYPES], axis=1).reshape(GRID, GRID)

    def correct(self) -> int:
        return int((self.types() == TARGET).sum())

    def weighted_correct(self) -> float:
        return float(CELL_WEIGHTS[self.types() == TARGET].sum())

    def organ_scores(self) -> dict[str, float]:
        ty = self.types()
        return {k: float((ty[m] == TARGET[m]).mean()) for k, m in ORGAN_MASKS.items()}

    # -- interventions -----------------------------------------------------
    def reset_cells(self, mask: np.ndarray):
        """Return the masked cells to their primordial state (zeros) and wipe
        their working memory. This is the paper's regenerative intervention."""
        flat = mask.reshape(-1)
        self.state[flat] = self.primordial_state()[flat]
        self.hidden[flat] = 0.0

    def close_gap_junctions(self, target_open_fraction: float):
        """Permanently close random neighbour links until each cell's open
        fraction is at or below the target."""
        n_open = self.open_gj.sum(1)
        over = n_open > np.ceil(target_open_fraction * N_NEIGH)
        for i in np.flatnonzero(over):
            opens = np.flatnonzero(self.open_gj[i])
            self.open_gj[i, self.rng.choice(opens)] = False


def develop(theta: np.ndarray, seed: int, steps: int = DEV_STEPS, noise: float = DEFAULT_NOISE) -> np.ndarray:
    """Run development, return per-step correct counts (length steps+1, index 0 = initial)."""
    org = NCA(theta, np.random.default_rng(seed), noise=noise)
    hist = [org.correct()]
    for _ in range(steps):
        org.step()
        hist.append(org.correct())
    return np.array(hist)


def fitness(theta: np.ndarray, seeds=(0, 1), steps: int = DEV_STEPS) -> float:
    """Paper-style fitness: (organ-weighted) correct cells at the end of development,
    a bonus for steps at which the pattern is complete, and a penalty for stagnation
    (whole tissue unchanged between consecutive steps) during development."""
    total = 0.0
    for s in seeds:
        org = NCA(theta, np.random.default_rng(s))
        prev = org.types()
        complete = 0
        static = 0
        for _ in range(steps):
            org.step()
            ty = org.types()
            if (ty == TARGET).all():
                complete += 1
            if (ty == prev).all():
                static += 1
            prev = ty
        total += org.weighted_correct() + 0.5 * complete - 0.5 * static
    return total / len(seeds)
