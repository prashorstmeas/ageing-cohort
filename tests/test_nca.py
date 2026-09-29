import numpy as np

from ageing_cohort import nca
from ageing_cohort.infodyn import active_information_storage, spatial_entropy, transfer_entropy


def test_target_has_three_types_and_organs():
    assert set(np.unique(nca.TARGET)) == {0, 1, 2}
    assert nca.ORGAN_MASKS["left_eye"].sum() == 4
    assert nca.ORGAN_MASKS["right_eye"].sum() == 4
    assert (nca.ORGAN_MASKS["mouth"] & nca.ORGAN_MASKS["left_eye"]).sum() == 0


def test_step_keeps_state_bounded_and_is_seeded():
    th = np.random.default_rng(1).normal(size=nca.N_PARAMS)
    a = nca.NCA(th, np.random.default_rng(7)); b = nca.NCA(th, np.random.default_rng(7))
    for _ in range(10):
        a.step(); b.step()
    assert np.allclose(a.state, b.state)
    assert np.abs(a.state).max() <= nca.STATE_CLIP


def test_gap_junction_closure_is_monotone():
    th = np.zeros(nca.N_PARAMS)
    org = nca.NCA(th, np.random.default_rng(0))
    org.close_gap_junctions(0.5)
    n1 = org.open_gj.sum()
    org.close_gap_junctions(0.25)
    assert org.open_gj.sum() < n1 <= nca.N_CELLS * nca.N_NEIGH


def test_reset_cells_zeroes_state_and_memory():
    org = nca.NCA(np.ones(nca.N_PARAMS), np.random.default_rng(0))
    org.step()
    org.reset_cells(nca.ORGAN_MASKS["mouth"])
    flat = nca.ORGAN_MASKS["mouth"].reshape(-1)
    assert np.allclose(org.state[flat], org.primordial_state()[flat]) and np.all(org.hidden[flat] == 0)


def test_information_measures_on_static_random_and_coupled_tissue():
    static = np.tile(nca.TARGET.ravel(), (60, 1))
    ais, _ = active_information_storage(static)
    assert abs(ais) < 1e-9          # a frozen cell stores no usable information about its own future
    rng = np.random.default_rng(0)
    rand = rng.integers(0, 3, size=(120, nca.N_CELLS))
    te_rand, _ = transfer_entropy(rand)
    # coupled tissue: every cell copies its left neighbour from the previous step
    coupled = rand.copy()
    left = np.clip(nca.NEIGH_IDX[:, 3], 0, None)
    for t in range(1, 120):
        coupled[t] = coupled[t - 1][left]
        coupled[t].reshape(nca.GRID, nca.GRID)[:, 0] = rng.integers(0, 3, size=nca.GRID)  # driven left edge
    te_coupled, _ = transfer_entropy(coupled)
    assert te_coupled > te_rand + 0.08  # averaged over 8 neighbours, only one of which is the source
    assert abs(spatial_entropy(rng.integers(0, 3, size=nca.N_CELLS)) - np.log2(3)) < 0.1
