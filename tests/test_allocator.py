import numpy as np
import pytest

from prep.allocator import (
    allocate,
    budget_from_factor,
    loss_independent,
    loss_k_failures,
    prob_all_copies_lost,
    storage,
)

SIZES = np.array([100, 100, 100, 100])
W = np.array([0.7, 0.1, 0.1, 0.1])
U = np.array([0.9, 0.2, 0.2, 0.2])


@pytest.mark.parametrize("mode", ["uniform", "popularity", "irreplaceability", "smart"])
@pytest.mark.parametrize("factor", [1.0, 1.5, 2.0, 3.0])
def test_budget_respected_and_used(mode, factor):
    B = budget_from_factor(SIZES, factor)
    r = allocate(SIZES, B, mode=mode, w=W, u=U)
    assert storage(r, SIZES) <= B
    assert B - storage(r, SIZES) < SIZES.min()  # nothing affordable left unspent
    assert r.min() >= 1


def test_uniform_equal_and_half_split():
    assert (allocate(SIZES, budget_from_factor(SIZES, 2.0), mode="uniform") == 2).all()
    r = allocate(SIZES, budget_from_factor(SIZES, 1.5), mode="uniform", seed=3)
    assert sorted(r) == [1, 1, 2, 2]


def test_uniform_is_seeded():
    B = budget_from_factor(SIZES, 1.5)
    assert (allocate(SIZES, B, mode="uniform", seed=7) == allocate(SIZES, B, mode="uniform", seed=7)).all()


def test_smart_favours_valuable_shard():
    r = allocate(SIZES, budget_from_factor(SIZES, 1.5), mode="smart", w=W, u=U, p=0.2)
    assert r[0] == r.max() and r[0] >= 2


def test_smart_beats_uniform_on_model_loss():
    B = budget_from_factor(SIZES, 1.5)
    smart = allocate(SIZES, B, mode="smart", w=W, u=U, p=0.2)
    uni = allocate(SIZES, B, mode="uniform", seed=0)
    assert loss_independent(W, U, smart, 0.2) <= loss_independent(W, U, uni, 0.2)


def test_gain_is_per_vector():
    # Same value per shard; the small shard gives more gain per stored vector, so it gets the copy.
    r = allocate(np.array([100, 10]), 120, mode="smart", w=[0.5, 0.5], u=[1, 1])
    assert r.tolist() == [1, 2]


def test_r_min_and_r_max():
    B = budget_from_factor(SIZES, 3.0)
    r = allocate(SIZES, B, mode="smart", w=W, u=U, r_min=2, r_max=3)
    assert r.min() >= 2 and r.max() <= 3


def test_infeasible_budget_raises():
    with pytest.raises(ValueError):
        allocate(SIZES, budget_from_factor(SIZES, 1.5), mode="smart", w=W, u=U, r_min=2)


def test_missing_inputs_raise():
    with pytest.raises(ValueError):
        allocate(SIZES, 800, mode="smart", w=W)
    with pytest.raises(ValueError):
        allocate(SIZES, 800, mode="popularity")


def test_hypergeometric_loss():
    assert prob_all_copies_lost(2, 4, 1) == 0.0  # one dead node never kills a 2-copy shard
    assert prob_all_copies_lost(1, 4, 1) == pytest.approx(0.25)
    assert prob_all_copies_lost(2, 4, 2) == pytest.approx(1 / 6)
    assert prob_all_copies_lost(4, 4, 4) == 1.0
    assert loss_k_failures(W, U, [2, 2, 2, 2], 4, 1) == 0.0
