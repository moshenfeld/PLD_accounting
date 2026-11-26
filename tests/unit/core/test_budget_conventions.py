"""The loss and tail budgets mean what the configuration says.

The points per octave of the dyadic grid bound the widest cell by a stage's loss share,
every truncation helper spends its tail budget over both edges together, repeated
squaring charges a trim by the number of times its sum is reused, and each one-step
factor of either input kind takes the tail share of one copy in the sum.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import PLD_accounting.random_allocation_continuous as continuous_module
import PLD_accounting.random_allocation_realization as realization_module
from PLD_accounting.discrete_dist import DenseDiscreteDist, GridSpec
from PLD_accounting.mechanisms import gaussian_loss_law
from PLD_accounting.multiscale_fft_convolution import dyadic_cells_per_band
from PLD_accounting.projections_ctd import truncate_edges_ctd
from PLD_accounting.projections_stoch_dom import truncate_edges_stoch_dom
from PLD_accounting.random_allocation_continuous import continuous_base_distributions
from PLD_accounting.random_allocation_realization import realization_base_distributions
from PLD_accounting.types import BoundType, ConvolutionMethod
from PLD_accounting.utils import binary_self_convolve, binary_self_convolve_merge_count
from tests.unit.allocation_oracles import add_realization, lattice_pair, remove_realization

_NO_CAP = 1 << 40
_TAIL = 0.05
# Rounding slack of the exact sums that the helpers compare against their budget.
_SLACK = 1e-12


# =============================================================================
# Points per octave
# =============================================================================


@pytest.mark.parametrize("cells", [1, 2, 3, 7, 50, 127, 128, 1000, (1 << 18) - 1, 1 << 30])
def test_points_per_octave_are_the_fewest_whose_widest_cell_meets_the_step(cells: int):
    """A step between the widest cells of ``m`` and ``m + 1`` points gives ``m + 1`` points."""
    between = (math.log1p(1.0 / cells) + math.log1p(1.0 / (cells + 1))) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert dyadic_cells_per_band(loss_step=between, max_cells_per_band=_NO_CAP) == cells + 1


@pytest.mark.parametrize("loss_step", [1e-9, 3e-4, 0.0123, 0.2, 0.69, 5.0])
def test_widest_cell_of_the_chosen_grid_is_at_most_the_step(loss_step: float):
    """The chosen grid meets the step, and one point fewer per octave does not."""
    cells = dyadic_cells_per_band(loss_step=loss_step, max_cells_per_band=_NO_CAP)

    assert math.log1p(1.0 / cells) <= loss_step
    assert cells == 1 or math.log1p(1.0 / (cells - 1)) > loss_step


@pytest.mark.parametrize("loss_step", [1e-6, 5e-324])
def test_binding_cap_returns_the_cap_and_warns_with_the_widest_cell(loss_step: float):
    """A cap below the derived count is used, and the warning names the width reached."""
    cap = 100
    with pytest.warns(UserWarning, match=f"{math.log1p(1.0 / cap):.6e}"):
        cells = dyadic_cells_per_band(loss_step=loss_step, max_cells_per_band=cap)

    assert cells == cap


# =============================================================================
# Tail budget of one truncation: both edges together
# =============================================================================


def _two_tailed_dist() -> DenseDiscreteDist:
    """Return a distribution on a linear grid with comparable mass in both tails."""
    indices = np.arange(-20, 21)
    prob_arr = np.exp(-np.abs(indices) / 4.0)
    return DenseDiscreteDist(
        grid=GridSpec(step=0.1, n=indices.size, anchor=-2.0),
        prob_arr=prob_arr / prob_arr.sum(),
    )


def _kept_range(*, source: DenseDiscreteDist, result: DenseDiscreteDist) -> tuple[int, int]:
    """Return the source indices of the first and last kept points of a truncation."""
    first = int(np.flatnonzero(source.x_array == result.x_array[0])[0])
    return first, first + result.prob_arr.size - 1


@pytest.mark.parametrize("bound_type", [BoundType.DOMINATES, BoundType.IS_DOMINATED])
def test_stochastic_domination_truncation_moves_at_most_half_the_budget_per_edge(
    bound_type: BoundType,
):
    """Each edge gives up at most half of ``tail_truncation``, both together at most all of it."""
    source = _two_tailed_dist()
    result = truncate_edges_stoch_dom(dist=source, tail_truncation=_TAIL, bound_type=bound_type)

    first, last = _kept_range(source=source, result=result)
    below = float(source.prob_arr[:first].sum())
    above = float(source.prob_arr[last + 1:].sum())
    assert 0.0 < below <= _TAIL / 2 + _SLACK
    assert 0.0 < above <= _TAIL / 2 + _SLACK
    # The edge that cannot stay on the grid goes to a boundary atom.
    if bound_type == BoundType.DOMINATES:
        assert result.p_max == pytest.approx(above, rel=1e-12)
    else:
        assert result.p_min == pytest.approx(below, rel=1e-12)


def test_connect_the_dots_truncation_moves_at_most_half_the_budget_per_edge():
    """Each trimmed region's mass and reciprocal moment are at most half of ``tail_truncation``."""
    source = _two_tailed_dist()
    result = truncate_edges_ctd(dist=source, tail_truncation=_TAIL)

    first, last = _kept_range(source=source, result=result)
    reciprocal = source.prob_arr * np.exp(-source.x_array)
    for region in (slice(None, first), slice(last + 1, None)):
        assert 0.0 < float(source.prob_arr[region].sum()) <= _TAIL / 2 + _SLACK
        assert float(reciprocal[region].sum()) <= _TAIL / 2 + _SLACK


# =============================================================================
# Tail budget of repeated squaring: trims charged by reuse
# =============================================================================


class _Node:
    """A sum in the merge tree, with the tail charge of the merge that produced it."""

    def __init__(self, children: tuple[_Node, _Node] | None = None, charge: float = 0.0):
        self.children = children
        self.charge = charge


def _record_merge(*, dist_1: _Node, dist_2: _Node, tail_truncation: float, bound_type) -> _Node:
    return _Node(children=(dist_1, dist_2), charge=tail_truncation)


def _reuse_weighted_charge(root: _Node) -> float:
    """Return the sum over merges of the charge times the uses of the result in the root."""
    uses: dict[int, int] = {}
    nodes: dict[int, _Node] = {}

    def visit(node: _Node, count: int) -> None:
        if node.children is None:
            return
        uses[id(node)] = uses.get(id(node), 0) + count
        nodes[id(node)] = node
        for child in node.children:
            visit(child, count)

    # Every path from the root counts one use; the tree is small enough to unfold.
    visit(root, 1)
    return math.fsum(nodes[key].charge * count for key, count in uses.items())


@pytest.mark.parametrize("num_convolutions", [2, 3, 5, 8, 13, 100, 1000, 1023, 1024])
def test_repeated_squaring_charges_its_trims_by_reuse_within_the_budget(num_convolutions: int):
    """The trims of all merges, weighted by how often each sum is reused, total the budget."""
    merges: list[_Node] = []

    def merge(**kwargs) -> _Node:
        node = _record_merge(**kwargs)
        merges.append(node)
        return node

    root = binary_self_convolve(
        dist=_Node(),
        num_convolutions=num_convolutions,
        tail_truncation=_TAIL,
        bound_type=BoundType.DOMINATES,
        convolve=merge,
    )

    assert len(merges) == binary_self_convolve_merge_count(num_convolutions)
    assert _reuse_weighted_charge(root) == pytest.approx(_TAIL, rel=1e-12)


# =============================================================================
# Tail budget of the one-step factors: the share of one copy each
# =============================================================================

_FACTOR_TAIL = 1e-6


def _record_tails(monkeypatch: pytest.MonkeyPatch, module, names: tuple[str, ...]) -> list[float]:
    """Replace the module's projections by recording wrappers; return the recorded budgets."""
    recorded: list[float] = []
    for name in names:
        project = getattr(module, name)

        def recording(*, _project=project, **kwargs):
            recorded.append(kwargs["tail_truncation"])
            return _project(**kwargs)

        monkeypatch.setattr(module, name, recording)
    return recorded


@pytest.mark.parametrize("bound_type", [BoundType.DOMINATES, BoundType.IS_DOMINATED])
def test_realization_factors_take_the_tail_share_of_one_copy(
    monkeypatch: pytest.MonkeyPatch, bound_type: BoundType
):
    """Every factor, both remove factors of a lower bound included, takes the whole budget.

    The budget is the share of one copy: the remove sum has one copy of the base and
    ``num_steps - 1`` of the dual, so the copies together use ``num_steps`` shares.
    """
    recorded = _record_tails(monkeypatch, realization_module, ("project_discrete_dist",))
    step = 0.25
    pair = lattice_pair(
        step=step, indices=np.array([-3, -1, 0, 2]), p_masses=np.array([0.05, 0.25, 0.4, 0.25])
    )
    realization_base_distributions(
        convolution_method=ConvolutionMethod.GEOM,
        max_grid_mult=-1,
        remove_realization=remove_realization(pair=pair, step=step),
        add_realization=add_realization(pair=pair, step=step),
        loss_discretizations=(step, step),
        tail_truncation=_FACTOR_TAIL,
        bound_type=bound_type,
        max_cells_per_band=1 << 14,
    )

    projections = 3 if bound_type == BoundType.IS_DOMINATED else 2
    assert recorded == [_FACTOR_TAIL] * projections


@pytest.mark.parametrize("bound_type", [BoundType.DOMINATES, BoundType.IS_DOMINATED])
def test_continuous_factors_take_the_tail_share_of_one_copy(
    monkeypatch: pytest.MonkeyPatch, bound_type: BoundType
):
    """The continuous input gives its factors the same budgets as a realization does."""
    recorded = _record_tails(
        monkeypatch,
        continuous_module,
        ("project_continuous_dist", "project_continuous_dist_stoch_dom"),
    )
    law = gaussian_loss_law(1.0)
    continuous_base_distributions(
        convolution_method=ConvolutionMethod.GEOM,
        max_grid_mult=-1,
        max_cells_per_band=1 << 14,
        law=law,
        dual=law,
        loss_discretizations=(0.05, 0.05),
        tail_truncation=_FACTOR_TAIL,
        bound_type=bound_type,
    )

    projections = 3 if bound_type == BoundType.IS_DOMINATED else 2
    assert recorded == [_FACTOR_TAIL] * projections
