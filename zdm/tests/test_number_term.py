"""The Poisson 'number' term (Pn=True) must use the expected number of FRBs, counted once."""
import contextlib
import io

import numpy as np
import pytest
from scipy.stats import poisson

from zdm import iteration as it
from zdm import loading, parameters


def _build(name, repeaters=False):
    with contextlib.redirect_stdout(io.StringIO()):
        surveys, grids = loading.surveys_and_grids(survey_names=[name], init_state=parameters.State(),
                                                   nz=100, ndm=280, repeaters=repeaters)
    return surveys[0], grids[0]


def _log_poisson(observed, expected):
    return poisson.logpmf(observed, expected) / np.log(10)


@pytest.fixture(scope="module")
def craft():
    s, g = _build("CRAFT_ICS_892")
    # use the fitted constant, so that the expected number is close to the observed number
    best, _ = it.minimise_const_only(None, [g], [s])
    state = parameters.State()
    state.update_param("lC", float(best))
    with contextlib.redirect_stdout(io.StringIO()):
        surveys, grids = loading.surveys_and_grids(survey_names=["CRAFT_ICS_892"], init_state=state, nz=100, ndm=280)
    return surveys[0], grids[0]


def test_1d_expected_number_is_counted_once(craft):
    s, g = craft
    expected = g.get_rates().sum() * s.TOBS
    _, comp = it.calc_likelihoods_1D(g, s, Pn=True, dolist=1)
    assert comp["Nexpected"] == pytest.approx(expected, rel=1e-6)
    assert comp["pN"] == pytest.approx(_log_poisson(s.NORM_FRB, expected), abs=1e-6)
    assert comp["pN"] > -10         # not the -100 penalty


def test_2d_expected_number_is_counted_once(craft):
    s, g = craft
    expected = g.get_rates().sum() * s.TOBS
    _, comp = it.calc_likelihoods_2D(g, s, Pn=True, dolist=1)
    assert comp["Nexpected"] == pytest.approx(expected, rel=1e-6)
    assert comp["pN"] == pytest.approx(_log_poisson(s.NORM_FRB, expected), abs=1e-6)


def test_get_log_likelihood_adds_the_poisson_term(craft):
    s, g = craft
    expected = g.get_rates().sum() * s.TOBS
    extra = it.get_log_likelihood(g, s, Pn=True) - it.get_log_likelihood(g, s)
    assert extra == pytest.approx(_log_poisson(s.NORM_FRB, expected), abs=1e-6)


def test_repeater_expected_numbers_are_counted_once():
    s, g = _build("CHIME/CHIME_decbin_3_of_6", repeaters=True)
    for grid_type, observed, expected in [(1, s.NORM_REPS, g.get_exact_reps().sum()),
                                          (2, s.NORM_SINGLES, g.get_exact_singles().sum())]:
        _, comp = it.calc_likelihoods_1D(g, s, Pn=True, dolist=1, grid_type=grid_type)
        assert comp["Nexpected"] == pytest.approx(expected, rel=1e-6)
        assert comp["pN"] == pytest.approx(_log_poisson(observed, expected), abs=1e-6)
