"""minimise_const_only must work for any number of surveys, not only one."""
import contextlib
import io

import numpy as np
from scipy.stats import poisson

from zdm import iteration as it
from zdm import loading, parameters


def _build(names):
    state = parameters.State()
    with contextlib.redirect_stdout(io.StringIO()):
        surveys, grids = loading.surveys_and_grids(survey_names=names, init_state=state, nz=100, ndm=280)
    return surveys, grids


def _log_poisson(grids, surveys, dlC):
    """Total log10 Poisson probability of the observed numbers if lC is shifted by dlC."""
    return sum(poisson.logpmf(s.NORM_FRB, g.get_rates().sum() * s.TOBS * 10 ** dlC)
               for s, g in zip(surveys, grids)) / np.log(10)


def test_one_survey_gives_the_analytic_answer():
    surveys, grids = _build(["CRAFT_ICS_892"])
    newC, llC = it.minimise_const_only(None, grids, surveys)
    expected = grids[0].get_rates().sum() * surveys[0].TOBS
    analytic = grids[0].state.FRBdemo.lC + np.log10(surveys[0].NORM_FRB / expected)
    assert abs(newC - analytic) < 0.05      # small differences come from how the maximum DM is applied


def test_two_surveys_run_and_find_the_maximum():
    surveys, grids = _build(["CRAFT_ICS_892", "CRAFT_ICS_1300"])
    newC, llC = it.minimise_const_only(None, grids, surveys)      # raised ValueError before the fix
    dC = float(newC) - grids[0].state.FRBdemo.lC
    best = _log_poisson(grids, surveys, dC)
    # the returned constant is a maximum of the Poisson likelihood: shifting it either way can only lower it
    assert best >= _log_poisson(grids, surveys, dC + 0.05) - 1e-6
    assert best >= _log_poisson(grids, surveys, dC - 0.05) - 1e-6
    # and it makes the total expected number close to the total observed
    total_expected = sum(g.get_rates().sum() * s.TOBS for s, g in zip(surveys, grids)) * 10 ** dC
    assert abs(total_expected - sum(s.NORM_FRB for s in surveys)) < 0.1 * sum(s.NORM_FRB for s in surveys)
