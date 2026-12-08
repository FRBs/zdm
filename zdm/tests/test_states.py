"""The published parameter sets in zdm.states."""
import pytest

from zdm import parameters, states


def test_cases_is_a_list_of_strings():
    assert len(states.cases) > 0
    assert all(isinstance(c, str) for c in states.cases)
    assert len(set(states.cases)) == len(states.cases)      # no duplicates


@pytest.mark.parametrize("case", states.cases)
def test_every_case_loads(case):
    state = states.load_state(case)
    assert isinstance(state, parameters.State)


@pytest.mark.parametrize("scat", states.scats)
def test_every_scattering_option_loads(scat):
    assert isinstance(states.load_state("HoffmannHalo25", scat=scat), parameters.State)


@pytest.mark.parametrize("rep", states.reps)
def test_every_repetition_set_loads(rep):
    state = states.load_state("HoffmannHalo25", rep=rep)
    assert state.rep.RE0 == 1.e39


def test_unknown_case_is_rejected():
    with pytest.raises(ValueError):
        states.load_state("NotARealCase")
