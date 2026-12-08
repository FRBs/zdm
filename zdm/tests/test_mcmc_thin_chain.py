"""Tests of the chain-thinning utilities in zdm.MCMC_analysis."""
import gzip
import os

import emcee
import h5py
import numpy as np
import pytest

from zdm import MCMC_analysis as analysis

NAMES = ["a", "b", "c", "d"]


def make_chain(path, nsteps=60, nwalkers=14, ndim=4, stuck=(3,), seed=0, total=None):
    """Writes a synthetic emcee chain in which the walkers in `stuck` have a constant log probability."""
    rng = np.random.default_rng(seed)
    chain = np.cumsum(rng.normal(size=(nsteps, nwalkers, ndim)) * 0.1, axis=0) + rng.normal(size=(1, nwalkers, ndim))
    log_prob = -50.0 + rng.normal(size=(nsteps, nwalkers))
    accepted = rng.integers(15, 30, size=nwalkers).astype(float)
    for w in stuck:
        log_prob[:, w] = 0.0
        accepted[w] = 3.0
    backend = emcee.backends.HDFBackend(str(path))
    backend.reset(nwalkers, ndim)
    backend.grow(nsteps, None)
    with h5py.File(str(path), "a") as f:
        g = f["mcmc"]
        g["chain"][...] = chain
        g["log_prob"][...] = log_prob
        g["accepted"][...] = accepted
        g.attrs["iteration"] = nsteps
    return chain, log_prob, accepted


def test_find_stuck_walkers():
    rng = np.random.default_rng(1)
    log_prob = -50.0 + rng.normal(size=(40, 10))
    assert analysis.find_stuck_walkers(log_prob) == []
    log_prob[:, 2] = 0.0                                     # constant log probability
    assert analysis.find_stuck_walkers(log_prob) == [2]
    accepted = np.full(10, 20.0)
    accepted[7] = 2.0                                        # far lower acceptance than the others
    assert analysis.find_stuck_walkers(log_prob, accepted, n_iterations=40) == [2, 7]


def test_thin_chain_selects_what_was_asked(tmp_path):
    chain, log_prob, accepted = make_chain(tmp_path / "full.h5")
    result = analysis.thin_chain(tmp_path / "full.h5", tmp_path / "small.h5", parameter_names=NAMES, keep=["c", "a"],
                                 ngood=5, nstuck=1, max_steps=40, stride=2)
    assert result["stuck"] == [3]
    assert result["walkers"][0] == 3 and len(result["walkers"]) == 6          # the stuck walker first, then five good ones
    assert 3 not in result["walkers"][1:]
    assert result["parameters"] == ["c", "a"] and result["nsteps"] == 20

    backend, info = analysis.open_chain(tmp_path / "small.h5")
    thin = backend.get_chain()
    assert thin.shape == (20, 6, 2) and thin.dtype == np.float32
    expected = chain[:40:2][:, result["walkers"]][:, :, [2, 0]]
    assert np.allclose(thin, expected, rtol=1e-6)                             # the values are those of the original (to float32)
    assert np.allclose(backend.get_log_prob(), log_prob[:40:2][:, result["walkers"]], rtol=1e-6)
    assert np.array_equal(backend.accepted, accepted[result["walkers"]])      # counts are those of the original run
    assert info["parameter_names"] == ["c", "a"]
    assert list(info["original_walkers"]) == result["walkers"]
    assert info["original_total_steps"] == 60 and info["original_nwalkers"] == 14 and info["original_file"] == "full.h5"
    assert list(analysis.find_stuck_walkers(backend.get_log_prob())) == [0]   # the stuck walker can still be found in the copy


def test_thin_chain_gzip_round_trip_and_size(tmp_path):
    make_chain(tmp_path / "full.h5", nsteps=400, nwalkers=20)
    result = analysis.thin_chain(tmp_path / "full.h5", tmp_path / "small.h5.gz", parameter_names=NAMES, keep=["a", "b", "c"], ngood=6)
    assert (tmp_path / "small.h5.gz").exists()
    with open(tmp_path / "small.h5.gz", "rb") as f:
        assert f.read(2) == b"\x1f\x8b"                                       # really gzip-compressed
    assert result["size_out"] < result["size_in"] / 5                         # much smaller than the original
    backend, info = analysis.open_chain(tmp_path / "small.h5.gz")
    assert backend.get_chain().shape == (400, 7, 3) and info["parameter_names"] == ["a", "b", "c"]


def test_thin_chain_defaults_keep_everything_requested(tmp_path):
    chain, _, _ = make_chain(tmp_path / "full.h5", nwalkers=14, stuck=())
    result = analysis.thin_chain(tmp_path / "full.h5", tmp_path / "small.h5", ngood=None, nstuck=1)
    assert result["stuck"] == [] and len(result["walkers"]) == 14             # no stuck walker to keep; all the good ones
    backend, info = analysis.open_chain(tmp_path / "small.h5")
    assert backend.get_chain().shape == (60, 14, 4)
    assert "parameter_names" not in info                                      # names were not given, so none are stored
    result = analysis.thin_chain(tmp_path / "full.h5", tmp_path / "few.h5", ngood=100, keep=[1, 3])      # asking for more walkers than exist
    assert len(result["walkers"]) == 14 and result["parameters"] == [1, 3]


def test_thin_chain_without_stuck_walkers_requested(tmp_path):
    make_chain(tmp_path / "full.h5")
    result = analysis.thin_chain(tmp_path / "full.h5", tmp_path / "small.h5", ngood=4, nstuck=0)
    assert 3 not in result["walkers"] and len(result["walkers"]) == 4


def test_thin_chain_rejects_bad_requests(tmp_path):
    make_chain(tmp_path / "full.h5")
    full, out = tmp_path / "full.h5", tmp_path / "x.h5"
    with pytest.raises(ValueError):
        analysis.thin_chain(full, out, keep=["a"])                            # names needed to keep by name
    with pytest.raises(ValueError):
        analysis.thin_chain(full, out, parameter_names=NAMES, keep=["zzz"])   # unknown name
    with pytest.raises(ValueError):
        analysis.thin_chain(full, out, parameter_names=["a", "b"])            # wrong number of names
    with pytest.raises(ValueError):
        analysis.thin_chain(full, out, keep=[7])                              # index out of range
    with pytest.raises(ValueError):
        analysis.thin_chain(full, out, ngood=0, nstuck=0)                     # nothing left to keep
