"""
MCMC over precomputed likelihood grids (host-DM redshift evolution).

Reads the tabulated zdm log10 likelihoods written by ``many_grids.py``
(columns ``n_z  mu  H0  logF  loglike1  loglike2``) and samples the posterior
of

    (log10 mu_host, n_z, H0, logF)

with emcee, using a flat prior over the grid and the likelihood of the
nearest grid point. DM_host ∝ (1+z)^n_z.

How it is run
-------------
Nothing is executed on import. From an interactive session::

    import mc_hostz
    mc_hostz.mc_mu_nz_H0_logF()          # run MCMC, plot, save samples
    mc_hostz.plot_corner_from_samples()  # re-plot saved samples

Inputs
------
- ``filename``: ``nz_mu_H0_logF_likelihood_*.txt`` from ``many_grids.py``.

Outputs
-------
- ``mcmc_samples_dsa_negative.npz`` (flattened samples).
- ``corner_dsa_negative.pdf`` (corner plot); chain plot shown on screen.
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import emcee
import corner
import cmasher as cmr
# CHANGED (2026-12-06): removed unused import (matplotlib.colormaps).
cmap = cmr.arctic

# ---------------------------------------------------------------------------
# Parameter grid (must match the grid used in many_grids.py)
#   mus   : log10 of the mean host DM (lmean), in log10(pc cm^-3)
#   n_zs  : power-law index of the host-DM redshift evolution, (1+z)^n_z
#   Hos   : Hubble constant H0 [km/s/Mpc]
#   logFs : log10 of the IGM fluctuation parameter F
# ---------------------------------------------------------------------------
delta_mus = 0.1
delta_n_zs = 0.2
delta_Hos = 0.5
delta_logFs = 0.2

mus = np.arange(1.5, 2.4, delta_mus)
n_zs = np.arange(-2.2, 5.2, delta_n_zs)
Hos = np.arange(67, 71, delta_Hos)
logFs = np.arange(-1., -0.18, delta_logFs)

# Flat-prior bounds: grid range extended by half a cell on each side, so that
# every point inside the prior maps to a grid point via nearest-neighbour.
min_mus = np.min(mus)-delta_mus/2.
max_mus = np.max(mus)+delta_mus/2.
min_n_zs = np.min(n_zs)-delta_n_zs/2.
max_n_zs = np.max(n_zs)+delta_n_zs/2.
min_Hos = np.min(Hos)-delta_Hos/2.
max_Hos = np.max(Hos)+delta_Hos/2.
min_logFs = np.min(logFs)-delta_logFs/2
max_logFs = np.max(logFs)+delta_logFs/2

# likelihood files written by many_grids.py
filename = "nz_mu_H0_logF_likelihood_dsa_and_1300_negative.txt"

otherfilename = "nz_mu_H0_logF_likelihood_two_crafts_negative.txt"


def log_prior(p):
    """
    Flat prior over the half-cell-extended grid.

    Parameters
    ----------
    p : array_like
        (mu, n_z, H0, logF).

    Returns
    -------
    float
        0 inside the bounds, -inf outside.
    """
    if min_mus < p[0] < max_mus and min_n_zs < p[1] < max_n_zs and min_Hos < p[2] < max_Hos and min_logFs < p[3] < max_logFs:
        return 0.0
    return -np.inf

def get_grid(mu,nz,ho,lf):
    """
    Look up the tabulated log10 likelihoods for one grid point in ``filename``.

    Parameters
    ----------
    mu, nz, ho, lf : float
        Grid point (matched exactly against columns 1, 0, 2, 3).

    Returns
    -------
    log1, log2 : float
        log10 likelihoods of the two surveys (columns 4 and 5).
        Returns None if the file is missing or no row matches.
    """
    # TODO (review 2026-12-06): returns None when no row matches, so
    # `log1, log2 = get_grid(...)` in log_probability raises TypeError;
    # np.loadtxt on every call is slow.
    if os.path.exists(filename):
        data = np.loadtxt(filename)
        for row in data:
            if row[0] == nz and row[1] == mu and row[2] == ho and row[3] == lf:
                log1 = row[4]
                log2 = row[5]
                return log1,log2

        #data = np.loadtxt(otherfilename)
        #for row in data:
        #    if row[0] == nz and row[1] == mu and row[2] == ho and row[3] == lf:
        #        log2 += row[4] + row[5]
        #        return log1, log2
        #return None, None


def log_probability(theta):
    """
    Log posterior (natural log) for emcee, using the nearest grid point.

    Parameters
    ----------
    theta : array_like
        (mu, n_z, H0, logF).

    Returns
    -------
    float
        ln prior + ln likelihood, or -inf.
    """

    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf

    # find the closest grid point to the given parameters
    mu = mus[np.argmin(np.abs(mus - theta[0]))]
    nz = n_zs[np.argmin(np.abs(n_zs - theta[1]))]
    ho = Hos[np.argmin(np.abs(Hos - theta[2]))]
    lf = logFs[np.argmin(np.abs(logFs - theta[3]))]

    log1, log2 = get_grid(mu, nz, ho, lf)
    if log1 is None or log2 is None:
        return -np.inf
    # CHANGED (2026-12-06): multiply by np.log(10.) - zdm likelihoods are log10,
    # emcee expects natural log.
    # TODO (review 2026-12-06): only log1 (DSA) is used although the file also
    # holds CRAFT_ICS_1300 (log2) - check this is intended.
    return lp   + np.log(10.) * log1 # + log2 (ignored)

def run_mcmc():
    """
    Run emcee over (mu, n_z, H0, logF), walkers started uniformly in the prior.

    Returns
    -------
    sampler : emcee.EnsembleSampler
    ndim : int
        Number of parameters (4).
    """

    nwalkers = 64
    ndim = 4
    pos = np.array([np.random.uniform(min_mus, max_mus, nwalkers), np.random.uniform(min_n_zs, max_n_zs, nwalkers), np.random.uniform(min_Hos, max_Hos, nwalkers), np.random.uniform(min_logFs, max_logFs, nwalkers)]).T


    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability)
    sampler.run_mcmc(pos, 10000, progress=True)
    return sampler, ndim

def plot_chain(sampler, dims):
    """
    Plot the MCMC chains of each parameter.

    Parameters
    ----------
    sampler : emcee.EnsembleSampler
    dims : int
        Number of parameters.
    """
    fig, axes = plt.subplots(dims, figsize=(10, 10), sharex=True)
    labels = [r"$\log \mu_{\rm host}$", "$n_z$", "$H_0$", r"$\log F$"]
    for i in range(dims):
        ax = axes[i]
        ax.plot(sampler.get_chain()[:, :, i], "k", alpha=0.1)
        ax.set_xlim(0, len(sampler.get_chain()))
        ax.set_ylabel(labels[i])
        ax.yaxis.set_label_coords(-0.1, 0.5)
    axes[-1].set_xlabel("step number")
    plt.tight_layout()
    #plt.savefig('chains_all_with_one.pdf', dpi=300, bbox_inches='tight')
    plt.show()

def timeit(sampler):
    """
    Print the autocorrelation time and mean acceptance fraction.

    Parameters
    ----------
    sampler : emcee.EnsembleSampler
    """
    tau = sampler.get_autocorr_time()
    print(f"Autocorrelation time: {tau}")
    print(f"Mean acceptance fraction: {np.mean(sampler.acceptance_fraction)}")

def corner_plot(flat_samples):
    """
    Corner plot of the samples, saved to ``corner_dsa_negative.pdf``.

    Parameters
    ----------
    flat_samples : ndarray, shape (nsamples, 4)
    """
    fig = corner.corner(flat_samples, labels=[r"$\log \mu_{\rm host}$", "$n_z$", "$H_0$", r"$\log F$"],
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 12},
        color = cmap(0.7),
        smooth=0.8,
    )
    plt.tight_layout()
    plt.savefig('corner_dsa_negative.pdf', dpi=300, bbox_inches='tight')
    plt.show()



def load_samples():
    """
    Load saved MCMC samples.

    Returns
    -------
    ndarray
        Flattened samples from ``mcmc_samples_dsa_negative.npz``.
    """
    data = np.load('mcmc_samples_dsa_negative.npz', allow_pickle=True)
    return data['samples']


def plot_corner_from_samples():
    """Corner plot of the saved samples, dropping the first 1000 rows."""
    # TODO (review 2026-12-06): samples are saved with discard=0 and only the
    # first 1000 flattened rows (~16 steps of 64 walkers) are dropped here, so
    # burn-in is barely removed.
    flat_samples = load_samples()
    corner_plot(flat_samples[1000:,:])



def mc_mu_nz_H0_logF():
    """
    Run the MCMC, plot chains and corner, print the 16/50/84 percentiles,
    save the flattened samples to ``mcmc_samples_dsa_negative.npz`` and
    print autocorrelation diagnostics.
    """
    sampler, dims = run_mcmc()
    # plot the results
    plot_chain(sampler,dims)
    #np.savez('mcmc_sampler.npz', sampler=sampler) -- this is not the h5 file, so useless --
    # flatten (no burn-in discarded here)
    flat_samples = sampler.get_chain(discard=0, thin=1, flat=True)
    # plot the corner plot
    corner_plot(flat_samples)
    # print results with uncertainties
    for i in range(dims):
        mcmc = np.percentile(flat_samples[:, i], [16, 50, 84])
        q = np.diff(mcmc)
        print(f"{mcmc[1]:.3f} +{q[1]:.3f} -{q[0]:.3f}")
    np.savez('mcmc_samples_dsa_negative.npz', samples=flat_samples)
    # compute the autocorrelation time and acceptance fraction
    timeit(sampler)
