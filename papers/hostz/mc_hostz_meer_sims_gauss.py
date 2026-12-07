"""
MCMC over likelihood grids of simulated MeerTRAP surveys, with a Gaussian
prior on log10 mu_host.

Reads the tabulated zdm log10 likelihoods written by
``many_grids_sim_meertrap.py`` (columns ``n_z  mu  H0  loglike  None``) and
samples the posterior of

    (log10 mu_host, n_z, H0)

with emcee, using the likelihood of the nearest grid point, a flat prior over
the grid and a Gaussian prior on mu (mean 2.03, sigma 0.1).
DM_host ∝ (1+z)^n_z.

How it is run
-------------
``python mc_hostz_meer_sims_gauss.py`` runs ``mc_mu_nz_H0_logF(i)`` for each
realisation in the ``__main__`` loop, storing the median and +/- 1 sigma
errors of each parameter in the module-level result arrays.

Inputs
------
- ``filename``: ``nz_mu_H0_likelihood_meertrap_sims_<i>_.txt`` from
  ``many_grids_sim_meertrap.py`` (set in the ``__main__`` loop).

Outputs
-------
- ``corner_meer_sims_<i>_.pdf`` (corner plot per realisation).
- ``results.npz`` (optional, commented out): summary of all realisations.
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
# Parameter grid (must match the grid used in many_grids_sim_meertrap.py)
#   mus  : log10 of the mean host DM (lmean), in log10(pc cm^-3)
#   n_zs : power-law index of the host-DM redshift evolution, (1+z)^n_z
#   Hos  : Hubble constant H0 [km/s/Mpc]
# ---------------------------------------------------------------------------
delta_mus = 0.1
delta_n_zs = 0.2
delta_Hos = 0.5

mus = np.arange(1.4, 2.4, delta_mus)
n_zs = np.arange(-2.2, 5.2, delta_n_zs)
Hos = np.arange(67., 71, delta_Hos)

# Flat-prior bounds: grid range extended by half a cell on each side, so that
# every point inside the prior maps to a grid point via nearest-neighbour.
min_mus = np.min(mus)-delta_mus/2.
max_mus = np.max(mus)+delta_mus/2.
min_n_zs = np.min(n_zs)-delta_n_zs/2.
max_n_zs = np.max(n_zs)+delta_n_zs/2.
min_Hos = np.min(Hos)-delta_Hos/2.
max_Hos = np.max(Hos)+delta_Hos/2.






def log_prior(p):
    """
    Flat prior over the grid times a Gaussian prior on mu.

    Parameters
    ----------
    p : array_like
        (mu, n_z, H0).

    Returns
    -------
    float
        ln N(mu | 2.03, 0.1) inside the bounds, -inf outside.
    """
    # TODO (review 2026-12-06): the Gaussian prior on mu is centred on 2.03,
    # the simulation truth (partly circular for a simulation test).
    if not (min_mus < p[0] < max_mus and min_n_zs < p[1] < max_n_zs and min_Hos < p[2] < max_Hos):
        return -np.inf
    return np.log(1.0/(np.sqrt(2*np.pi)*0.1))-0.5*(p[0]-2.03)**2/0.1**2


def get_grid(mu,nz,ho):
    """
    Look up the tabulated log10 likelihood for one grid point in the global
    ``filename``.

    Parameters
    ----------
    mu, nz, ho : float
        Grid point (matched exactly against columns 1, 0, 2).

    Returns
    -------
    float or None
        log10 likelihood (column 3), None if the file is missing or no row
        matches.
    """
    # TODO (review 2026-12-06): np.loadtxt on every call is slow.
    if os.path.exists(filename):
        data = np.loadtxt(filename)
        for row in data:
            if row[0] == nz and row[1] == mu and row[2] == ho :
                log1 = row[3]
                return log1 #,log2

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
        (mu, n_z, H0).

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

    log1 = get_grid(mu, nz, ho)
    if log1 is None :
        return -np.inf
    # CHANGED (2026-12-06): multiply by np.log(10.) - zdm likelihoods are log10,
    # emcee (and the ln Gaussian prior) use natural log.
    return lp   + np.log(10.) * log1

def run_mcmc():
    """
    Run emcee over (mu, n_z, H0), walkers started uniformly in the flat prior.

    Returns
    -------
    sampler : emcee.EnsembleSampler
    ndim : int
        Number of parameters (3).
    """

    nwalkers = 64
    ndim = 3
    pos = np.array([np.random.uniform(min_mus, max_mus, nwalkers), np.random.uniform(min_n_zs, max_n_zs, nwalkers), np.random.uniform(min_Hos, max_Hos, nwalkers)]).T


    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability)
    sampler.run_mcmc(pos, 6000, progress=True)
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
    fig, axes = plt.subplots(dims, figsize=(10, 8), sharex=True)
    labels = [r"$\log \mu_{\rm host}$", "$n_z$", "$H_0$"]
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

def corner_plot(flat_samples,xi):
    """
    Corner plot of the samples, saved to ``corner_meer_sims_<xi>_.pdf``.

    Parameters
    ----------
    flat_samples : ndarray, shape (nsamples, 3)
    xi : int
        Realisation index used in the file name.
    """
    fig = corner.corner(flat_samples, labels=[r"$\log \mu_{\rm host}$", "$n_z$", "$H_0$"],
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 12},
        color = cmap(0.7),
        smooth=0.8,
    )
    plt.tight_layout()
    plt.savefig('corner_meer_sims_'+str(xi)+'_.pdf', dpi=300, bbox_inches='tight')
    #plt.show()



def load_samples():
    """
    Load saved MCMC samples.

    Returns
    -------
    ndarray
        Flattened samples from ``meer_sims.npz``.
    """
    data = np.load('meer_sims.npz', allow_pickle=True)
    return data['samples']


def plot_corner_from_samples():
    """Corner plot of the saved samples, dropping the first 1000 rows."""
    # TODO (review 2026-12-06): corner_plot also requires `xi`; this call
    # raises TypeError as written.
    flat_samples = load_samples()
    corner_plot(flat_samples[1000:,:])



def mc_mu_nz_H0_logF(xi):
    """
    Run the MCMC for one realisation and store the results.

    The median and upper/lower 1-sigma errors of mu, n_z and H0 are written to
    index ``xi`` of the module-level arrays (mu/muup/mudown, nz/nzup/nzdown,
    hos/hosup/hosdown). A corner plot is saved and autocorrelation
    diagnostics are printed.

    Parameters
    ----------
    xi : int
        Realisation index.
    """
    sampler, dims = run_mcmc()
    # plot the results
    #plot_chain(sampler,dims)
    #np.savez('mcmc_sampler.npz', sampler=sampler) -- this is not the h5 file, so useless --
    # flatten and discard burn-in
    flat_samples = sampler.get_chain(discard=1000, thin=20, flat=True)
    # plot the corner plot
    corner_plot(flat_samples, xi)
    # store results with uncertainties
    for i in range(dims):
        mcmc = np.percentile(flat_samples[:, i], [16, 50, 84])
        q = np.diff(mcmc)
        #print(f"{mcmc[1]:.3f} +{q[1]:.3f} -{q[0]:.3f}")
        if i ==0:
            mu[xi] = mcmc[1]
            muup[xi] = q[1]
            mudown[xi] = q[0]
        elif i ==1:
            nz[xi] = mcmc[1]
            nzup[xi] = q[1]
            nzdown[xi] = q[0]
        elif i ==2:
            hos[xi] = mcmc[1]
            hosup[xi] = q[1]
            hosdown[xi] = q[0]


    #np.savez('meer_sims.npz', samples=flat_samples)
    # compute the autocorrelation time and acceptance fraction
    timeit(sampler)



# ---------------------------------------------------------------------------
# Per-realisation results (median, upper error, lower error), filled by
# mc_mu_nz_H0_logF
# ---------------------------------------------------------------------------
nz = np.zeros(96)
nzup = np.zeros(96)
nzdown =np.zeros(96)
mu = np.zeros(96)
muup =np.zeros(96)
mudown = np.zeros(96)
hos = np.zeros(96)
hosup = np.zeros(96)
hosdown = np.zeros(96)

# CHANGED (2026-12-06): wrapped module-level execution in a __main__ guard so
# the module can be imported without starting the MCMC (result arrays above
# stay at module level because mc_mu_nz_H0_logF uses them).
if __name__ == "__main__":
    for i in range(1):
        # likelihood file read by get_grid (global)
        filename = "nz_mu_H0_likelihood_meertrap_sims_15_.txt"
        mc_mu_nz_H0_logF(i)
    #np.savez('./results',nz=nz,nzup=nzup,nzdw=nzdown,mu=mu,muup=muup,mudw=mudown,ho=hos,hosup=hosup,hosdw=hosdown)
