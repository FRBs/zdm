import matplotlib.pyplot as plt
import numpy as np
import os
import emcee
import corner
from matplotlib import colormaps
import cmasher as cmr
cmap = cmr.arctic

delta_mus = 0.1
delta_n_zs = 0.1
delta_Hos = 0.5
delta_logFs = 0.2

mus = np.arange(1.5, 2.4, delta_mus)
n_zs = np.arange(0.0, 2.5, delta_n_zs)
Hos = np.arange(67, 71, delta_Hos)
logFs = np.arange(-1., -0.18, delta_logFs)


min_mus = np.min(mus)-delta_mus/2.
max_mus = np.max(mus)+delta_mus/2.
min_n_zs = np.min(n_zs)-delta_n_zs/2.
max_n_zs = np.max(n_zs)+delta_n_zs/2.
min_Hos = np.min(Hos)-delta_Hos/2.
max_Hos = np.max(Hos)+delta_Hos/2.
min_logFs = np.min(logFs)-delta_logFs/2
max_logFs = np.max(logFs)+delta_logFs/2


filename = "nz_mu_H0_logF_likelihood_dsa_craft13_new_limits.txt"

otherfilename = "nz_mu_H0_logF_likelihood_two_crafts_new_limits.txt"


def log_prior(p):
    # defines the prior for the parameters
    if min_mus < p[0] < max_mus and min_n_zs < p[1] < max_n_zs and min_Hos < p[2] < max_Hos and min_logFs < p[3] < max_logFs:
        return 0.0
    return -np.inf

def get_grid(mu,nz,ho,lf):
    # gets the grid for the given parameters
    if os.path.exists(filename):
        data = np.loadtxt(filename)
        for row in data:
            if row[0] == nz and row[1] == mu and row[2] == ho and row[3] == lf:
                log1 = row[4]
                log2 = row[5]
                #return log1,log2
            
        data = np.loadtxt(otherfilename)
        for row in data:
            if row[0] == nz and row[1] == mu and row[2] == ho and row[3] == lf:
                log2 += row[4] + row[5]
                return log1, log2
        return None, None


def log_probability(theta):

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
    return lp  + log2 #--- IGNORE ---   + log1 

def run_mcmc():
    # main function to run the MCMC sampling

    nwalkers = 64
    ndim = 4
    pos = np.array([np.random.uniform(min_mus, max_mus, nwalkers), np.random.uniform(min_n_zs, max_n_zs, nwalkers), np.random.uniform(min_Hos, max_Hos, nwalkers), np.random.uniform(min_logFs, max_logFs, nwalkers)]).T


    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability)
    sampler.run_mcmc(pos, 10000, progress=True)
    return sampler, ndim

def plot_chain(sampler, dims):
    # plots the MCMC chains for each parameter
    fig, axes = plt.subplots(dims, figsize=(10, 10), sharex=True)
    labels = ["$\log \\mu_{\\rm host}$", "$n_z$", "$H_0$", "$\log F$"]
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
    tau = sampler.get_autocorr_time()
    print(f"Autocorrelation time: {tau}")
    print(f"Mean acceptance fraction: {np.mean(sampler.acceptance_fraction)}")

def corner_plot(flat_samples):
    fig = corner.corner(flat_samples, labels=["$\log \\mu_{\\rm host}$", "$n_z$", "$H_0$", "$\log F$"],
    quantiles=[0.16, 0.5, 0.84],
    show_titles=True,
    title_kwargs={"fontsize": 12},
    color = cmap(0.7),
    smooth=0.8,
)
    plt.tight_layout()
    #plt.savefig('corner_allcraft_newlimits.pdf', dpi=300, bbox_inches='tight')
    plt.show()



def load_samples():
    # loads the MCMC samples from a file
    data = np.load('mcmc_samples_dsa_allcraft_newlimits.npz', allow_pickle=True)
    return data['samples']


def plot_corner_from_samples():
    flat_samples = load_samples()
    corner_plot(flat_samples[1000:,:])

 

def mc_mu_nz_H0_logF():
    # runs the MCMC sampling and plots the results
    sampler, dims = run_mcmc()
    # plot the results
    plot_chain(sampler,dims)
    #np.savez('mcmc_sampler.npz', sampler=sampler) -- this is not the h5 file, so useless --
    # flatten and discard burn-in
    flat_samples = sampler.get_chain(discard=0, thin=1, flat=True)
    # plot the corner plot
    corner_plot(flat_samples)
    # print results with uncertainties
    for i in range(dims):
        mcmc = np.percentile(flat_samples[:, i], [16, 50, 84])
        q = np.diff(mcmc)
        print(f"{mcmc[1]:.3f} +{q[1]:.3f} -{q[0]:.3f}")
    np.savez('mcmc_samples_allcraft_newlimits.npz', samples=flat_samples)
    # compute the autocorrelation time and acceptance fraction
    timeit(sampler)

