"""
Brute-force likelihood grids for the FRB host-DM redshift-evolution study.

The host-galaxy DM is modelled as a log-normal whose mean evolves with
redshift as DM_host ∝ (1+z)^n_z. This script evaluates the zdm log10
likelihood of real survey data on a regular grid of

    (n_z, log10 mu_host, H0, logF)

and appends one line per grid point to a text file. It also contains a few
MeerTRAP simulation / MCMC experiments (``create_meer_frbs_mcmc``,
``many_grids_for_meer``, ``sample_and_mcmc``).

How it is run
-------------
Nothing is executed on import. Call the wanted driver function from an
interactive session, e.g.::

    import many_grids
    many_grids.create_many_grids()

Each grid point builds a full zdm grid, so a complete scan takes a long time.

Inputs
------
- Survey files in ``sdir`` (``zdm/data/Surveys``), e.g. ``DSA.ecsv``,
  ``CRAFT_ICS_1300.ecsv``, ``MeerTRAPcoherent*.ecsv``.
- ``meer_frbs_mcmc_1.npz`` (for ``many_grids_for_meer``; produced by
  ``create_meer_frbs_mcmc``).

Outputs
-------
- ``filename`` (``nz_mu_H0_logF_likelihood_*.txt``): tab-separated columns
  ``n_z  mu  H0  logF  loglike_survey1  loglike_survey2`` (log10).
  Consumed by ``mc_hostz.py``, which runs an MCMC over the grid.
- ``likelihoods_MCMC.txt`` (``create_many_grids_with_MCMC``).
- ``meer_frbs_mcmc_1.npz`` (``create_meer_frbs_mcmc``).
- ``temp_meer_nz.txt`` (scratch likelihood file for the MeerTRAP MCMC tests).
- ``mcmc_meer_1.npz``: 16/50/84 percentiles from the MeerTRAP MCMC tests,
  read by ``hostz.ipynb``.

Warning
-------
``create_meer_frbs_mcmc``, ``many_grids_for_meer`` and ``sample_and_mcmc``
rename/overwrite ``MeerTRAPcoherent*.ecsv`` files in the zdm survey directory.
"""

from astropy.cosmology import Planck18
#from zdm.zdm import cosmology as cos
#from zdm.zdm import misc_functions
from zdm.zdm import parameters
#from zdm import survey
#from zdm import iteration as it
from zdm.zdm import loading
#from zdm import io
import matplotlib.pyplot as plt
import numpy as np
#from pkg_resources import resource_filename
#import time
import os
from zdm.zdm import iteration as it
import emcee
import corner
import sys
from zdm.zdm import MCMC_for_slices
# CHANGED (2026-12-06): removed unused imports (figures, pcosmic, cmasher,
# matplotlib, pandas, ndtest, chime_ffff_pz frb_table, frb pzdm_mag main).

# ---------------------------------------------------------------------------
# Parameter grid
#   mus    : log10 of the mean host DM (lmean), in log10(pc cm^-3)
#   n_zs   : power-law index of the host-DM redshift evolution, (1+z)^n_z
#   Hos    : Hubble constant H0 [km/s/Mpc]
#   logFs  : log10 of the IGM fluctuation parameter F
# ---------------------------------------------------------------------------
delta_mus = 0.1
delta_n_zs = 0.2
delta_Hos = 0.5
delta_logFs = 0.2

mus = np.arange(1.5, 2.4, delta_mus)
n_zs = np.arange(-2.2, 5.2, delta_n_zs)
Hos = np.arange(67., 71, delta_Hos)
logFs = np.arange(-1., -0.18, delta_logFs)

# small test grid
#mus = np.array([1.6, 2.2])
#n_zs = np.array([0.0, 1.5])
#Hos = np.array([65, 71])

# zdm survey directory
sdir = '/Users/lmasriba/FRBs/zdm/zdm/data/Surveys'

# surveys whose likelihoods are evaluated (one likelihood column each)
surveys = ['DSA', 'CRAFT_ICS_1300']



#surveys = ["CRAFT_ICS_892","CRAFT_ICS_1632"]

# fixed (non-scanned) zdm model parameters
param_dict={'sfr_n': 0.21, 'alpha': 0.11, 'lsigma': 0.42, 'lEmax': 41.37,
                'lEmin': 39.47, 'gamma': -1.04,  'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0}

# output likelihood file (read by mc_hostz.py)
filename = "nz_mu_H0_logF_likelihood_dsa_and_1300_negative.txt"




def set_state(nz, mu, ho, loF):
    """
    Initialise a zdm state for one grid point.

    Parameters
    ----------
    nz : float
        Host-DM redshift-evolution index n_z.
    mu : float
        log10 of the mean host DM (lmean).
    ho : float
        Hubble constant H0.
    loF : float
        log10 of the IGM fluctuation parameter F.

    Returns
    -------
    state : zdm.parameters.State
        Planck18 cosmology with ``param_dict`` plus the given parameters.
    """
    state = parameters.State()
    state.set_astropy_cosmo(Planck18)
    state.update_params(param_dict)
    params = {'n_z': nz, 'lmean': mu, 'H0': ho, 'logF': loF}
    state.update_params(params)
    return state


def creategrid(state,sur=surveys):
    """
    Build zdm surveys and grids for the given state.

    Parameters
    ----------
    state : zdm.parameters.State
        Model parameters.
    sur : list of str, optional
        Survey names (files in ``sdir``). Defaults to ``surveys``.

    Returns
    -------
    survs : list of zdm.survey.Survey
    grids : list of zdm.grid.Grid
    """
    survs, grids = loading.surveys_and_grids(init_state=state, survey_names = sur,
        repeaters=False, sdir=sdir)
    return survs,grids


def compute_likelihood(surv, grit):
    """
    Log10 likelihood of a survey's FRBs, keeping only FRBs with DMEG > 0.

    The survey object is modified in place: every numpy array attribute with
    length NFRB is masked, and ``NFRB`` is updated.

    Parameters
    ----------
    surv : zdm.survey.Survey
    grit : zdm.grid.Grid
        Grid built for ``surv``.

    Returns
    -------
    like : float
        log10 likelihood from ``iteration.get_log_likelihood``.
    """
    valid = np.asarray(surv.DMEGs) > 0

    # Keep only entries with positive DMEGs across survey arrays
    # TODO (review 2026-12-06): this also masks zlist/nozlist, which are index
    # arrays - their values are not remapped, so the indices go stale if any FRB
    # with DMEG<=0 is dropped; scalar survey attributes are not updated either.
    for attr, value in vars(surv).items():
        if isinstance(value, np.ndarray) and value.shape[0] == valid.shape[0]:
            setattr(surv, attr, value[valid])

    if hasattr(surv, "NFRB"):
        surv.NFRB = int(np.sum(valid))
    like = it.get_log_likelihood(grit, surv)
    return like


def info_filename(nz, mu, ho, loF, like1, like2=None, filena=None):
    """
    Append one line of likelihood information to a text file.

    Line format (tab separated): ``nz mu ho loF like1 like2``.

    Parameters
    ----------
    nz, mu, ho, loF : float or None
        Grid-point parameters.
    like1 : float
        log10 likelihood of the first survey.
    like2 : float or None, optional
        log10 likelihood of the second survey.
    filena : str
        Output file (appended to, never truncated).
    """
    with open(filena, "a") as f:
        f.write(f"{nz}\t{mu}\t{ho}\t{loF}\t{like1}\t{like2}\n")
    return


def save_grids(survs, grids, nz, mu=None, ho=None, loF=None, filena=None):
    """
    Compute the likelihood of each survey/grid pair and append it to a file.

    Parameters
    ----------
    survs : list of zdm.survey.Survey
        One or two surveys.
    grids : list of zdm.grid.Grid
        Matching grids.
    nz, mu, ho, loF : float or None
        Grid-point parameters written to the file.
    filena : str
        Output likelihood file.
    """
    likes = [compute_likelihood(surv, grit) for surv, grit in zip(survs, grids)]
    if len(likes) == 1:
        like2 = None
        like1 = likes[0]
    else:
        like1, like2 = likes
    # saves the grids to a file for later use
    #np.savez("grid"+str(nz)+"_"+str(mu)+"_"+str(ho)+".npz", surveys=survs, grids=grids, loglikes=likes)
    # writes the likelihood information to the likelihood file
    info_filename(nz, mu, ho, loF, like1, like2, filena=filena)
    return

def create_many_grids():
    """
    Scan the full (n_z, mu, H0, logF) grid for ``surveys`` and write the
    likelihoods to ``filename``.
    """
    for nz in n_zs:
        for mu in mus:
            for ho in Hos:
                for loF in logFs:
                    state = set_state(nz, mu, ho, loF)
                    surs, grids = creategrid(state)
                    save_grids(surs, grids, nz, mu, ho, loF, filena=filename)

def create_many_grids_with_MCMC():
    """
    Scan the parameter grid using ``MCMC_for_slices.calc_log_posterior`` and
    write the individual survey likelihoods to ``likelihoods_MCMC.txt``.
    """
    for nz in n_zs:
        for mu in mus:
            for ho in Hos:
                for loF in logFs:
                    state = set_state(nz, mu, ho, loF)

                    # TODO (review 2026-12-06): surveys_sep must be
                    # [list_of_Survey_objects, list_of_repeater_surveys], not
                    # survey names; the n_z prior [0, 2.2] excludes the negative
                    # n_z part of the grid -> indiv empty -> IndexError below.
                    tot, indiv =  MCMC_for_slices.calc_log_posterior([nz, mu, ho, loF], state=state, params={'n_z': {'min': 0.0, 'max': 2.2},
                            'lmean': {'min': 1.4, 'max': 2.4}, "H0": {'min': 65.0, 'max': 71.0}, "logF": {'min': -2.0, 'max': -0.1}},
                            surveys_sep = [["DSA", "CRAFT_ICS_1300"]], Pn=False, pNreps=False, ptauw=False,
                            log_halo=False, lin_host=False, ind_surveys=True, g0info=None)
                    info_filename(nz, mu, ho, loF, indiv[0], indiv[1], filena="likelihoods_MCMC.txt")


def create_meer_frbs_mcmc():
    """
    Simulate MeerTRAP FRBs (z >= 1.05, s > 8.5, DM > 150) until at least
    10000 are collected, and save their z, DM, b, w and SNR to
    ``meer_frbs_mcmc_1.npz``.

    Before simulating, ``MeerTRAPcoherent.ecsv`` is moved to
    ``MeerTRAPcoherent_iterat.ecsv`` and ``MeerTRAPcoherent_original.ecsv`` is
    moved to ``MeerTRAPcoherent.ecsv`` (``many_grids_for_meer`` swaps back).
    """

    # swap the current and original MeerTRAPcoherent files to create a new file for the MCMC sampling
    base_dir = "/Users/lmasriba/FRBs/zdm/zdm/data/Surveys/"
    original_file = os.path.join(base_dir, "MeerTRAPcoherent_original.ecsv")
    current_file = os.path.join(base_dir, "MeerTRAPcoherent.ecsv")
    iterat_file = os.path.join(base_dir, "MeerTRAPcoherent_iterat.ecsv")

    if os.path.isfile(original_file) and os.path.isfile(current_file):
        os.replace(current_file, iterat_file)
        os.replace(original_file, current_file)
        print("Swapped MeerTRAPcoherent files.")
    else:
        # CHANGED (2026-12-06): removed unreachable `return` after sys.exit().
        sys.exit("One or both of the MeerTRAPcoherent files are missing. Please ensure both files are present before running the script.")

    # true model used to simulate the FRBs
    para={'sfr_n': 0.21, 'alpha': 0.11, 'lmean': 2.18, 'lsigma': 0.42, 'lEmax': 41.37,
                'lEmin': 39.47, 'gamma': -1.04, 'H0': 70.23, 'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0, 'n_z': 1.0}

    stat = parameters.State()
    stat.set_astropy_cosmo(Planck18)
    stat.update_params(para)

    sursur = ["MeerTRAPcoherent"]
    _, grids = loading.surveys_and_grids(init_state=stat, survey_names = sursur,
        repeaters=False, sdir=sdir)


    g = grids[0]

    nfrbs = 0
    dmx = np.array([],dtype=float)
    zs = np.array([],dtype=float)
    bs = np.array([],dtype=float)
    ws = np.array([],dtype=float)
    snrs = np.array([],dtype=float)

    # GenMCSample columns: z, DM_EG, b, s, w
    # TODO (review 2026-12-06): GenMCSample column 3 is s = SNR/SNR_threshold,
    # not SNR; the cut `> 8.5` selects on s and "SNR" below is really s.
    while nfrbs < 10000:
        frbs = g.GenMCSample(15000)
        frbs = frbs[np.where((frbs[:,0] >= 1.05) &(frbs[:,3] > 8.5) &(frbs[:,1] > 150.0))]

        nfrbs += len(frbs)
        print ("number of FRBs:", nfrbs)
        zs = np.append(zs, frbs[:,0])
        dmx = np.append(dmx, frbs[:,1])
        bs = np.append(bs, frbs[:,2])
        snrs = np.append(snrs, frbs[:,3])
        ws = np.append(ws, frbs[:,4])
    np.savez("meer_frbs_mcmc_1.npz", z=zs, DM=dmx, b=bs, w=ws, SNR=snrs)





def log_prior(p):
    """
    Flat prior for the MeerTRAP MCMC tests.

    Parameters
    ----------
    p : array_like
        (n_z, mu).

    Returns
    -------
    float
        0 inside 0 < n_z < 2.2 and 1.8 < mu < 2.4, -inf otherwise.
    """
    if 0.0  < p[0] < 2.2 and 1.8 < p[1] < 2.4 :
        return 0.0
    return -np.inf

def get_grid(nz, mu, file):
    """
    Look up the tabulated log10 likelihood for (nz, mu).

    Parameters
    ----------
    nz, mu : float
        Grid point (must match columns 0 and 1 exactly).
    file : str
        Likelihood file written by ``save_grids``.

    Returns
    -------
    float or None
        Column 4 (log10 likelihood) of the matching row, None if not found.
    """
    # TODO (review 2026-12-06): exact float equality - sample_and_mcmc writes
    # mus = np.arange(1.4, 2.4, 0.1) but log_probability searches
    # np.arange(1.8, 2.4, 0.1) -> 1.8000000000000003 != 1.8, so lookups miss.
    # Also np.loadtxt on every call is slow.
    data = np.loadtxt(file, usecols=(0, 1, 4))
    for row in data:
        if row[0] == nz and row[1] == mu:
            return row[2]
    return None

def log_probability(theta, file):
    """
    Log posterior (natural log) for emcee, using the nearest grid point.

    Parameters
    ----------
    theta : array_like
        (n_z, mu).
    file : str
        Likelihood file passed to ``get_grid``.

    Returns
    -------
    float
        ln prior + ln likelihood, or -inf.
    """
    nz_arr = np.arange(0.0, 2.2, 0.1)
    mus = np.arange(1.8, 2.4, 0.1)

    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf

    # find the closest grid point to the given parameters
    nz = nz_arr[np.argmin(np.abs(nz_arr - theta[0]))]
    mu = mus[np.argmin(np.abs(mus - theta[1]))]

    log= get_grid(nz, mu, file)
    if log is None :
        return -np.inf
    # CHANGED (2026-12-06): multiply by np.log(10.) - zdm likelihoods are log10,
    # emcee expects natural log.
    return lp + np.log(10.) * log




def run_mcmc(tmp_file):
    """
    Run emcee over (n_z, mu) using a tabulated likelihood file.

    Parameters
    ----------
    tmp_file : str
        Likelihood file read by ``log_probability``.

    Returns
    -------
    sampler : emcee.EnsembleSampler
    ndim : int
        Number of parameters (2).
    """

    nwalkers = 16
    ndim = 2
    pos = np.array([np.random.uniform(0.0, 2.2, nwalkers), np.random.uniform(1.8, 2.4, nwalkers)]).T


    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability, args=(tmp_file,))
    sampler.run_mcmc(pos, 2000, progress=False)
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
    labels = [ "$n_z$", r"$\mu$"]
    for i in range(dims):
        ax = axes[i]
        ax.plot(sampler.get_chain()[:, :, i], "k", alpha=0.1)
        ax.set_xlim(0, len(sampler.get_chain()))
        ax.set_ylabel(labels[i])
        ax.yaxis.set_label_coords(-0.1, 0.5)
    axes[i].set_xlabel("step number")
    plt.tight_layout()
    #plt.savefig('chains.pdf', dpi=300, bbox_inches='tight')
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
    Corner plot of the flattened MCMC samples.

    Parameters
    ----------
    flat_samples : ndarray, shape (nsamples, ndim)
    """
    # TODO (review 2026-12-06): only one label ("$n_z$") for 2-D samples (n_z, mu).
    fig = corner.corner(flat_samples, labels=["$n_z$"],
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 12},
        smooth=0.8,
    )
    plt.tight_layout()
    #plt.savefig('corner.pdf', dpi=300, bbox_inches='tight')
    plt.show()



def many_grids_for_meer():
    """
    Repeated MeerTRAP MCMC test on resampled simulated FRBs.

    Swaps the MeerTRAPcoherent files back (inverse of ``create_meer_frbs_mcmc``),
    then 100 times: draws FRBs from ``meer_frbs_mcmc_1.npz``, writes them into
    ``MeerTRAPcoherent.ecsv``, computes likelihoods on an n_z grid into
    ``temp_meer_nz.txt``, runs ``run_mcmc`` and collects the 16/50/84
    percentiles. Results are saved to ``mcmc_meer_1.npz``.
    """
    # TODO (review 2026-12-06): rows are written as "... z w" but the
    # MeerTRAPcoherent.ecsv header order is "... WIDTH Z" (Z and WIDTH swapped);
    # save_grids writes None into the mu column, which breaks np.loadtxt in
    # get_grid; the MCMC is 2-D but only n_z is gridded. The comment says 50
    # FRBs but size=5000.

    # swaps the current and original MeerTRAPcoherent files to create a new file for the MCMC sampling
    base_dir = "/Users/lmasriba/FRBs/zdm/zdm/data/Surveys/"
    original_file = os.path.join(base_dir, "MeerTRAPcoherent_original.ecsv")
    current_file = os.path.join(base_dir, "MeerTRAPcoherent.ecsv")
    iterat_file = os.path.join(base_dir, "MeerTRAPcoherent_iterat.ecsv")
    if os.path.isfile(current_file) and os.path.isfile(iterat_file):
        os.replace(current_file, original_file)
        os.replace(iterat_file, current_file)
        print("Renamed MeerTRAPcoherent files.")
    else:
        # CHANGED (2026-12-06): removed unreachable `return` after sys.exit().
        sys.exit("MeerTRAPcoherent.ecsv and/or MeerTRAPcoherent_iterat.ecsv not found.")

    # creates grids for the MeerTRAP survey for a range of parameters
    nz_arr = np.arange(0.0, 2.2, 0.1)

    # build the observed FRBs file
    npz_path = os.path.join(os.path.dirname(__file__), "meer_frbs_mcmc_1.npz")
    with np.load(npz_path) as d:
        dm_all = d["DM"]
        snr_all = d["SNR"]
        z_all = d["z"]
        w_all = d["w"]



    sixteen = np.array([])
    median = np.array([])
    eightyfour = np.array([])

    for a in range(100):

        # clear a new file for likelihood information for each iteration of the loop
        temp_meer_nz_file = "temp_meer_nz.txt"
        open(temp_meer_nz_file, "w").close()

        # select 50 random FRBs from the sample
        pick = np.random.choice(dm_all.size, size=5000, replace=True)

        # add the selected FRBs to the MeerTRAP survey file
        survey_path = os.path.join(sdir, "MeerTRAPcoherent.ecsv")
        with open(survey_path, "r") as f:
            lines = f.readlines()
        tns_idx = next((i for i, line in enumerate(lines) if line.lstrip().startswith("TNS")), None)
        new_rows = []
        for i, j in enumerate(pick):
            new_rows.append(
                str(i)+ " 770 "+str(dm_all[j])+" 35.0 1284 0.836 1 " + str(snr_all[j]) + " 8.5 0.345 0.30624 " + str(z_all[j]) + " " + str(w_all[j]) + "\n"
            )
        with open(survey_path, "w") as f:
            f.writelines(lines[:tns_idx + 1] + new_rows)

        for nzx in nz_arr:
            # update state parameters and create the grid for the current power-law index and FRBs
            sta = parameters.State()
            sta.set_astropy_cosmo(Planck18)
            sta.update_params(param_dict)
            nz_par = {'n_z': nzx, 'lmean': 2.18, 'H0': 70.23}
            sta.update_params(nz_par)
            surs, grids = creategrid(sta,['MeerTRAPcoherent'])

            save_grids(surs, grids, nzx, filena=temp_meer_nz_file)
        sampler, dims = run_mcmc(temp_meer_nz_file)

        #plot_chain(sampler,dims)
        flat_samples = sampler.get_chain(discard=90, thin=10, flat=True)
        #corner_plot(flat_samples)
        for i in range(dims):
            mcmc = np.percentile(flat_samples[:, i], [16, 50, 84])
            q = np.diff(mcmc)
            sixteen = np.append(sixteen, mcmc[0])
            median = np.append(median, mcmc[1])
            eightyfour = np.append(eightyfour, mcmc[2])
            #print(f"{mcmc[1]:.3f} +{q[1]:.3f} -{q[0]:.3f}")
        #timeit(sampler)
    # save the median and posterior percentiles
    np.savez("mcmc_meer_1.npz", sixteen=sixteen, median=median, eightyfour=eightyfour)

def sample_and_mcmc():
    """
    Simulate a fresh MeerTRAP sample and run an (n_z, mu) MCMC, 100 times.

    Each iteration: swap in ``MeerTRAPcoherent_original.ecsv``, simulate
    >= 100 FRBs (z >= 1.05, s > 10), swap back, write the FRBs into
    ``MeerTRAPcoherent.ecsv``, compute likelihoods on a (mu, n_z) grid into
    ``temp_meer_nz.txt``, run ``run_mcmc``, plot and collect the 16/50/84
    percentiles. Results are saved to ``mcmc_meer_1.npz``.
    """
    for a in range(100):
        # swap the current and original MeerTRAPcoherent files to create a new file for the MCMC sampling
        base_dir = "/Users/lmasriba/FRBs/zdm/zdm/data/Surveys/"
        original_file = os.path.join(base_dir, "MeerTRAPcoherent_original.ecsv")
        current_file = os.path.join(base_dir, "MeerTRAPcoherent.ecsv")
        iterat_file = os.path.join(base_dir, "MeerTRAPcoherent_iterat.ecsv")

        if os.path.isfile(original_file) and os.path.isfile(current_file):
            os.replace(current_file, iterat_file)
            os.replace(original_file, current_file)
            print("Swapped MeerTRAP files.")
        else:
            # CHANGED (2026-12-06): removed unreachable `return` after sys.exit().
            sys.exit("One or both of the MeerTRAP files are missing. Please ensure both files are present before running the script.")

        # true model used to simulate the FRBs
        # TODO (review 2026-12-06): 'lmean': 2., 'lsigma': 2.18 looks swapped
        # (elsewhere lmean 2.18, lsigma 0.42).
        para={'sfr_n': 0.21, 'alpha': 0.11, 'lmean': 2., 'lsigma': 2.18, 'lEmax': 41.37,
                    'lEmin': 39.47, 'gamma': -1.04, 'H0': 67.0, 'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                    'lC': -7.61, 'min_lat': 0.0, 'n_z': 1.0, 'logF': -0.49}

        # fixed parameters used when fitting (n_z and lmean are gridded)
        param_sampl={'sfr_n': 0.21, 'alpha': 0.11,  'lEmax': 41.37,
                'lEmin': 39.47, 'gamma': -1.04,  'H0': 67.0, 'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0, 'logF': -0.49}

        stat = parameters.State()
        stat.set_astropy_cosmo(Planck18)
        stat.update_params(para)

        sursur = ["MeerTRAPcoherent"]
        _, grids = loading.surveys_and_grids(init_state=stat, survey_names = sursur,
            repeaters=False, sdir=sdir)


        g = grids[0]

        nfrbs = 0
        dmx = np.array([],dtype=float)
        zs = np.array([],dtype=float)
        bs = np.array([],dtype=float)
        ws = np.array([],dtype=float)
        snrs = np.array([],dtype=float)

        # GenMCSample columns: z, DM_EG, b, s, w
        # TODO (review 2026-12-06): GenMCSample column 3 is s = SNR/SNR_threshold,
        # not SNR; the cut `> 10.` selects on s and the "SNR" written is s.
        while nfrbs < 100:
            frbs = g.GenMCSample(100)
            frbs = frbs[np.where((frbs[:,0] >= 1.05) &(frbs[:,3] > 10.) &(frbs[:,1] > 0.0))]

            nfrbs += len(frbs)
            print ("number of FRBs:", nfrbs)
            zs = np.append(zs, frbs[:,0])
            dmx = np.append(dmx, frbs[:,1])
            bs = np.append(bs, frbs[:,2])
            snrs = np.append(snrs, frbs[:,3])
            ws = np.append(ws, frbs[:,4])

        # swaps the current and original MeerTRAP files to create a new file for the MCMC sampling
        base_dir = "/Users/lmasriba/FRBs/zdm/zdm/data/Surveys/"
        original_file = os.path.join(base_dir, "MeerTRAPcoherent_original.ecsv")
        current_file = os.path.join(base_dir, "MeerTRAPcoherent.ecsv")
        iterat_file = os.path.join(base_dir, "MeerTRAPcoherent_iterat.ecsv")
        if os.path.isfile(current_file) and os.path.isfile(iterat_file):
            os.replace(current_file, original_file)
            os.replace(iterat_file, current_file)
            print("Renamed MeerTRAP files.")
        else:
            # CHANGED (2026-12-06): removed unreachable `return` after sys.exit().
            sys.exit("MeerTRAPcoherent.ecsv and/or MeerTRAPcoherent_iterat.ecsv not found.")

        # creates grids for the MeerTRAP survey for a range of parameters
        nz_arr = np.arange(0.0, 2.2, 0.1)
        mus = np.arange(1.4, 2.4, delta_mus)

        # build the observed FRBs

        dm_all = dmx
        snr_all = snrs
        z_all = zs
        w_all = ws

        # TODO (review 2026-12-06): sixteen/median/eightyfour are reset inside
        # the loop, so only the last iteration is saved to mcmc_meer_1.npz.
        sixteen = np.array([])
        median = np.array([])
        eightyfour = np.array([])

        # clear a new file for likelihood information for each iteration of the loop
        temp_meer_nz_file = "temp_meer_nz.txt"
        open(temp_meer_nz_file, "w").close()

        # add the selected FRBs to the MeerTRAP survey file
        survey_path = os.path.join(sdir, "MeerTRAPcoherent.ecsv")
        with open(survey_path, "r") as f:
            lines = f.readlines()
        tns_idx = next((i for i, line in enumerate(lines) if line.lstrip().startswith("TNS")), None)
        new_rows = []
        for j in range(dm_all.shape[0]):
            new_rows.append(
                str(j)+ " 770 "+str(dm_all[j])+" 35.0 1284 0.836 1 " + str(snr_all[j]) + " 10 0.069 0.30624 " + str(w_all[j]) + "  " + str(z_all[j]) + "\n"
            )

        with open(survey_path, "w") as f:
            f.writelines(lines[:tns_idx + 1] + new_rows)

        for mu in mus:
            for nzx in nz_arr:
                # update state parameters and create the grid for the current power-law index and FRBs
                sta = parameters.State()
                sta.set_astropy_cosmo(Planck18)
                sta.update_params(param_sampl)
                nz_par = {'n_z': nzx, 'lmean': mu}
                sta.update_params(nz_par)
                surs, grix = creategrid(sta,['MeerTRAPcoherent'])

                save_grids(surs, grix, nz=nzx, mu=mu, filena=temp_meer_nz_file)
        sampler, dims = run_mcmc(temp_meer_nz_file)
        print ("MCMC sampling done for iteration ", a)

        plot_chain(sampler,dims)
        flat_samples = sampler.get_chain(discard=90, thin=10, flat=True)
        corner_plot(flat_samples)
        for i in range(dims):
            mcmc = np.percentile(flat_samples[:, i], [16, 50, 84])
            q = np.diff(mcmc)
            sixteen = np.append(sixteen, mcmc[0])
            median = np.append(median, mcmc[1])
            eightyfour = np.append(eightyfour, mcmc[2])
            print(f"{mcmc[1]:.3f} +{q[1]:.3f} -{q[0]:.3f}")
        timeit(sampler)
    # save the median and posterior percentiles
    np.savez("mcmc_meer_1.npz", sixteen=sixteen, median=median, eightyfour=eightyfour)
