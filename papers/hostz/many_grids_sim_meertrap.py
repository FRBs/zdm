"""
Likelihood grids for simulated MeerTRAP surveys (host-DM redshift evolution).

Variant of ``many_grids.py`` for a simulation test: the zdm log10 likelihood of
a mock MeerTRAP survey (``mock_meertrap_sims.ecsv``) is evaluated on a regular
grid of

    (n_z, log10 mu_host, H0)

with logF fixed, where DM_host ∝ (1+z)^n_z. One line per grid point is
appended to ``nz_mu_H0_likelihood_meertrap_sims_<i>_.txt``.

How it is run
-------------
``python many_grids_sim_meertrap.py`` loops ``create_many_grids(i)`` for
i = 5..99 (one output file per i). The mock survey itself is (re)generated with
``create_mock_survey`` + ``sampling`` (the call is commented out in
``create_many_grids``). Every grid point builds a full zdm grid, so this is slow.

Inputs
------
- ``<sdir>/mock_meertrap_sims.ecsv`` (written by ``sampling``).
- ``<sdir>/MeerTRAPcoherent.ecsv`` (survey template used to simulate).

Outputs
-------
- ``nz_mu_H0_likelihood_meertrap_sims_<i>_.txt``: tab-separated
  ``n_z  mu  H0  loglike  None`` (log10). Consumed by
  ``mc_hostz_meer_sims_gauss.py``.
- ``<sdir>/mock_meertrap_sims.ecsv`` (``sampling``; overwritten).
"""

from astropy.cosmology import Planck18
#from zdm.zdm import cosmology as cos
#from zdm.zdm import misc_functions
from zdm.zdm import parameters
#from zdm import survey
#from zdm import iteration as it
from zdm.zdm import loading
#from zdm import io
import numpy as np
#from pkg_resources import resource_filename
#import time
from zdm.zdm import iteration as it
# CHANGED (2026-12-06): removed unused imports (figures, pcosmic,
# matplotlib.pyplot, cmasher, matplotlib, pandas, os, ndtest,
# chime_ffff_pz frb_table, frb pzdm_mag main, emcee, corner, sys,
# MCMC_for_slices).

# ---------------------------------------------------------------------------
# Parameter grid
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

# small test grid
#mus = np.array([1.6, 2.2])
#n_zs = np.array([0.0, 1.5])
#Hos = np.array([65, 71])

# zdm survey directory
sdir = '/Users/lmasriba/FRBs/zdm/zdm/data/Surveys'

# mock survey whose likelihood is evaluated
surveys = ['mock_meertrap_sims']



# fixed (non-scanned) zdm model parameters
param_dict={'sfr_n': 0.21, 'alpha': 0.11, 'lsigma': 0.42, 'lEmax': 41.37, 'logF':-0.49,
                'lEmin': 39.47, 'gamma': -1.04,  'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0}







def set_state(nz, mu, ho):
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

    Returns
    -------
    state : zdm.parameters.State
        Planck18 cosmology with ``param_dict`` plus the given parameters.
    """
    state = parameters.State()
    state.set_astropy_cosmo(Planck18)
    state.update_params(param_dict)
    params = {'n_z': nz, 'lmean': mu, 'H0': ho}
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


def info_filename(nz, mu, ho,  like1, like2=None, filena=None):
    """
    Append one line of likelihood information to a text file.

    Line format (tab separated): ``nz mu ho like1 like2``.

    Parameters
    ----------
    nz, mu, ho : float or None
        Grid-point parameters.
    like1 : float
        log10 likelihood of the first survey.
    like2 : float or None, optional
        log10 likelihood of the second survey.
    filena : str
        Output file (appended to, never truncated).
    """
    with open(filena, "a") as f:
        f.write(f"{nz}\t{mu}\t{ho}\t{like1}\t{like2}\n")
    return


def save_grids(survs, grids, nz, mu=None, ho=None,  filena=None):
    """
    Compute the likelihood of each survey/grid pair and append it to a file.

    Parameters
    ----------
    survs : list of zdm.survey.Survey
        One or two surveys.
    grids : list of zdm.grid.Grid
        Matching grids.
    nz, mu, ho : float or None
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
    info_filename(nz, mu, ho,  like1, like2, filena=filena)
    return



def load_meertrap_text():
    """
    Return the ECSV header (prefix) for a mock MeerTRAP survey file.

    Returns
    -------
    Prefix : str
        ECSV header with column definitions and survey metadata.
    """


    Prefix="""# %ECSV 1.0
# ---
# datatype:
# - {name: TNS, datatype: string}
# - {name: DM, datatype: float64}
# - {name: RA, datatype: string}
# - {name: DEC, datatype: string}
# - {name: Z, datatype: float64}
# - {name: SNR, datatype: float64}
# - {name: WIDTH, datatype: float64}
# - {name: Gl, unit: deg, datatype: float64}
# - {name: Gb, unit: deg, datatype: float64}
# - {name: DMG, datatype: float64}
# - {name: FBAR, datatype: float64}
# - {name: BW, datatype: float64}
# meta: !!omap
# - {survey_data: '{"observing": {"NORM_FRB": 1,"TOBS": 317.5},
#                   "telescope": {"BEAM": "MeerTRAP_coherent_log",
#                        "BTHRESH": 0.25,"NBEAMS": 1,"NBINS": 5,
#                        "FRES":0.836,"THRESH":0.069,
#                        "TRES": 0.30624, "FBAR":1284}}'}\n"""

    return Prefix

def create_mock_survey( nz,  vey=None):
    """
    Build the zdm grid used to simulate a mock survey.

    The true model has lmean = 2.03, H0 = 67, logF = -0.49 and the given n_z.

    Parameters
    ----------
    nz : float
        True host-DM redshift-evolution index n_z.
    vey : {"CRAFT", "MeerTRAP", "DSA"}
        Survey to simulate.

    Returns
    -------
    gs : zdm.grid.Grid
        Grid (with rates computed) of the template survey.
    Prefix : str
        ECSV header for the mock survey file.

    Notes
    -----
    ``load_craco_text`` and ``load_dsa_text`` are not defined in this file
    (they live in ``degeneracies.py``), so only ``vey="MeerTRAP"`` works here.
    """
    #sdir = str(resources.files('zdm').joinpath('data/Surveys'))

    if vey == "CRAFT":
        Prefix = load_craco_text()
        name=['CRAFT_ICS_1300']
        #opdir="./CRACO/" # directory to place mock surveys in. Here!
    elif vey == "MeerTRAP":
        Prefix = load_meertrap_text()
        name=['MeerTRAPcoherent']
        #opdir="./MeerTRAP/" # directory to place mock surveys in. Here!
    elif vey == "DSA":
        Prefix = load_dsa_text()
        name=['DSA']
        #opdir="./DSA/" # directory to place mock surveys in. Here!
    else:
        raise ValueError("Survey ",vey," not recognised")

    # make output directories
    #if not os.path.isdir(opdir):
    #    os.mkdir(opdir)


    # true model for the simulated survey (H0 = 67, lmean = 2.03)
    param_dict={'sfr_n': 0.21, 'alpha': 0.11,  'lsigma': 0.42, 'lEmax': 41.37, 'lmean': 2.03,
                'lEmin': 39.47, 'gamma': -1.04, 'H0': 67.0, 'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0, 'logF':-0.49} #, 'ISM':0.0, 'DMhalo':0.0, 'sigmaHalo':0.0}

    state = parameters.State()
    state.set_astropy_cosmo(Planck18)
    state.update_params(param_dict)
    param_nz = {'n_z': nz}
    state.update_params(param_nz)

    ss,gs = creategrid(state,name)

    gs=gs[0]
    gs.calc_rates()

    return gs, Prefix


def sampling(gs, nfrbs, Prefix,zlim, survey,zmax=None):
    """
    Draw mock FRBs from a grid and write ``<sdir>/mock_meertrap_sims.ecsv``.

    Parameters
    ----------
    gs : zdm.grid.Grid
        Grid to sample from (``GenMCSample``).
    nfrbs : int
        Minimum number of FRBs to keep.
    Prefix : str
        ECSV header written at the top of the file.
    zlim : float
        Minimum redshift kept.
    survey : {"CRAFT", "DSA", "MeerTRAP"}
        Selects the threshold and the FBAR/BW columns.
    zmax : float, optional
        Unused (the maximum redshift cut is hard-coded to 5.5).
    """
    # TODO (review 2026-12-06): GenMCSample column 3 is s = SNR/SNR_threshold,
    # not SNR; the `>= snrth` cut selects on s and SNR is written as s*10.
    # DM is written as DMEG+35 with DMG=0 (assumes the default DMhalo=35).
    if survey == "CRAFT":
        snrth = 2.5
    elif survey == "DSA":
        snrth = 8.5
    elif survey == "MeerTRAP":
        snrth = 10.
    nfr =0
    dmx = np.array([],dtype=float)
    zs = np.array([],dtype=float)
    bs = np.array([],dtype=float)
    ws = np.array([],dtype=float)
    snrs = np.array([],dtype=float)
    # GenMCSample columns: z, DM_EG, b, s, w
    while nfr < nfrbs:
        frbs = gs.GenMCSample(10)
        frbs = frbs[np.where((frbs[:,0] >= zlim) &(frbs[:,3] >= snrth) &(frbs[:,1] > 0.0)& (frbs[:,0] < 5.5) )]

        nfr += len(frbs)
        print ("number of FRBs:", nfr)
        zs = np.append(zs, frbs[:,0])
        dmx = np.append(dmx, frbs[:,1])
        bs = np.append(bs, frbs[:,2])
        snrs = np.append(snrs, frbs[:,3]*10.0)
        ws = np.append(ws, frbs[:,4])

    fp=open("/Users/lmasriba/FRBs/zdm/zdm/data/Surveys/mock_meertrap_sims.ecsv","w+")
    fp.write(Prefix)
    fp.write("TNS        DM             RA      DEC         Z                 SNR                   WIDTH        Gl      Gb     DMG           FBAR     BW\n")
    for i in range(nfr):
        fp.write('{0:5}'.format(str(i)))
        fp.write('{0:20}'.format(str(dmx[i]+35)))
        fp.write('{0:10}'.format("00:00:00"))
        fp.write('{0:10}'.format("00:00:00"))
        fp.write('{0:25}'.format(str(zs[i])))
        fp.write('{0:25}'.format(str(snrs[i])))
        fp.write('{0:8}'.format("-1.0"))
        fp.write('{0:8}'.format("-1.0"))
        fp.write('{0:8}'.format("-1.0"))
        fp.write('{0:8}'.format("0.0"))
        if survey == "CRAFT":
            fp.write('{0:8}'.format("1284"))
            fp.write('{0:8}'.format("240"))
        elif survey == "MeerTRAP":
            fp.write('{0:8}'.format("1284"))
            fp.write('{0:8}'.format("770"))
        elif survey == "DSA":
            fp.write('{0:8}'.format("1405.0"))
            fp.write('{0:8}'.format("187.5"))
        fp.write("\n")
    fp.close()





def create_many_grids(xi):
    """
    Scan the (n_z, mu, H0) grid for the mock survey and write the likelihoods
    to ``nz_mu_H0_likelihood_meertrap_sims_<xi>_.txt``.

    Parameters
    ----------
    xi : int
        Realisation index, used in the output file name.
    """
    filename = "nz_mu_H0_likelihood_meertrap_sims_"+str(xi)+"_.txt"
    # create the simulated 100 MeerTRAP FRBs - grid first and then sample
    #gs,pre = create_mock_survey(1.62,vey='MeerTRAP')
    #sampling(gs, 100, pre,zlim=0.0, survey="MeerTRAP",zmax=None)
    # loops through the parameter space and creates grids for each combination of parameters
    for nz in n_zs:
        for mu in mus:
            for ho in Hos:
                state = set_state(nz, mu, ho)
                surs, grids = creategrid(state)
                save_grids(surs, grids, nz, mu, ho,  filena=filename)


# CHANGED (2026-12-06): wrapped module-level execution in a __main__ guard so
# the module can be imported without starting the scan.
if __name__ == "__main__":
    for i in range(5,100):
        create_many_grids(i)
