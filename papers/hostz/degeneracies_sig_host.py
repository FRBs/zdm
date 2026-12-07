"""
Degeneracies between the host-DM redshift evolution n_z and the host-DM width.

Paper: redshift evolution of the FRB host-galaxy DM,
DM_host(z) = DM_host(z=0) * (1+z)^n_z, studied with the ``zdm`` package
(imported as ``zdm.zdm``).

This is a near-copy of ``degeneracies.py``: the figure functions are the
same, but the likelihood slices are taken in the host-DM width ``lsigma``
(log10 sigma of the lognormal DM_host distribution) instead of the mean
``lmean``.

This script collects the figure-making and mock-survey tools used for the
paper:

* z-DM grid figures for different n_z (``powind``) for MeerTRAP coherent,
  DSA-110, ASKAP/CRAFT ICS 1300 and CHIME (sum over six declination bins),
  with localised FRBs overplotted (``meertrap``, ``dsa``, ``askap``,
  ``chime``; axes created by ``subplots``).
* Macquart-relation plots p(DM_EG | z) for each n_z (``macquart``) and a
  single combined figure for several n_z (``bigplot`` -> ``biplot.pdf``).
* The redshift shift Delta z = z(DM | n_z=1) - z(DM | n_z=0) as a function of
  DM_EG (``delta_z`` -> ``delta_z.pdf``).
* p(z) for different n_z (``pz_dist`` -> ``pz_dist.pdf``).
* Mock-survey generation and likelihood slices (``run_mcmc_for_slices``):
  for each survey/configuration a mock survey of ``nfrbs`` FRBs is drawn from
  a zdm grid with a given n_z and written to ``./mock_survey_sig.ecsv``; then,
  for every host-DM width ``lsigma`` in ``mus``, ``run_nz_slice_sigma.py`` is
  called (via ``os.system``) to evaluate the likelihood on a slice through
  n_z. ``run_nz_slice_sigma.py`` accumulates the result into
  ``<survey>_zmin_<i>_zmax_<name>_nz_<nz>_nfrbs_<N>_sig_h.npz`` (array of
  shape (n_z values, lsigma values)), e.g.
  ``DSA_zmin_0_zmax_02_nz_1_nfrbs_1000_sig_h.npz``. These ``*_sig_h.npz``
  arrays are read by ``plotstuff_sigma.py`` to make the degeneracy
  (n_z vs lsigma) figures.

How to run
----------
    python degeneracies_sig_host.py

runs ``run_mcmc_for_slices(realz=1)`` (see the ``__main__`` block at the
bottom). The figure functions are meant to be called by hand, e.g. from an
interactive session after ``import degeneracies_sig_host``. Survey files are
read from the hard-coded ``sdir`` below; the mock survey and the ``.npz``
outputs are written to the current working directory, which must also
contain ``run_nz_slice_sigma.py``.
"""

from astropy.cosmology import Planck18
from zdm.zdm import parameters
from zdm.zdm import figures
from zdm.zdm import pcosmic
from zdm.zdm import loading
# CHANGED (2026-12-06): removed unused imports `from zdm.zdm import MCMC_for_slices` and `from zdm.zdm import MCMC` (never referenced in this file)
import matplotlib.pyplot as plt
import cmasher as cmr  # not referenced directly; importing cmasher registers its colormaps with matplotlib
import matplotlib
import pandas as pd
import numpy as np
import os
import ndtest  # 2D two-sample KS test (ks2d2s)


from chime_ffff_pz.scripts import frb_table
# CHANGED (2026-12-06): removed unused import `from frb.scripts.pzdm_mag import main as pzdm_mag_main` (never referenced in this file)


# =============================================================================
# Global parameters (used as module-level globals by the functions below)
# =============================================================================

# CHANGED (2026-12-06): module-level parameters moved up from the bottom of the file (values unchanged)
# directory containing the zdm survey files
sdir = '/Users/lmasriba/FRBs/zdm/zdm/data/Surveys'

# power-law index for redshift evolution of host DM contribution. DM_host(z) = DM_host(z=0) * (1+z)^n_z.
powind = np.array([0., 1., 2., 3.])
zvals = np.linspace(0.0, 5.0, 500)
dmvals = np.linspace(0.0, 5000.0, 1000)
# contour levels passed to figures.plot_grid as Aconts
contur = [1. - 0.99, 1. - 0.86, 1. - 0.39]

# plot limits for the z-DM figures
zmax=6
DMmax=6000
# number of FRBs drawn per bootstrap, and number of bootstraps, for the 2D KS test (sample_grid)
Nsample = 1000
boots = 100


# =============================================================================
# State and grid helpers
# =============================================================================

def set_state(nz):
    """
    Initialise a zdm State with the fiducial parameters and a given n_z.

    Parameters
    ----------
    nz : float
        Power-law index of the host-DM redshift evolution,
        DM_host(z) = DM_host(z=0) * (1+z)^n_z.

    Returns
    -------
    state : zdm.parameters.State
        State with Planck18 cosmology, the fiducial parameters and n_z set.
    """
    param_dict={'sfr_n': 0.21, 'alpha': 0.11, 'lmean': 2.18, 'lsigma': 0.42, 'lEmax': 41.37, 'logF': -0.49,
                'lEmin': 39.47, 'gamma': -1.04, 'H0': 67.0, 'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0}

    state = parameters.State()
    state.set_astropy_cosmo(Planck18)
    state.update_params(param_dict)
    param_nz = {'n_z': nz}
    state.update_params(param_nz)

    return state



def creategrid(state,surv):
    """
    Load surveys and build their (non-repeater) z-DM grids.

    Parameters
    ----------
    state : zdm.parameters.State
        State used to build the grids.
    surv : list of str
        Survey names, looked up in the global ``sdir``.

    Returns
    -------
    surveys : list of zdm.survey.Survey
    grids : list of zdm.grid.Grid
    """
    surveys, grids = loading.surveys_and_grids(init_state=state, survey_names = surv,
        repeaters=False, sdir=sdir)

    return surveys,grids


# =============================================================================
# Plotting: z-DM grids and the Macquart relation
# =============================================================================

def mask_plot( dmvals, zvals, state):
    """
    Plot the host-DM convolution mask as a function of DM and redshift.

    Parameters
    ----------
    dmvals : np.ndarray
        DM values of the mask.
    zvals : np.ndarray
        Redshift values of the mask.
    state : zdm.parameters.State
        State providing lmean, lsigma and n_z of the host-DM distribution.
    """
    mask = pcosmic.get_dm_mask(dmvals, (state.host.lmean, state.host.lsigma, state.host.n_z), zvals)
    plt.imshow(mask, aspect='auto', origin='lower', extent=(dmvals[0], dmvals[-1], zvals[0], zvals[-1]))
    plt.xlabel('DM')
    plt.ylabel('Redshift')
    plt.title('DM Mask with Redshift Evolution (n_z={})'.format(state.host.n_z))
    plt.colorbar(label='Mask Value')
    plt.show()


def pzdm_plot(state,surveys,grids,axx,it,plt_styles, name, FRBDMs=None, FRBZs=None):
    """
    Plot p(DM_EG, z) of a survey in one panel, with localised FRBs.

    Parameters
    ----------
    state : zdm.parameters.State
        State used for the grid (passed as ``Macquart`` to draw the relation).
    surveys, grids : list
        Surveys and grids from ``creategrid``. Only the first one is plotted
        (the function returns inside the loop).
    axx : matplotlib.axes.Axes
        Panel to draw into.
    it : int
        Index into ``powind``. The last panel (it == 3) gets the colorbar and
        is saved to ``<name>_zDM.pdf``; the first (it == 0) gets the y label.
    plt_styles : dict
        Marker style for the FRB points.
    name : str
        Survey tag ('MeerTRAP', 'DSA', 'ASKAP'); controls title, legend and
        output file name.
    FRBDMs, FRBZs : array-like, optional
        DM_EG and redshifts of localised FRBs to overplot.
    """
    showplot, legend, colorbar, save = (True, True, True, True) if it==3 else (False,False, False, False)
    ytic=True
    legend = True if (it==3 and name == 'ASKAP') else False
    title = f'${{\\rm DM}}_{{\\rm host}} \propto (1+z)^{{ {powind[it]:.0f} }}$' if name == 'MeerTRAP' else None
    ylabel='${\\rm DM}_{\\rm EG}$' if it==0 else None # ${\\rm DM}_{\\rm cosmic} + {\\rm DM}_{\\rm host}$
    label='$\\log_{10} p({\\rm DM}_{\\rm EG},z)$ [a.u.]' if it==3 else None #$\\log_{10} p({\\rm DM}_{\\rm cosmic} + {\\rm DM}_{\\rm host},z)$ [a.u.]

    # KS test for the Macquart relation
    #pval, ks_stat = sample_grid(grids[0], FRBZs, FRBDMs)
    for s, g in zip(surveys, grids):
        ######### Create a plot of p(DM,z) and show FRBs ##################
        figures.plot_grid(
                    g.rates,
                    g.zvals,
                    g.dmvals,
                    FRBDMs=FRBDMs,
                    FRBZs=FRBZs,
                    norm=3,
                    logrange=5,
                    log=True,
                    Macquart=state,
                    plt_dicts=plt_styles,
                    label=label,
                    project=False,
                    ylabel=ylabel,
                    zmax=zmax,DMmax=DMmax,
                    name = f'{name}_zDM.pdf',
                    save=save,
                    Aconts=contur,
                    cont_clrs=[1,1,1],
                    myaxes= axx,
                    it = it,
                    legend=legend,
                    colorbar=colorbar,
                    title=title,
                    ytic=ytic,
                    #title=f'$DM_{{\\rm host}}\propto (1+z)^{powind[it]}$'
                    pval=None,
                    ks_stat=None,
                    power_host=powind[it]
                    )
        return



def macquart_plot(state,surveys,grids,axx,it,plt_styles,FRBDMs=None, FRBZs=None):
    """
    Plot the Macquart relation p(DM_cosmic + DM_host | z) in one panel.

    The relation is survey independent (``g.smear_grid`` is plotted), with
    16/50/84 per cent contours.

    Parameters
    ----------
    state : zdm.parameters.State
        State used for the grid.
    surveys, grids : list
        Surveys and grids from ``creategrid``. Only the first grid is plotted.
    axx : matplotlib.axes.Axes
        Panel to draw into.
    it : int
        Index into ``powind``; the last panel (it == 3) gets colorbar and legend.
    plt_styles : dict
        Marker style for the FRB points.
    FRBDMs, FRBZs : array-like, optional
        DM_EG and redshifts of localised FRBs to overplot; the survey's own
        localised FRBs are appended to them.
    """
    showplot,  colorbar = (True, True) if it==3 else (False,  False)
    legend = True if it==3 else False
    ytic=True
    label='$\\log_{10} p({\\rm DM}_{\\rm EG}|z)$ [a.u.]' if it==3 else None
    ylabel='${\\rm DM}_{\\rm EG}$' if it==0 else None
    for s, g in zip(surveys, grids):
        if s.zlist is not None:
            # CHANGED (2026-12-06): removed dead assignment `OK = s.zlist` (never used)
            FRBD=s.DMEGs[s.zlist]
            FRBZ=s.Zs[s.zlist]
        else:
            FRBD=None
            FRBZ=None
    # TODO (review 2026-12-06): if the survey has no zlist, FRBD is None and these lines set FRBDMs/FRBZs to None,
    # dropping the points passed in; if it has one, macquart() already appended the DSA points, so they are appended twice.
    FRBDMs = np.append(FRBDMs, FRBD) if FRBD is not None else FRBD
    FRBZs = np.append(FRBZs, FRBZ) if FRBZ is not None else FRBZ
    # KS test for the Macquart relation
    #pval, ks_stat = sample_grid(grids[0], FRBZs, FRBDMs)
    for s, g in zip(surveys, grids):
        figures.plot_grid(
                    g.smear_grid,
                    g.zvals,
                    g.dmvals,
                    norm=3,
                    log=True,
                    FRBDMs=FRBDMs,
                    FRBZs=FRBZs,
                    Macquart=state,
                    plt_dicts=plt_styles,
                    label=label,
                    project=False,
                    ylabel=ylabel,
                    zmax=zmax,DMmax=DMmax,
                        showplot=showplot,
                        save=False,
                        conts=[0.16, 0.5, 0.84 ],
                        cont_clrs=[1,1,1],
                        myaxes= axx,
                        it = it,
                        legend=legend,
                        colorbar=colorbar,
                        ytic=ytic,
                        title=f'${{\\rm DM}}_{{\\rm host}} \propto (1+z)^{{ {powind[it]:.0f} }}$',
                        pval=None,
                        ks_stat=None,
                        power_host=powind[it]
                    )
        return

def chime_plot(state,surveys,crates,gri,axx,it,plt_styles, FRBDMs=None, FRBZs=None):
    """
    Plot the summed CHIME p(DM_EG, z) in one panel, with localised FRBs.

    A 2D KS test (``sample_grid``) between the grid and the FRBs is computed
    and passed to ``figures.plot_grid``.

    Parameters
    ----------
    state : zdm.parameters.State
        State used for the grid.
    surveys : list
        CHIME declination-bin surveys (unused here).
    crates : np.ndarray
        Rates summed over all declination bins (see ``chime``).
    gri : zdm.grid.Grid
        Grid providing zvals/dmvals and used for the KS test sampling.
    axx : matplotlib.axes.Axes
        Panel to draw into.
    it : int
        Index into ``powind``; the last panel (it == 3) gets colorbar and legend.
    plt_styles : dict
        Marker style for the FRB points.
    FRBDMs, FRBZs : array-like, optional
        DM_EG and redshifts of localised CHIME FRBs.
    """
    showplot, legend, colorbar = (True, True, True) if it==3 else (False, False, False)
    ytic=True
    legend = True if it==3 else False
    label='$\\log_{10} p({\\rm DM}_{\\rm EG},z)$ [a.u.]' if it==3 else None #$\\log_{10} p({\\rm DM}_{\\rm cosmic} + {\\rm DM}_{\\rm host},z)$ [a.u.]
    ylabel='${\\rm DM}_{\\rm EG}$' if it==0 else None # ${\\rm DM}_{\\rm cosmic} + {\\rm DM}_{\\rm host}$
    ######### Create a plot of p(DM,z) and show FRBs ##################
    g = gri

    # KS test for the Macquart relation
    pval, ks_stat = sample_grid(g, FRBZs, FRBDMs)
    figures.plot_grid(
                crates,
                g.zvals,
                g.dmvals,
                norm=3,
                logrange=5,
                log=True,
                FRBDMs=FRBDMs,
                FRBZs=FRBZs,
                Macquart=state,
                plt_dicts=plt_styles,
                label=label,
                project=False,
                ylabel=ylabel,
                zmax=zmax,DMmax=DMmax,
                showplot=showplot,
                save=False,
                Aconts=contur,
                cont_clrs=[1,1,1],
                myaxes= axx,
                it = it,
                legend=legend,
                colorbar=colorbar,
                ytic=ytic,
                pval=pval,
                ks_stat=ks_stat,
                power_host=powind[it]
                #title=f'$DM_{{\\rm host}}\propto (1+z)^{powind[it]}$'
                )
    return


def macquart(axes1,plt_styles):
    """
    Plot the Macquart relation for each n_z in ``powind`` with localised FRBs.

    Uses the MeerTRAP, ASKAP (single high-z FRB), CHIME and DSA localised FRBs.

    Parameters
    ----------
    axes1 : array of matplotlib.axes.Axes
        One panel per n_z.
    plt_styles : dict
        Marker style for the FRB points.
    """
    # I can create the subplot here maybe and then pass the axis to the plotting function?
    print (' ')
    print ('Now plotting Macquart relation with localised FRBs...')
    print (' ')
    zzt, dms = datapoints_meertrap()
    zsk,dmsk = datapoint_askap()
    zzt = np.append(zzt, zsk)
    dms = np.append(dms, dmsk)
    cz,cdm = chime_points()
    zzt = np.append(zzt, cz)
    dms = np.append(dms, cdm)
    for it,nz in enumerate(powind):
        state = set_state(nz)
        surveys,grids = creategrid(state,['DSA'])
        if it == 0:
            s = surveys[0]
            if s.zlist is not None:
                # CHANGED (2026-12-06): removed dead assignment `OK = s.zlist` (never used)
                FRBD=s.DMEGs[s.zlist]
                FRBZ=s.Zs[s.zlist]
            else:
                FRBD=None
                FRBZ=None
            FRBDMs = np.append(dms, FRBD) if FRBD is not None else dms
            FRBZs = np.append(zzt, FRBZ) if FRBZ is not None else zzt
        # just Macquart plot
        macquart_plot(state,surveys,grids,axes1[it],it,plt_styles,FRBDMs=FRBDMs, FRBZs=FRBZs)
    for i, ax in enumerate(axes1):
        ax.tick_params(axis='y', labelleft=(i == 0))
    return

def meertrap(axes2,plt_styles):
    """
    Plot the MeerTRAP coherent z-DM grid for each n_z with localised FRBs.

    Parameters
    ----------
    axes2 : array of matplotlib.axes.Axes
        One panel per n_z.
    plt_styles : dict
        Marker style for the FRB points.
    """
    # I can create the subplot here maybe and then pass the axis to the plotting function?
    print (' ')
    print ('Now plotting MeerTRAP zDM figure with localised FRBs...')
    print (' ')
    zzt, dms = datapoints_meertrap()
    for it,nz in enumerate(powind):
        state = set_state(nz)
        surveys,grids = creategrid(state,['MeerTRAPcoherent'])

        # meertrap plot
        pzdm_plot(state,surveys,grids,axes2[it],it,plt_styles, name='MeerTRAP', FRBDMs=dms, FRBZs=zzt)


def dsa(axes3,plt_styles):
    """
    Plot the DSA-110 z-DM grid for each n_z with its localised FRBs.

    Parameters
    ----------
    axes3 : array of matplotlib.axes.Axes
        One panel per n_z.
    plt_styles : dict
        Marker style for the FRB points.
    """
    print (' ')
    print ('Now plotting DSA zDM figure with localised FRBs...')
    print (' ')
    for it,nz in enumerate(powind):
        state = set_state(nz)
        surveys,grids = creategrid(state,['DSA'])
        # dsa plot
        s = surveys[0]
        if s.zlist is not None:
            # CHANGED (2026-12-06): removed dead assignment `OK = s.zlist` (never used)
            FRBD=s.DMEGs[s.zlist]
            FRBZ=s.Zs[s.zlist]
        else:
            FRBD=None
            FRBZ=None
        pzdm_plot(state,surveys,grids,axes3[it],it,plt_styles, name='DSA', FRBDMs=FRBD, FRBZs=FRBZ)

def askap(axes1,plt_styles):
    """
    Plot the ASKAP/CRAFT ICS 1300 z-DM grid for each n_z with its localised FRBs.

    Parameters
    ----------
    axes1 : array of matplotlib.axes.Axes
        One panel per n_z.
    plt_styles : dict
        Marker style for the FRB points.
    """
    print (' ')
    print ('Now plotting ASKAP CRAFT ICS 1300 zDM figure with localised FRBs...')
    print (' ')
    for it,nz in enumerate(powind):
        state = set_state(nz)
        surveys,grids = creategrid(state,['CRAFT_ICS_1300'])
        # askap plot
        s = surveys[0]
        if s.zlist is not None:
            # CHANGED (2026-12-06): removed dead assignment `OK = s.zlist` (never used)
            FRBD=s.DMEGs[s.zlist]
            FRBZ=s.Zs[s.zlist]
        else:
            FRBD=None
            FRBZ=None
        pzdm_plot(state,surveys,grids,axes1[it],it,plt_styles, name='ASKAP', FRBDMs=FRBD, FRBZs=FRBZ)


    return

def chime(axes4,plt_styles):
    """
    Plot the CHIME z-DM grid for each n_z with localised FRBs.

    The CHIME rates are the sum over all six declination bins
    (``CHIME_decbin_<i>_of_6``), each weighted by 10**lC * TOBS.

    Parameters
    ----------
    axes4 : array of matplotlib.axes.Axes
        One panel per n_z.
    plt_styles : dict
        Marker style for the FRB points.
    """
    # defines CHIME grids to load
    NDECBINS=6
    cnames=[]
    for i in np.arange(NDECBINS):
        cname="CHIME_decbin_"+str(i)+"_of_6"
        cnames.append(cname)
    survey_dir = '/Users/lmasriba/FRBs/zdm/zdm/data/Surveys/CHIME/'

    print (' ')
    print ('Now plotting CHIME zDM figure with localised FRBs...')
    print (' ')
    for it,nz in enumerate(powind):
        state = set_state(nz)

        css,cgs = loading.surveys_and_grids(survey_names=cnames, init_state=state, rand_DMG=False,sdir = survey_dir, repeaters=True)

        # compiles sums over all six declination bins
        crates = cgs[0].rates * 10**cgs[0].state.FRBdemo.lC * css[0].TOBS
        creps = cgs[0].exact_reps * cgs[0].state.rep.RC
        csingles = cgs[0].exact_singles * cgs[0].state.rep.RC

        for i,g in enumerate(cgs):
            s = css[i]
            if i ==0:
                continue
            else:
                crates += g.rates * 10**g.state.FRBdemo.lC * s.TOBS
                creps += g.exact_reps * g.state.rep.RC
                csingles += g.exact_singles * g.state.rep.RC

        cgs[0].rates = crates
        zx,dx = chime_points()
        chime_plot(state,css,crates,cgs[0],axes4[it],it,plt_styles,dx,zx)
    return


# =============================================================================
# Data loaders and statistics
# =============================================================================

def datapoints_meertrap():
    """
    Load the localised MeerTRAP FRBs (plus one z = 2.148 FRB).

    Returns
    -------
    zzt : np.ndarray
        Spectroscopic redshifts.
    dms : np.ndarray
        Extragalactic DMs (DMX) [pc cm^-3].
    """
    meerkat_df = pd.read_csv('/Users/lmasriba/FRBs/zdm/papers/lsst/Data/meerkat_mr.txt', delim_whitespace=True,  comment='#')
    meerkat_df.columns = ['name',  'DMX', 'zspec', 'RA', 'Dec',  'zspec_err']
    zzt = np.array(meerkat_df['zspec'].values,dtype=np.float64)
    dms = np.array(meerkat_df['DMX'].values,dtype=np.float64)

    zzt = np.append(zzt, 2.148)
    dms = np.append(dms, 2398.03)


    return zzt, dms

def datapoint_askap():
    """
    Return the (z, DM_EG) of a single high-redshift ASKAP FRB.

    Returns
    -------
    z : float
    dm : float
    """
    return 1.016, 1427


def read_ffffpz_table():
    """
    Read the FRB table from FFFF-PZ (via ``chime_ffff_pz.scripts.frb_table``).

    Returns
    -------
    tbl : pd.DataFrame
        The FRB table.

    Raises
    ------
    ValueError
        If no data is received or the table is empty.
    """

    # Request the table from the service
    response = frb_table.request_frb_table()
    # Process the response to get the DataFrame
    if response is None:
        raise ValueError("No data received from the FRB table request. Please check the request parameters or the service status.")
    tbl = frb_table.process_frb_table(response)
    if tbl is None or tbl.empty:
        raise ValueError("The FRB table is empty or could not be processed. Please check the data source.")
    return tbl

def chime_points():
    """
    Extract redshifts and DMs of localised CHIME FRBs from ``chimetable.csv``.

    Selects FRBs with status 'Redshift', POx >= 0.9 and z >= 0, and adds one
    z = 1.24 FRB. The DM returned is DM - DM_ISM.

    Returns
    -------
    chime_zs : np.ndarray
        Redshifts.
    chime_dms : np.ndarray
        DM - DM_ISM [pc cm^-3].
    """
    tbl = pd.read_csv('/Users/lmasriba/FRBs/zdm/papers/hostz/chimetable.csv')
    # select only CHIME FRBs with column 'status' = 'Redshift', 'POx' >= 0.9, and 'z' >= 0.0
    chime_frbs = tbl[(tbl['status'] == 'Redshift') & (tbl['POx'] >= 0.9) & (tbl['z'] >= 0.0)]
    chime_dms = chime_frbs['DM'].values - chime_frbs['DM_ISM'].values
    chime_zs = chime_frbs['z'].values
    chime_dms = np.append(chime_dms,1490.)
    chime_zs = np.append(chime_zs, 1.24)
    return chime_zs, chime_dms


def sample_grid(gri,z_data, dm_data):
    """
    Bootstrap 2D KS test between a grid and observed (z, DM) points.

    Draws ``Nsample`` FRBs from the grid ``boots`` times (globals) and runs
    ``ndtest.ks2d2s`` against the data each time.

    Parameters
    ----------
    gri : zdm.grid.Grid
        Grid to sample with ``GenMCSample``.
    z_data, dm_data : array-like
        Observed redshifts and DMs.

    Returns
    -------
    pval : float
        Median p-value over the bootstraps.
    ks_stat : float
        Placeholder, always 1. (the KS statistic is not computed).
    """

    pvals = np.empty(boots,dtype=np.float64)
    ks_stats = np.empty(boots,dtype=np.float64)

    for i in range(boots):
        # create DM_EG by sampling the grid
        frbs = gri.GenMCSample(Nsample)
        frbs = np.array(frbs)
        z_sample = frbs[:,0]
        dm_sample = frbs[:,1]

        # perform 2D KS test between the sampled points and the data points
        P = ndtest.ks2d2s(z_data, dm_data, z_sample, dm_sample, extra=False)

        pvals[i] = P
        #ks_stats[i] = D

    return np.median(pvals), 1. # np.median(ks_stats)


# =============================================================================
# Plotting: combined / summary figures
# =============================================================================

def bigplot():
    """
    Plot the Macquart relation for n_z = 0, 2, 3 on one panel (``biplot.pdf``).

    Shows the 16/50/84 per cent contours of p(DM_EG | z) for each n_z, with
    localised MeerTRAP, DSA and ASKAP/CRAFT ICS 1300 FRBs.
    """
    powns = [0.0, 2.0, 3.0]
    colormap = ['Blues', 'Oranges', 'Greens']
    cont_color = ['DeepSkyBlue', 'orange', 'g']
    alphas = [0.1, 0.3, 0.15]

    fig, axo = plt.subplots(figsize=(6, 5))

    defaultsize=12
    # CHANGED (2026-12-06): removed dead assignment `ds=4` (never used)
    font = {
            # 'family' : 'Helvetica',
            'weight' : 'normal',
            'size'   : defaultsize}
    matplotlib.rc('font', **font)



    # plot just the points here to get the legend right, then plot the contours in the loop
    state = set_state(0)
    names=["MeerTRAPcoherent","DSA","CRAFT_ICS_1300"]
    ss,gs = loading.surveys_and_grids(
            survey_names=names,repeaters=False,init_state=state,sdir=sdir,verbose=False)

    s=ss[0]
    g=gs[0]
    name = names[0]


    ###### Get list of z and dm for DSA, CRAFT and CHIME localised FRBs #####
    # TODO (review 2026-12-06): ICS_names (CRAFT_ICS_892/1632) are loaded but unused; the "ICS" points
    # below come from ss[2] = CRAFT_ICS_1300.
    ICS_names=["CRAFT_ICS_892", "CRAFT_ICS_1632"]
    ics_ss, ics_gs = loading.surveys_and_grids(survey_names=ICS_names, sdir=sdir, init_state=state, verbose=False)

    dsa_Zs = ss[1].Zs[ss[1].zlist]
    dsa_DMs = ss[1].DMEGs[ss[1].zlist]

    ics_Zs = np.array( ss[2].Zs[ss[2].zlist].tolist())
    ics_DMs = np.array( ss[2].DMEGs[ss[2].zlist].tolist())



    meerkat_df = pd.read_csv('/Users/lmasriba/FRBs/zdm/papers/lsst/Data/meerkat_mr_all.txt', delim_whitespace=True, comment='#')
    meerkat_df.columns = ['name', 'DMX', 'zspec', 'RA', 'Dec', 'zspec_err']
    zzt = np.array(meerkat_df['zspec'].values, dtype=np.float64)
    dms = np.array(meerkat_df['DMX'].values, dtype=np.float64)

    zzt = np.append(zzt, 2.148)
    dms = np.append(dms, 2398.03)

    ###### plots MeerTRAP zDM figure ###########
    Zs = [zzt, dsa_Zs, None, ics_Zs]
    DMs = [dms, dsa_DMs, None, ics_DMs]
    point_labels = [None, None, None, None]

    data_clrs = ['r', 'b', 'k', '0.3']
    markers = ["s", "<", "+", "o"]
    markersize = [6, 6, 4, 6]
    ewidths = [0.35, 0.35, 0.1, 0.35]
    alphax = [1, 1, 1, 1]
    facex = ['none', 'none', 'k', 'none']
    edge_clrs = ['r', 'b', 'k', '0.1']

    plt_dicts = []
    cont_dicts = None
    for i in range(len(data_clrs)):
        plt_styles = {
            'color': data_clrs[i],
            'marker': markers[i],
            'markersize': markersize[i],
            'label': point_labels[i],
            'markeredgewidth': ewidths[i],
            'alpha': alphax[i],
            'markerfacecolor': facex[i],
            'markeredgecolor': edge_clrs[i]
        }
        plt_dicts.append(plt_styles)




    for it,nz in enumerate(powns):

        showplot,  colorbar = (True, True) if it==2 else (False,  False)
        ytic=True
        label='$\\log_{10} p({\\rm DM}_{\\rm EG}|z)$ [a.u.]' if it==2 else None
        ylabel='${\\rm DM}_{\\rm EG}\,({\\rm DM}_{\\rm cosmic} + {\\rm DM}_{\\rm host})\, {\\rm [pc\,cm^{-3}]}$' if it==2 else None

        state = set_state(nz)
        names=["MeerTRAPcoherent","DSA","CRAFT_ICS_1300"]
        ss,gs = loading.surveys_and_grids(
            survey_names=names,repeaters=False,init_state=state,sdir=sdir)

        s=ss[0]
        g=gs[0]
        name = names[0]



        figures.plot_grid(
                    g.smear_grid,
                    g.zvals,
                    g.dmvals,
                    norm=3,
                    log=True,
                    FRBDMs=DMs,
                    FRBZs=Zs,
                    plt_dicts=plt_dicts,
                    label=label,
                    project=False,
                    ylabel=ylabel,
                    zmax=zmax,DMmax=5000.,
                        showplot=showplot,
                        name='biplot.pdf',
                        save=True,
                        conts=[0.16, 0.5, 0.84],
                        cont_clrs=np.repeat(cont_color[it],3),
                        myaxes= axo,
                        it = it,
                        legend=False,
                        colorbar=colorbar,
                        ytic=ytic,
                        #title=f'$DM_{{\\rm host}}\propto (1+z)^{powind[it]:.0f}$',
                        pval=None,
                        ks_stat=None,
                        power_host=nz,
                        cmap = None,
                        alpha=alphas[it],
                        inbetween=True,
                        mylegend = True,
                        bigplot=True
                    )

def subplots():
    """
    Create the four 1x4 figures (ASKAP, MeerTRAP, DSA, CHIME) and the FRB marker style.

    Returns
    -------
    axes1, axes2, axes3, axes4 : arrays of matplotlib.axes.Axes
        Panels for ASKAP/CRAFT ICS 1300, MeerTRAP coherent, DSA-110 and CHIME
        (one panel per n_z).
    plt_styles : dict
        Marker style for the FRB points.
    fig1, fig2, fig3, fig4 : matplotlib.figure.Figure
        The corresponding figures.
    """
    subplot_kw = {'box_aspect': 1}
    gridspec_kw = {'wspace': 0.19, 'left': 0.06, 'right': 0.98, 'top': 0.88, 'bottom': 0.14}

    fig1, axes1 = plt.subplots(1, 4, figsize=(18, 4.5), sharey=True, subplot_kw=subplot_kw, gridspec_kw=gridspec_kw)
    fig2, axes2 = plt.subplots(1, 4, figsize=(18, 4.5), sharey=True, subplot_kw=subplot_kw, gridspec_kw=gridspec_kw)
    fig3, axes3 = plt.subplots(1, 4, figsize=(18, 4.5), sharey=True, subplot_kw=subplot_kw, gridspec_kw=gridspec_kw)
    fig4, axes4 = plt.subplots(1, 4, figsize=(18, 4.5), sharey=True, subplot_kw=subplot_kw, gridspec_kw=gridspec_kw)

    fig1.suptitle('ASKAP/CRAFT ICS 1300',fontsize=16)
    fig2.suptitle('MeerTRAP Coherent',fontsize=15)
    fig3.suptitle('DSA-110',fontsize=16)
    fig4.suptitle('CHIME',fontsize=16)

    defaultsize=16
    # CHANGED (2026-12-06): removed dead assignment `ds=4` (never used)
    font = {
            # 'family' : 'Helvetica',
            'weight' : 'normal',
            'size'   : defaultsize}
    matplotlib.rc('font', **font)

    # Set colours and styles for plotting contours and FRBs
    for ax in [axes1, axes2, axes3, axes4]:
        for a in ax:
            a.yaxis.set_tick_params(labelleft=True)
    data_clrs = 'k'
    markers="x"
    markersize = 5
    ewidths = 1

    plt_styles = {
        'color': data_clrs,
        'marker': markers,
        'markersize': markersize,
        'label': None,
        'markeredgewidth': ewidths
    }
    return  axes1,  axes2, axes3,  axes4, plt_styles, fig1, fig2, fig3, fig4



def pz_dist():
    """
    Plot p(z) for MeerTRAP, DSA-110 and ASKAP for n_z = 0, 1, 2, 3 (``pz_dist.pdf``).
    """
    subplot_kw = {'box_aspect': 1}
    gridspec_kw = {'wspace': 0.45, 'left': 0.06, 'right': 0.98, 'top': 0.88, 'bottom': 0.14}

    fig, axi = plt.subplots(1, 3, figsize=(14, 4), subplot_kw=subplot_kw, gridspec_kw=gridspec_kw)

    defaultsize=16
    # CHANGED (2026-12-06): removed dead assignment `ds=4` (never used)
    font = {
            # 'family' : 'Helvetica',
            'weight' : 'normal',
            'size'   : defaultsize}
    matplotlib.rc('font', **font)

    names = ['MeerTRAP', 'DSA-110', 'ASKAP']

    # local n_z list (shadows the global powind)
    powind = [0.0, 1.0, 2.0, 3.0]
    for i,nz in enumerate(powind):
        state = set_state(nz)

        ss,gs = creategrid(state,['MeerTRAPcoherent', 'DSA', 'CRAFT_ICS_1300'])
        xp = -1
        for s, g in zip(ss, gs):
            pz = g.rates.sum(axis=1)
            xp += 1
            nz = int(nz)
            axi[xp].plot(
                g.zvals,
                pz,
                label=rf'${{\rm DM}}_{{\rm host}}\propto (1+z)^{{{nz}}}$'
            )
            axi[xp].set_xlabel('Redshift (z)')
            axi[xp].set_ylabel('p(z) [a.u.]')
            axi[xp].set_xlim(0, 2.5)
            axi[xp].set_title(names[xp])

    plt.legend()
    plt.tight_layout()
    plt.savefig('pz_dist.pdf',dpi=300,bbox_inches='tight')
    plt.show()


# =============================================================================
# Mock surveys: ECSV headers, grid creation and sampling
# =============================================================================

def load_meertrap_text():
    """
    Return the ECSV header (prefix) for a mock MeerTRAP coherent survey.

    Returns
    -------
    Prefix : str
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

def load_craco_text():
    """
    Return the ECSV header (prefix) for a mock ASKAP/CRAFT ICS 1300 survey.

    Returns
    -------
    Prefix : str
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
# - {survey_data: '{"observing": {"NORM_FRB": 19, "TOBS": 165.506756761, "MAX_IDT": 4096, "MAX_IW": 12, "MAXWMETH": 1}, 
#                   "telescope": {"BEAM": "ASKAP_1300", "DIAM": 12.0, "NBEAMS": 36, "NBINS": 5, "WDATA": 1}}'}\n"""

    return Prefix

def load_dsa_text():
    """
    Return the ECSV header (prefix) for a mock DSA-110 survey.

    Returns
    -------
    Prefix : str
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
# - {survey_data: '{"observing": {"MAX_LOC_DMEG": -1, "FBAR": 1405.0, "MAX_DM": 1500},
#                   "telescope": {"BMETHOD": 0, "BTHRESH": 0.001, "DIAM": 4.65,
#                       "NBEAMS": 1,"NBINS": 10, "FBAR": 1405, "FRES": 0.244141,
#                       "TRES":0.262144,"SNRTHRESH":8.5}}'}\n"""

    return Prefix


def create_mock_survey( nz,  vey=None):
    """
    Build the grid from which a mock survey is drawn, and its ECSV header.

    Parameters
    ----------
    nz : float
        n_z used for the grid (the "true" value of the mock survey).
    vey : str
        'CRAFT' (CRAFT_ICS_1300), 'MeerTRAP' (MeerTRAPcoherent) or 'DSA'.

    Returns
    -------
    gs : zdm.grid.Grid
        Grid of the real survey with the given n_z (rates calculated).
    Prefix : str
        ECSV header for the mock survey file.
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


    # for these surveys H0 = 67 and lmean = 2.18


    param_dict={'sfr_n': 0.21, 'alpha': 0.11,  'lsigma': 0.42, 'lEmax': 41.37, 'lmean': 2.18,
                'lEmin': 39.47, 'gamma': -1.04, 'H0': 67.0, 'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0, 'logF':-0.49, 'ISM':0.0, 'DMhalo':0.0, 'sigmaHalo':0.0}

    state = parameters.State()
    state.set_astropy_cosmo(Planck18)
    state.update_params(param_dict)
    param_nz = {'n_z': nz}
    state.update_params(param_nz)

    ss,gs = creategrid(state,name)

    gs=gs[0]
    gs.calc_rates()

    return gs, Prefix


# TODO (review 2026-12-06): GenMCSample column 3 is s = SNR/SNR_threshold, not SNR: the cut `s > snrth` with
# snrth 2.5/8.5/10 keeps only FRBs 2.5-10x above threshold, and writing SNR as s*10 is right only if SNRTHRESH=10.
# The while loop overshoots nfrbs by up to one batch (all nfr FRBs are written). WIDTH is written as -1.0 although
# the CRAFT prefix has WDATA: 1. The default zmax=None would crash in `<= zmax`.
def sampling(gs, nfrbs, Prefix,zlim, survey,zmax=None):
    """
    Draw a mock FRB sample from a grid and write it to ``./mock_survey_sig.ecsv``.

    FRBs are drawn in batches of 300 with ``GenMCSample`` until at least
    ``nfrbs`` pass the cuts zlim <= z < 5, z <= zmax, DM > 0 and
    column 3 > snrth.

    Parameters
    ----------
    gs : zdm.grid.Grid
        Grid to sample (from ``create_mock_survey``).
    nfrbs : int
        Minimum number of FRBs in the mock survey.
    Prefix : str
        ECSV header written at the top of the file.
    zlim : float
        Minimum redshift.
    survey : str
        'CRAFT', 'DSA' or 'MeerTRAP'; sets snrth and the FBAR/BW columns.
    zmax : float
        Maximum redshift.
    """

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
    while nfr < nfrbs:
        frbs = gs.GenMCSample(300)
        frbs = frbs[np.where((frbs[:,0] >= zlim) &(frbs[:,3] > snrth) &(frbs[:,1] > 0.0)& (frbs[:,0] < 5) & (frbs[:,0] <= zmax))]

        nfr += len(frbs)
        print ("number of FRBs:", nfr)
        zs = np.append(zs, frbs[:,0])
        dmx = np.append(dmx, frbs[:,1])
        bs = np.append(bs, frbs[:,2])
        snrs = np.append(snrs, frbs[:,3]*10.0)
        ws = np.append(ws, frbs[:,4])

    fp=open("./mock_survey_sig.ecsv","w+")
    fp.write(Prefix)
    fp.write("TNS        DM             RA      DEC         Z                 SNR                   WIDTH        Gl      Gb     DMG           FBAR     BW\n")
    for i in range(nfr):
        fp.write('{0:5}'.format(str(i)))
        fp.write('{0:20}'.format(str(dmx[i])))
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


# =============================================================================
# Slice driver: mock surveys + likelihood slices through n_z
# =============================================================================

def run_mcmc_for_slices(realz ):
    """
    Generate mock surveys and evaluate likelihood slices through n_z (lsigma version).

    For every configuration (nfrbs, zmin/zmax, survey, true n_z) a mock survey
    is written to ``./mock_survey_sig.ecsv`` (``sampling``), then for every
    host-DM width lsigma in ``mus`` the command

        python run_nz_slice_sigma.py -n 20 --min=-2.2 --max=5.2 -f mock_survey_sig
            --nz <nz> --mu <lsigma> --arrayname <filename> --it <j>

    is run, which evaluates the likelihood at 20 n_z values in [-2.2, 5.2] and
    stores it in column j of ``<filename>.npz``
    (``<survey>_zmin_<i>_zmax_<name>_nz_<nz_name>_nfrbs_<nfrbs>_sig_h``), read
    later by ``plotstuff_sigma.py``.

    Parameters
    ----------
    realz : int
        Number of mock-survey realisations per configuration.

    Raises
    ------
    RuntimeError
        If ``run_nz_slice_sigma.py`` exits with a non-zero code (the error
        message still says ``run_nz_slice.py``).
    """
    # TODO (review 2026-12-06): run_nz_slice_sigma.py accumulates (+=) into an existing <filename>.npz, so re-running an
    # existing configuration adds onto old results; with realz>1 the realisations are summed.
    nz_try = np.array([1.0])
    nz_names = ["1"]
    mus = np.arange(0.1, 1.5, 0.2)
    zmas = np.array([800.,  0.2, 800.])
    zmasname = np.array(["none","02" ,  "none"])
    zminame = np.array([0,0,1])
    for nfrbs in [1000]: # 10,
        for p,zlim in enumerate(np.array([0., 0.])):
            zma = zmas[p]
            for vrus in [ "CRAFT"]: #, "MeerTRAP", "CRAFT"]:# "MeerTRAP"]: #, "DSA"]: #, "CRAFT"]: pending is CRAFT with zlim>1 and 50 FRBs
                for i in range(len(nz_try)):
                    grid, Prefix = create_mock_survey(vey=vrus, nz=nz_try[i])
                    filename = str(vrus)+"_zmin_"+str(int(zminame[p]))+"_zmax_"+str((zmasname[p]))+"_nz_"+str(nz_names[i])+"_nfrbs_"+str(nfrbs)+"_sig_h" # "+str(int(zma))+"
                    print ("Running MCMC for survey ", vrus, " nfrb = ", nfrbs, " zlim = ", zlim, " nz = ", nz_try[i])

                    for a in range(realz):
                        sampling(grid, nfrbs, Prefix, zlim, vrus,zmax=zma)
                        for j in range(len(mus)):
                            exit_code = os.system(
                                "python run_nz_slice_sigma.py -n 20 --min=-2.2 --max=5.2 -f mock_survey_sig --nz "
                                +str(nz_try[i])+" --mu "+str(mus[j])+" --arrayname "+str(filename)+" --it "+str(j)
                            )
                            if exit_code != 0:
                                raise RuntimeError(f"run_nz_slice.py failed with exit code {exit_code}")


# =============================================================================
# Plotting: redshift shift Delta z between n_z = 1 and n_z = 0
# =============================================================================

def delta_z():
    """
    Plot Delta z = z(DM | n_z=1) - z(DM | n_z=0) versus DM_EG (``delta_z.pdf``).

    For MeerTRAP coherent, DSA-110 and ASKAP/CRAFT ICS 1300, the 2.5, 16, 50,
    84 and 97.5 percentiles of p(z | DM) are computed from the grid rates for
    n_z = 0 and 1 and their differences are plotted.
    """
    survey_names = ["MeerTRAPcoherent", "DSA", "CRAFT_ICS_1300"]

    name =  ["MeerTRAP coherent", "DSA-110", "ASKAP"]

    def _median_z_from_rates(g):
        """
        Percentiles of p(z | DM) in each DM bin of a grid.

        Parameters
        ----------
        g : zdm.grid.Grid

        Returns
        -------
        z16, z25, zmed, z84, z975 : np.ndarray
            16th, 2.5th, 50th, 84th and 97.5th percentile redshift per DM bin
            (NaN where the column has no rate). Note the order: z25 holds the
            2.5th percentile.
        """
        zmed = np.full(g.dmvals.size, np.nan, dtype=float)
        z16 = np.full(g.dmvals.size, np.nan, dtype=float)
        z84 = np.full(g.dmvals.size, np.nan, dtype=float)
        z25 = np.full(g.dmvals.size, np.nan, dtype=float)
        z975 = np.full(g.dmvals.size, np.nan, dtype=float)

        rates = np.asarray(g.rates, dtype=float)

        for j in range(rates.shape[1]):  # loop over DM bins
            pz = rates[:, j]
            norm = pz.sum()
            if norm <= 0:
                continue
            cdf = np.cumsum(pz / norm)
            k = np.searchsorted(cdf, [0.025, 0.16, 0.5, 0.84, 0.975])
            k = np.clip(k, 0, g.zvals.size - 1)
            zmed[j] = g.zvals[k[2]]
            z16[j] = g.zvals[k[1]]
            z84[j] = g.zvals[k[3]]
            z25[j] = g.zvals[k[0]]
            z975[j] = g.zvals[k[4]]
        return z16, z25, zmed, z84, z975

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)

    i =0
    for ax, sname in zip(axes, survey_names):
        state0 = set_state(0.0)
        _, grids0 = creategrid(state0, [sname])
        g0 = grids0[0]

        state1 = set_state(1.0)
        _, grids1 = creategrid(state1, [sname])
        g1 = grids1[0]

        z16_0, z25_0, zmed0, z84_0, z975_0 = _median_z_from_rates(g0)
        z16_1, z25_1, zmed1, z84_1, z975_1 = _median_z_from_rates(g1)

        # Use the common DM range if binning differs
        #dm_min = max(g0.dmvals.min(), g1.dmvals.min())
        #dm_max = min(g0.dmvals.max(), g1.dmvals.max())
        dm_plot = g0.dmvals #[(g0.dmvals >= dm_min) & (g0.dmvals <= dm_max)]

        #z0i = np.interp(dm_plot, g0.dmvals, zmed0, left=np.nan, right=np.nan)
        #z1i = np.interp(dm_plot, g1.dmvals, zmed1, left=np.nan, right=np.nan)
        #dz = z1i - z0i
        dz16i = z16_1 - z16_0
        dz25i = z25_1 - z25_0
        dzmedi = zmed1 - zmed0
        dz84i = z84_1 - z84_0
        dz975i = z975_1 - z975_0

        #ax.plot(dm_plot, dz, lw=1.8)
        ax.plot(dm_plot, dz25i, color='C6', lw=0.8, ls='-', label='$2.5\%$')
        ax.plot(dm_plot, dz16i, color='C2', lw=0.8, ls='-', label='$16\%$')
        ax.plot(dm_plot, dzmedi, color='C0', lw=1.8, label='Median')
        ax.plot(dm_plot, dz84i, color='C5', lw=0.8, ls='-', label='$84\%$')
        ax.plot(dm_plot, dz975i, color='C1', lw=0.8, ls='-', label='$97.5\%$')
        ax.axhline(0.0, color="k", ls="--", lw=0.8, alpha=0.7)

        ax.set_title(name[i], fontsize=14)
        ax.set_xlabel(r"${\rm DM}_{\rm EG}\ [{\rm pc\ cm^{-3}}]$", fontsize=15)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 7000)
        i += 1


        ax.tick_params(axis='x', labelsize=11.5)
        ax.tick_params(axis='y', labelsize=14)

        ax.text(
            0.94, 0.04, r"$n_z=0$ overestimates $z$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=15
        )
        ax.text(
            0.04, 0.86, r"$n_z=0$ underestimates $z$",
            transform=ax.transAxes, ha="left", va="top", fontsize=14
        )


    axes[0].set_ylabel(
        r"$\Delta z\,[z(\mathrm{DM}\mid n_z=1)-z(\mathrm{DM}\mid n_z=0)]$",
        fontsize=14
    )
    plt.legend(loc='upper right', fontsize=12)
    plt.tight_layout()
    plt.savefig('delta_z.pdf', dpi=300, bbox_inches='tight')
    plt.show()


# CHANGED (2026-12-06): module-level call wrapped in `if __name__ == "__main__":` so the file can be imported without running the slices
if __name__ == "__main__":
    run_mcmc_for_slices(realz=1)
