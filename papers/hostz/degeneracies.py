from astropy.cosmology import Planck18
#from zdm.zdm import cosmology as cos
#from zdm.zdm import misc_functions
from zdm.zdm import parameters
from zdm.zdm import figures
#from zdm import survey
from zdm.zdm import pcosmic
#from zdm import iteration as it
from zdm.zdm import loading
from zdm.zdm import MCMC_for_slices
from zdm.zdm import MCMC
#from zdm import io
import matplotlib.pyplot as plt
import cmasher as cmr
import matplotlib
import pandas as pd
import numpy as np
#from pkg_resources import resource_filename
#import time
import os
import ndtest


from chime_ffff_pz.scripts import frb_table
from frb.scripts.pzdm_mag import main as pzdm_mag_main


def set_state(nz):
    """
    Initializes the state with the given power-law index for redshift evolution of host DM contribution (n_z).
    """
    param_dict={'sfr_n': 0.21, 'alpha': 0.11, 'lmean': 2.18, 'lsigma': 0.42, 'lEmax': 41.37, 
                'lEmin': 39.47, 'gamma': -1.04, 'H0': 70.23, 'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0}
    
    state = parameters.State()
    state.set_astropy_cosmo(Planck18)
    state.update_params(param_dict)
    param_nz = {'n_z': nz}
    state.update_params(param_nz)

    # Initialize with state parameters
    #cos.set_cosmology(state.params)
    #cos.init_dist_measures()
    return state



def creategrid(state,surv):
    # creates a grid object with the given state parameters
    surveys, grids = loading.surveys_and_grids(init_state=state, survey_names = surv,   
        repeaters=False, sdir=sdir)
    
    return surveys,grids
    



def mask_plot( dmvals, zvals, state):
    """
    Plots the DM mask as a function of DM and redshift for a given state.
    """
    mask = pcosmic.get_dm_mask(dmvals, (state.host.lmean, state.host.lsigma, state.host.n_z), zvals)
    plt.imshow(mask, aspect='auto', origin='lower', extent=(dmvals[0], dmvals[-1], zvals[0], zvals[-1]))
    plt.xlabel('DM')
    plt.ylabel('Redshift')
    plt.title('DM Mask with Redshift Evolution (n_z={})'.format(state.host.n_z))
    plt.colorbar(label='Mask Value')
    plt.show()


def pzdm_plot(state,surveys,grids,axx,it,plt_styles, name, FRBDMs=None, FRBZs=None):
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
    Plots the Macquart relation (p(DM_cosmic + DM_host | z)) -- it is survey independent.
    """
    showplot,  colorbar = (True, True) if it==3 else (False,  False)
    legend = True if it==3 else False
    ytic=True 
    label='$\\log_{10} p({\\rm DM}_{\\rm EG}|z)$ [a.u.]' if it==3 else None
    ylabel='${\\rm DM}_{\\rm EG}$' if it==0 else None
    for s, g in zip(surveys, grids):        
        if s.zlist is not None:
            OK = s.zlist
            FRBD=s.DMEGs[s.zlist]
            FRBZ=s.Zs[s.zlist]
        else:
            FRBD=None
            FRBZ=None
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
    Plots the Macquart relation with localised FRBs.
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
                OK = s.zlist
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
    Plots the MeerTRAP zDM figure with localised FRBs.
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
    Plots the DSA zDM figure with localised FRBs.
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
            OK = s.zlist
            FRBD=s.DMEGs[s.zlist]
            FRBZ=s.Zs[s.zlist]
        else:
            FRBD=None
            FRBZ=None
        pzdm_plot(state,surveys,grids,axes3[it],it,plt_styles, name='DSA', FRBDMs=FRBD, FRBZs=FRBZ)

def askap(axes1,plt_styles):
    """
    Plots the ASKAP CRAFT ICS 1300 zDM figure with localised FRBs.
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
            OK = s.zlist
            FRBD=s.DMEGs[s.zlist]
            FRBZ=s.Zs[s.zlist]
        else:
            FRBD=None
            FRBZ=None
        pzdm_plot(state,surveys,grids,axes1[it],it,plt_styles, name='ASKAP', FRBDMs=FRBD, FRBZs=FRBZ)

        
    return 
def chime(axes4,plt_styles):
    """ 
    Plots the CHIME zDM figure with localised FRBs by compiling sums over all six declination bins.
    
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




def datapoints_meertrap():
    meerkat_df = pd.read_csv('/Users/lmasriba/FRBs/zdm/papers/lsst/Data/meerkat_mr.txt', delim_whitespace=True,  comment='#')
    meerkat_df.columns = ['name',  'DMX', 'zspec', 'RA', 'Dec',  'zspec_err']
    zzt = np.array(meerkat_df['zspec'].values,dtype=np.float64)
    dms = np.array(meerkat_df['DMX'].values,dtype=np.float64)
    
    zzt = np.append(zzt, 2.148)
    dms = np.append(dms, 2398.03)


    return zzt, dms

def datapoint_askap():
    return 1.016, 1427


def read_ffffpz_table():

    """
    Read the FRB table from FFFF-PZ.

    Returns:
        pd.DataFrame: DataFrame containing the FRB table.
    """
    
    # Create an instance of the FRBTable class
    response = frb_table.request_frb_table()
    # Process the response to get the DataFrame
    if response is None:
        raise ValueError("No data received from the FRB table request. Please check the request parameters or the service status.")
    tbl = frb_table.process_frb_table(response)
    if tbl is None or tbl.empty:
        raise ValueError("The FRB table is empty or could not be processed. Please check the data source.")
    return tbl

def chime_points():
    """Extracts the DM and redshift values for CHIME FRBs from the FFFF-PZ table."""
    tbl = pd.read_csv('/Users/lmasriba/FRBs/zdm/papers/hostz/chimetable.csv')
    # select only CHIME FRBs with column 'status' = 'Redshift',POx' >= 0.9, and 'z' >= 0.0
    chime_frbs = tbl[(tbl['status'] == 'Redshift') & (tbl['POx'] >= 0.9) & (tbl['z'] >= 0.0)]
    chime_dms = chime_frbs['DM'].values - chime_frbs['DM_ISM'].values
    chime_zs = chime_frbs['z'].values
    chime_dms = np.append(chime_dms,1490.)
    chime_zs = np.append(chime_zs, 1.24)
    return chime_zs, chime_dms


def sample_grid(gri,z_data, dm_data):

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

    
def bigplot():
    powns = [0.0, 2.0, 3.0]
    colormap = ['Blues', 'Oranges', 'Greens']
    cont_color = ['DeepSkyBlue', 'orange', 'g']
    alphas = [0.1, 0.3, 0.15]

    fig, axo = plt.subplots(figsize=(6, 5))

    defaultsize=12
    ds=4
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
    Creates subplots for Macquart, MeerTRAP, DSA, and CHIME, and sets up plotting styles.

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
    ds=4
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
    Plots the redshift distribution of FRBs for different power-law indices of host DM evolution.
    """
    subplot_kw = {'box_aspect': 1}
    gridspec_kw = {'wspace': 0.45, 'left': 0.06, 'right': 0.98, 'top': 0.88, 'bottom': 0.14}

    fig, axi = plt.subplots(1, 3, figsize=(14, 4), subplot_kw=subplot_kw, gridspec_kw=gridspec_kw)
        
    defaultsize=16
    ds=4
    font = {
            # 'family' : 'Helvetica',
            'weight' : 'normal',
            'size'   : defaultsize}
    matplotlib.rc('font', **font)

    names = ['MeerTRAP', 'DSA-110', 'ASKAP']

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

def load_meertrap_text():
    """
    returns MeerTRAP prefixes and suffixes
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
    returns CRACO prefixes and suffixes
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
    returns DSA prefixes and suffixes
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
    Creates  mock survey files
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


    # for these surveys H0 = 68 and lmean = 2.18 


    param_dict={'sfr_n': 0.21, 'alpha': 0.11,  'lsigma': 0.42, 'lEmax': 41.37, 'lmean': 2.18,
                'lEmin': 39.47, 'gamma': -1.04, 'H0': 68., 'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0, 'logF':-0.43}
    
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
    nfr =0
    dmx = np.array([],dtype=float)
    zs = np.array([],dtype=float)
    bs = np.array([],dtype=float)
    ws = np.array([],dtype=float)
    snrs = np.array([],dtype=float)
    while nfr < nfrbs:
        frbs = gs.GenMCSample(300)
        frbs = frbs[np.where((frbs[:,0] >= zlim) &(frbs[:,3] > 10.) &(frbs[:,1] > 150.0)& (frbs[:,0] < 5) & (frbs[:,0] <= zmax))]
                
        nfr += len(frbs)
        print ("number of FRBs:", nfr)
        zs = np.append(zs, frbs[:,0])
        dmx = np.append(dmx, frbs[:,1])
        bs = np.append(bs, frbs[:,2])
        snrs = np.append(snrs, frbs[:,3]*10.0)
        ws = np.append(ws, frbs[:,4])
 
    fp=open("./mock_survey.ecsv","w+")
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
        fp.write('{0:8}'.format("35.0"))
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


def run_mcmc_for_slices(realz ):
        nz_try = np.array([0.0, 2.0])
        nz_names = ["0","2"]
        mus = np.arange(1.4, 2.4, 0.1)
        zmas = np.array([800])
        zminame = np.array([15])
        for nfrbs in [1000]: # 10,
            for p,zlim in enumerate(np.array([0.15])):
                zma = zmas[p]
                for vrus in [ "CRAFT"]:# "MeerTRAP"]: #, "DSA"]: #, "CRAFT"]: pending is CRAFT with zlim>1 and 50 FRBs
                    for i in range(len(nz_try)):
                        grid, Prefix = create_mock_survey(vey=vrus, nz=nz_try[i])
                        filename = str(vrus)+"_zmin_"+str(int(zminame[p]))+"_zmax_"+str(int(zma))+"_nz_"+str(nz_names[i])+"_nfrbs_"+str(nfrbs) # "+str(int(zma))+"
                        print ("Running MCMC for survey ", vrus, " nfrb = ", nfrbs, " zlim = ", zlim, " nz = ", nz_try[i]) 
                        
                        for a in range(realz):
                            sampling(grid, nfrbs, Prefix, zlim, vrus,zmax=zma)
                            for j in range(len(mus)):
                                exit_code = os.system(
                                    "python run_nz_slice.py -n 20 --min=0.0 --max=2.0 -f mock_survey --nz "
                                    +str(nz_try[i])+" --mu "+str(mus[j])+" --arrayname "+str(filename)+" --it "+str(j)
                                )
                                if exit_code != 0:
                                    raise RuntimeError(f"run_nz_slice.py failed with exit code {exit_code}")

        


def delta_z():
    survey_names = ["MeerTRAPcoherent", "DSA", "CRAFT_ICS_1300"]

    name =  ["MeerTRAP coherent", "DSA-110", "ASKAP"]

    def _median_z_from_rates(g):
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




# parameters
sdir = '/Users/lmasriba/FRBs/zdm/zdm/data/Surveys'

# power-law index for redshift evolution of host DM contribution. DM_host(z) = DM_host(z=0) * (1+z)^n_z.
powind = np.array([0., 1., 2., 3.])
zvals = np.linspace(0.0, 5.0, 500)
dmvals = np.linspace(0.0, 5000.0, 1000)
contur = [1. - 0.99, 1. - 0.86, 1. - 0.39]

zmax=6
DMmax=6000
Nsample = 1000
boots = 100



run_mcmc_for_slices(realz=1)