"""
Likelihood calculation routines for z-DM grids.

This module provides functions for computing log-likelihoods of FRB survey
data given model predictions from a Grid object. These likelihoods are used
for parameter estimation via MCMC or maximum likelihood methods.

The main likelihood components include:
- p(DM, z): Probability of observed DM and redshift (if localized)
- p(N): Poisson probability of total number of FRBs detected
- p(SNR): Signal-to-noise ratio distribution
- p(w, tau): Width and scattering time distributions

Main Functions
--------------
- `get_log_likelihood`: Compute total log-likelihood for a grid/survey pair
- `calc_likelihoods_1D`: Likelihood for 1D (DM only) FRB data
- `calc_likelihoods_2D`: Likelihood for 2D (DM + z) localized FRBs

Example
-------
>>> from zdm import iteration
>>> ll = iteration.get_log_likelihood(grid, survey)
>>> print(f"Log-likelihood: {ll}")

Author: C.W. James
"""

import os
import time
from IPython.terminal.embed import embed
import matplotlib.pyplot as plt
import numpy as np
import pandas
from scipy.optimize import minimize
# to hold one of these parameters constant, just remove it from the arg set here
from zdm import cosmology as cos
from scipy.stats import poisson
import scipy.stats as st
from zdm import energetics
from zdm import repeat_grid as zdm_repeat_grid
from zdm import optical_numerics as on

# (negative) penalty in log-space for impossible FRBs
PENALTY = 100


def get_joint_path_zdm_likelihoods(g, s, wrapper, norm=True, psnr=True, Pn=False,
                                    pdmz=True, pNreps=True, ptauw=False, pwb=False,
                                    return_all=False):
    """
    Compute total log-likelihood for a grid given, survey, and optical data.

    This is the main likelihood function used for parameter estimation.
    It combines multiple likelihood components depending on what data
    is available (DM only, localized z, SNR, etc.).
    
    The likelihood returned is the log10 likelihood, summed over all FRBs, of
    P(optical data,radio data) / P(optical data | true host unobserved)
    since that denominator is a constant which is independent of all parameters
    

    Parameters
    ----------
    grid : Grid or repeat_Grid
        Grid object containing model predictions.
    s : Survey
        Survey object containing FRB observations.
    norm : bool, optional
        If True, include normalization terms. Default True.
    psnr : bool, optional
        If True, include SNR distribution likelihood. Default True.
    Pn : bool, optional
        If True, include Poisson likelihood for total number. Default False.
    pNreps : bool, optional
        If True, include number of repeaters likelihood. Default True.
    ptauw : bool, optional
        If True, include p(tau, width) likelihood. Default False.
    pwb : bool, optional
        If True, include width/beam likelihood. Default False.
    return_all : bool, optional
        If true, return extra data
    
    Returns
    -------
    float
        Total log-likelihood value.
    data
        Extra data on FRB likelihoods
    
    
    ##### Info on PATH Results ####
    
    AppMags:
        float (array) of apparent magnitudes used by Wrapper over which p(m) is calculated.
    OK:
        array of ints, length NFRB, giving indices of original FRB list for which optical info (FRB file and
        candidate file) was found
    frblist:
        list of FRB TNS names for which optical data was found
    llpath:
        Total log-likelihood of that optical observation
    Ncand:
        list of NOK ints giving number of host candidates for each FRB
        
    The following are all lists, of length NOK, where each entry is itself a list of Ncand values
    
    AppMagPriors:
        list of NOK arrays of length AppMags giving priors p(m) for each FRB
    ObsMags:
        list of NOK lists giving host candidate observed magnitudes
    POx:
        list of NOK lists giving normalised posterior likelihoods of each galaxy being the host
    PxO:
        list of NOK lists giving likelihood of optical localisation given that candidate is the true host
    PO:
        list of NOK lists giving magnitude prior on each host galaxy
    PU:
        list of NOK floats giving prior on true host being unobservable
    PUx:
        list of NOK floats giving normalised posterior on true host being unobservable
    dms:
        DMEG values used for calculations above. Note that these currently do not include uncertainties
    rhom:
        list of NOK lists giving values of galaxy angular density rho(m)
    seps:
        list of NOK lists giving angular separation between candidates and FRB localisation [arcsec]
    sizes:
        list of NOK lists giving angular sizes of candidates [arcsec]
    pz:
        list of NOK lists giving p(z|xrad,m) if that galaxy is the true host
    pf:
        list of NOK lists giving p(z|m) if that galaxy is a field galaxy
    
    """
    
    # gets p(z|DM) for all FRBs, regardless of whether or not they are localised
    # does this for both reepaters and non-repeaters if it's a repeat grid
    # the returned arrays whebn PATH = True are dimensions NZ x NFRB
    data={}
    if isinstance(g, zdm_repeat_grid.repeat_Grid):
        # singles
        # repeaters
        opr = calc_likelihoods_1D(g, s, norm=norm, pdmz=pdmz, psnr=psnr, dolist=0, grid_type=1,
                            Pn=Pn, pNreps=pNreps, ptauw=ptauw, pwb=pwb,PATH=True)
        data["zdm_r"] = opr
        
        # repeaters
        # singles
        ops = calc_likelihoods_1D(g, s, norm=norm, pdmz=pdmz, psnr=psnr, dolist=0, grid_type=2,
                            Pn=Pn, ptauw=ptauw,pwb=pwb,PATH=True)
        
        data["zdm_s"] = ops
        
        llr,path_r = get_PATH_lls(s,g,wrapper,opr)
        lls,path_s = get_PATH_lls(s,g,wrapper,op)
        lltot = llr + lls
        data["path_r"] = path_r
        data["path_s"] = path_s
        data["lls"] = lls
        data["llr"] = llr
            
    else:
        op = calc_likelihoods_1D(g, s, norm=norm, pdmz=pdmz, psnr=psnr,dolist=0, Pn=Pn,
                                    ptauw=ptauw,pwb=pwb, PATH=True)
        data["zdm_s"] = op
        
        lltot,path_s = get_PATH_lls(s,g,wrapper,op)
        data["path_s"] = path_s
    
    
    # if return all, construct posterior distribution of magnitudes and radial offsets
    
    if return_all:
        # return all relevant information for all FRBs
        return lltot,data
    else:
        return lltot

def get_PATH_lls(s,g,wrapper,op):
    """
    Constructs a log-likelihood from the output of calc_likelihoods_1d
    for PATH. It takes the p(xrad) from calc_likelihoods_1d, and
    ads on values from PATH, including p(z|xrad)
    
    Args:
        s: survey object
        g: corresponding grid object
        wrapper: corresponding wrapper object
        op: output dict from calc_likelihoods_1D with PATH=True set
        
    Returns:
        lltot: total log10 likelihood
    """
    global PENALTY
    
    # only Pn - no FRBs!
    lltot = np.log10(op["pN"])
    
    if len(op["ilist"]) == 0:
        return lltot
    
    # we have FRBs - get their properties!
    pxrad = op["pxrad"] # probability of radio properties
    pzgxrad = op["pzgxrad"] # probability of z given radio properties
    
    # adds in repeat probabilities if it's there
    # probability of individual repeaters having that repeat rate. Wait. Should be as f(z)? Ah, shit...
    # in future, calculate p(z,DM) for each and every repeating FRB individually. For now, f*** it.
    # anyway, this will be potentially important
    if "pReps" in op:
        lltot += np.log10(op["pReps"])
    
    ##### only use FRBs when they have a viable p(z) distribution #####
    OKilist = op["ilist"][op["OK"]]
    frblist = s.frbs["TNS"].values[OKilist]
    pzlist = pzgxrad[:,op["OK"]].T
    
    scale = wrapper.OpticalState.path.Scale
    
    # filter for impossible FRBs. Only process optical observations where p(xrad) > 0
    NBAD = np.where(pxrad > 0.)[0]
    #frblist = frblist[OK]
    
    path_results = on.calc_path_priors(frblist,[s],[g],[wrapper],usemodel=True,
                                            failOK=True,doz=True,pzlist=pzlist,
                                            scale=scale)
    
    # this tells us which FRBs have valid host galaxy data
    path_lls = sum_path_lls(pxrad[op["OK"]],path_results)
    lltot += path_lls
    lltot -= PENALTY * len(op["BAD"]) # give a penalty for every FRB which is impossible
    return lltot,path_results
    
        
def sum_path_lls(pxrad,path_results):
    """
    Iterates over FRBs, checking which have PATH results,
    and summing the likelihood
    
    Args:
        psnrbw: list of p(snr,B,w) values
        path_results: dict containing path results for FRBs with optical images
    
    Returns:
        lltot (float): log-likelihood summed over all FRBs
    """
    
    # we now construct total likelihoods
    jpath=0
    lltot = 0.
    
    NFRB = pxrad.size
    ll2s=[]
    # adds in zDM log-likelihood info
    for i in np.arange(NFRB):
        ll1 = np.log10(pxrad[i]) # FRB data, from 1D FRB
        lltot += ll1
    
    # constructs likelihood for FRBs with PATH results
    for i,ipath in enumerate(path_results["OK"]):
        ll2,pOxlist,pUx = construct_popt(path_results["PO"][i],path_results["PxO"][i],
                            path_results["pz"][i],path_results["pf"][i],
                            path_results["PU"][i])
        # over-writes original PATH values, which are outdated (don't include redshift info)
        path_results["POx"][i] = pOxlist
        path_results["PUx"][i] = pUx
        lltot += ll2
        ll2s.append(ll2)
            
    path_results["llpath"]=np.array(ll2s)
    return lltot


def construct_popt(POs,PxOs,pzs,pfs,PU):
    """
    Constructs the optical likelihood from PATH output for a single FRB.
        Formally, this is p(xopt|xrad/p(xopt|U), since the math is *way* easier by normalising
        out p(xopt|U). p(xrad) is calculated in another step.
        It is given by \sum p(z|m) p(x|O) p(O|xrad) / P_F(z|m) \rho(m) + p(U|xrad)
        where p(z|m) is the redshift distribution assuming a galaxy is the true host,
        p(x|O) is the localisation probability, p(O|xrad) is the probability of the magnitude
        given expectations about the redshift and FRB host galaxy population, P_F is the redshift
        expectation for field galaxies, and \rho is the galaxy density on the sky. For galaxies
        with no redshift, p(z|m)/p_F(z|m) is set to unity
    
    Args:
        PO (list of floats, NFRB in length): prior P(O) from PATH
        PxO (list of floats, NFRB in length): list of p(x|O) values output by PATH
        PU (float): prior on P(U) as input to PATH
        pzs (list of floats): probabilities p(z|m) for most likely host, given it's the true host
        pfs (list of floats): probabilities of most likely host redshift if it is a field galaxy
    
    Returns:
        ll (float): log-likelihood of this FRB's optical data, summed over host candidates
                    and the unseen probability
    """
    # iterates over possible hosts. Gives P(x|O) P(O)/rho(m). * p(z)/p_f(z) if needed. Then adds P(U)
    ptot = 0.
    plist = np.zeros([len(POs)])
    
    for j,PO in enumerate(POs):
        p = PxOs[j] * PO # calculates P(x|O)*P(O)
        
        # multiplies by pz/pf ratio. We are assuming the correct values are passed to this function.
        # Currently, there is no firm method of knowing the correct z. If z was not available, both
        # of these will be unity
        p *= pzs[j]/pfs[j]
        plist[j] = p
        ptot += p
    ptot += PU
    pUx = PU/ptot
    pOxlist = plist/ptot
    ll = np.log10(ptot)
    return ll,pOxlist,pUx
    

def get_log_likelihood(grid, s, norm=True, psnr=True, Pn=False, pNreps=True, ptauw=False, pwb=False):
    """Compute total log-likelihood for a grid given survey data.

    This is the main likelihood function used for parameter estimation.
    It combines multiple likelihood components depending on what data
    is available (DM only, localized z, SNR, etc.).

    Parameters
    ----------
    grid : Grid or repeat_Grid
        Grid object containing model predictions.
    s : Survey
        Survey object containing FRB observations.
    norm : bool, optional
        If True, include normalization terms. Default True.
    psnr : bool, optional
        If True, include SNR distribution likelihood. Default True.
    Pn : bool, optional
        If True, include Poisson likelihood for total number. Default False.
    pNreps : bool, optional
        If True, include number of repeaters likelihood. Default True.
    ptauw : bool, optional
        If True, include p(tau, width) likelihood. Default False.
    pwb : bool, optional
        If True, include width/beam likelihood. Default False.

    Returns
    -------
    float
        Total log-likelihood value.
    """

    if isinstance(grid, zdm_repeat_grid.repeat_Grid):
        # Repeaters
        if s.nDr==1:
            llsum1 = calc_likelihoods_1D(grid, s, norm=norm, psnr=psnr, dolist=0, grid_type=1, Pn=Pn, pNreps=pNreps, ptauw=ptauw, pwb=pwb)
            llsum = llsum1
            # print(s.name, "repeaters:", lllist)
        elif s.nDr==2:
            llsum1 = calc_likelihoods_2D(grid, s, norm=norm, psnr=psnr, dolist=0, grid_type=1, Pn=Pn, pNreps=pNreps, ptauw=ptauw, pwb=pwb)
            llsum = llsum1
        elif s.nDr==3:
            llsum1 = calc_likelihoods_1D(grid, s, norm=norm, psnr=psnr, dolist=0, grid_type=1, Pn=Pn, pNreps=pNreps, ptauw=ptauw, pwb=pwb)
            llsum2 = calc_likelihoods_2D(grid, s, norm=norm, psnr=psnr, dolist=0, grid_type=1, Pn=False, pNreps=False, ptauw=ptauw, pwb=pwb)
            llsum = llsum1 + llsum2
        else:
            print("Implementation is only completed for nD 1-3.")
            exit()

        # Singles
        if s.nDs==1:
            llsum1 = calc_likelihoods_1D(grid, s, norm=norm, psnr=psnr, dolist=0, grid_type=2, Pn=Pn, ptauw=ptauw, pwb=pwb)
            llsum += llsum1
        elif s.nDs==2:
            llsum1 = calc_likelihoods_2D(grid, s, norm=norm, psnr=psnr, dolist=0, grid_type=2, Pn=Pn, ptauw=ptauw, pwb=pwb)
            llsum += llsum1
        elif s.nDs==3:
            llsum1 = calc_likelihoods_1D(grid, s, norm=norm, psnr=psnr, dolist=0, grid_type=2, Pn=Pn, ptauw=ptauw, pwb=pwb)
            llsum2 = calc_likelihoods_2D(grid, s, norm=norm, psnr=psnr, dolist=0, grid_type=2, Pn=False, ptauw=ptauw, pwb=pwb)
            llsum = llsum + llsum1 + llsum2
        else:
            print("Implementation is only completed for nD 1-3.")
            exit()
    else:
        if s.nD==1:
            llsum1 = calc_likelihoods_1D(grid, s, norm=norm, psnr=psnr, dolist=0, Pn=Pn, ptauw=ptauw, pwb=pwb)
            llsum = llsum1
        elif s.nD==2:
            llsum1 = calc_likelihoods_2D(grid, s, norm=norm, psnr=psnr, dolist=0, Pn=Pn, ptauw=ptauw, pwb=pwb)
            llsum = llsum1
        elif s.nD==3:
            llsum1 = calc_likelihoods_1D(grid, s, norm=norm, psnr=psnr, dolist=0, Pn=Pn, ptauw=ptauw, pwb=pwb)
            llsum2 = calc_likelihoods_2D(grid, s, norm=norm, psnr=psnr, dolist=0, Pn=False, ptauw=ptauw, pwb=pwb)
            llsum = llsum1 + llsum2
        else:
            print("Implementation is only completed for nD 1-3.")
            exit()
    return llsum


def calc_likelihoods_1D(grid,survey,doplot=False,norm=True,pdmz=True,psnr=True,
                    Pn=False,pNreps=True,ptauw=False,pwb=False,dolist=0,grid_type=0,PATH=False):
    """ Calculates 1D likelihoods using only observedDM values
    Here, Zfrbs is a dummy variable allowing it to be treated like a 2D function
    for purposes of calling.
    
    grid: the grid object calculated from survey
    
    survey: survey object containing the observed z,DM values
    
    doplot: will generate a plot of z,DM values
    
    norm:
        True: normalise p(DM,z) first
        False: do not normalise it
    
    pdmz:
        True: Calculate p(DM,z)
        False: do not calculate it
    
    psnr:
        True: calculate probability of observing each FRB at the observed SNR
        False: do not calculate this

    Pn:
        True: calculate probability of observing N FRBs
        False: do not calculate this
    
    pNreps:
        True: calculate probability of the number of repetitions for each repeater
        False: do not calculate this
    
    ptauw:
        True: calculate probability of intrinsic width and scattering *given* total width
        False: do not calculate this
    
    pwb:
        True: calculate probability of specific width and beam values, and psnr | bw
        False: do not calculate this; simply sum psnr over all possible p(b,w)
    
    PATH (bool):
        True: returns p(z|[properties]) for these FRBs, as well as p(properties).
            If set, dolist is returned as the third parameter
        False [default]: does not return these values.
    
    dolist:
        0: returns total log10 likelihood llsum only [float]
        1: also returns a dict of individual statistical contributions to log-likelihood
        2: also returns the above for every FRB individually
        Structure of llsum and longlist:
            ["pzDM"]["pDM"]
            ["pN"]
            ["Nexpected"] (only for 
            ["ptauw"]
                ["pbar"]
                ["piw"]
                ["ptau"]
                ["w_indices"]
            ["pbw"]
                ["pb"]
                ["pw"]
                ["pbgw"]
                ["pwgb"]
                ["pbw"]
                ["psnr_gbw"]
                ["psnrbw"]
            lllist: <Nfrbs>
            longlist [list of lists]:
                Pn: float
                zDM: PzDM
                zDM extras: P(z) P(DM), P(DM|z), P(z|DM)
                ptauw: p(tau|wtot), p(wtot), p(snr|wtot)
                psnr: p_snr (over all beams/widths)
                pwb: p(snr|b,w,z,dm), p(snr,b,w|z,DM), p(b|zDM), p(w|zDM), p(b|w,zDM), p(w|b,zDM), p(wb|zDM)
        else: returns nothing (actually quite useful behaviour!)
    
    grid_type:
        0: normal zdm grid
        1: assumes the grid passed is a repeat_grid.zdm_repeat_grid object and calculates likelihood for repeaters
        2: assumes the grid passed is a repeat_grid.zdm_repeat_grid object and calculates likelihood for single bursts

    """
    # this contains the penalty (in negative log-likelihood) for impossible FRBs
    global PENALTY
    
    if ptauw:
        if not survey.backproject:
            raise ValueError("Cannot calculate ptauw for this survey, please initialised backproject")
    if not psnr:
        pwb = False # cannot do pwb is snr is False
        
    # Determine which array to perform operations on and initialise
    if grid_type == 1: 
        rates = grid.get_exact_reps()
        if PATH:
            nozlist = survey.replist
        elif survey.nozreps is not None:
            nozlist = survey.nozreps
        else:
            raise ValueError("No non-localised repeaters in this survey, cannot calculate 1D likelihoods")
    elif grid_type == 2: 
        rates = grid.get_exact_singles()
        if PATH:
            nozlist=survey.singleslist
        elif survey.nozsingles is not None:
            nozlist=survey.nozsingles
        else:
            raise ValueError("No non-localised singles in this survey, cannot calculate 1D likelihoods")
    else: 
        rates=grid.get_rates()
        if PATH:
            nozlist = np.arange(survey.NFRB) # just use all the FRBs!
        elif survey.nozlist is not None:
            nozlist = survey.nozlist
            # dmhost_z branch (kept in merge 2026-12-06): drop nozlist indices that fall
            # outside the DM arrays, e.g. after hostz scripts filter FRBs with DMEG <= 0
            nozlist = np.asarray(nozlist); nnoz = min(survey.DMs.size, survey.DMEGs.size); nozlist = nozlist[(nozlist >= 0) & (nozlist < nnoz)]
        else:
            raise ValueError("No non-localised FRBs in this survey, cannot calculate 1D likelihoods")
    
    
    # extract extragalactic DMEGs, and appropriate bweights and w_weights
    DMobs=survey.DMEGs[nozlist]
    
    # contains total log likelihood for all FRBs to be analysed
    llsum=0
    
    
    if PATH:
        # create PATH dict
        PATH_OP={}
        PATH_OP["ilist"] = nozlist # record which FRBs in survey are being analysed
        PATH_OP["BAD"] = [] # records bad FRBs from original list
    
    # checks to see if any FRBs have impossible DMs, and then removes them from the calculation list
    # gives a penalty to llsum for any such FRBs
    if grid.state.MW.sigmaDMG == 0.0 and grid.state.MW.sigmaHalo == 0.0:
        if np.any(DMobs < 0):
            bad = np.where(DMobs < 0.)[0]
            # record how many FRBs are impossible
            if PATH:
                for entry in bad:
                    PATH_OP["BAD"].append(nozlist[entry])
            nozlist = np.delete(nozlist,bad)
            DMobs = survey.DMEGs[nozlist]
            llsum -= len(bad) * PENALTY #large penalty in log-likelihood if frbs have negative DM!
            
                
            
    bweights = survey.frb_bweights[nozlist,:]
    wweights = survey.frb_wweights[nozlist,:]
    
    dmvals=grid.dmvals
    zvals=grid.zvals
    
    lllist={}
    longlist={}
    idms1,idms2,dkdms1,dkdms2 = grid.get_dm_coeffs(DMobs)
    
    ####### Check to see if there is a chance of observing anything ######
    pdm=np.sum(rates,axis=0)
    
    # checks in case there is no probability of seeing anything
    # we do not give a "penalty", we return nan
    if np.sum(pdm) == 0:
        if PATH:
            PATH_OP={}
            PATH_OP["pN"] = -np.inf
            return PATH_OP
        elif dolist==0:
            return -np.inf
        elif dolist==1:
            return -np.inf, None, None
        elif dolist==2:
            return -np.inf, None, None, None
        elif dolist==5: #for compatibility with 2D likelihood calculation
            return -np.inf, None, None,[0.,0.,0.,0.]
    
    ############# Assesses total number of FRBs, P(N) #########
    # TODO: make the grid tell you the correct normalisation
    if Pn and (survey.TOBS is not None):
        if grid_type==1:
            observed=survey.NORM_REPS
            C = grid.Rc
            reps=True
        elif grid_type==2:
            observed=survey.NORM_SINGLES
            C = grid.Rc
            reps=True
        else:
            observed=survey.NORM_FRB
            C = 10**grid.state.FRBdemo.lC
            reps=False
        expected=CalculateIntegral(rates,survey,reps)
        expected *= C

        probN=Poisson_p(observed,expected)
        
        if probN==0:
            Nll = -PENALTY
        else:
            Nll = np.log10(probN)
        
        lllist["pN"]=Nll
        lllist["Nexpected"]=expected
        llsum += Nll
    else:
        lllist["Nexpected"]=-1
        lllist["pN"]=0
    
    if PATH:
        if not Pn:
            PATH_OP["pN"] = 1.
        else:
            PATH_OP["pN"] = probN
    
    ##### Checks to see if there are any FRBs to analyse #####
    # If there are no FRBs, cannot calculate p(z,DM) or p(SNR)
    # Hence, just return at this point. It's easiest!
    if len(nozlist) == 0:
        if PATH:
            return PATH_OP
        elif dolist==0:
            return llsum
        elif dolist==1:
            return llsum, None, None
        elif dolist==2:
            return llsum, None, None, None
        elif dolist==5: #for compatibility with 2D likelihood calculation
            return llsum, None, None,[0.,0.,0.,0.]
    
    # in theory, if we get to here, we should always have returned
    if pdmz:
        # pdm is probability summed over z
        if norm:
            global_norm=np.sum(pdm)
            log_global_norm=np.log10(global_norm)
            #pdm /= global_norm
        else:
            log_global_norm=0

        if grid.state.MW.sigmaDMG == 0.0 and grid.state.MW.sigmaHalo == 0.0:
            
            # Linear interpolation
            pvals=pdm[idms1]*dkdms1 + pdm[idms2]*dkdms2
        else:
            dm_weights, iweights = calc_DMG_weights(DMobs, survey.DMhalos[nozlist], survey.DMGs[nozlist], dmvals, grid.state.MW.sigmaDMG, 
                                                    grid.state.MW.sigmaHalo, grid.state.MW.logu)
            pvals = np.zeros(len(idms1))
            # For each FRB
            for i in range(len(idms1)):
                pvals[i]=np.sum(pdm[iweights[i]]*dm_weights[i])
        
        # sums over all FRBs for total likelihood
        lp = np.log10(pvals)-log_global_norm
        # individual FRB probabilities. Maybe add in the future. *maybe*!
        # llfrblist += lp
        lpdm = np.sum(lp)
        llsum += lpdm
    
        ### Assesses total number of FRBs ###
        # Linear interpolation between DMs
        #pvals=pdm[idms1]*dkdms1 + pdm[idms2]*dkdms2
    else:
        log_global_norm=0.
        global_norm=1.
        dm_weights, iweights = calc_DMG_weights(DMobs, survey.DMhalos[nozlist], survey.DMGs[nozlist], dmvals, grid.state.MW.sigmaDMG, 
                                                 grid.state.MW.sigmaHalo, grid.state.MW.logu)
        pvals = np.zeros(len(idms1))
        lpdm = -np.inf # should not be used here I think?
        # For each FRB
        for i in range(len(idms1)):
            pvals[i]=np.sum(pdm[iweights[i]]*dm_weights[i])
        lp = np.log10(pvals)-log_global_norm
    
    if PATH:
        PATH_OP["pdm"] = pvals/global_norm
    
    # sums over all FRBs for total likelihood
    # this should not be here. It ignores penalties for impossible FRBs
    #llsum=np.sum(np.log10(pvals))-log_global_norm*DMobs.size
    
    # initialise dicts to return detailed log-likelihood information
    longlist["pzDM"]={}
    longlist["pzDM"]["pdm"]=lp
    
    lllist["pzDM"]={} # pz,DM
    lllist["pzDM"]["pdm"]=lpdm
    
    ########################################################
    # calculates a p(z) distribution for each FRB, allowing other
    # distributions to be weighted by p(z).
    # ensures a normalised p(z) distribution for each FRB (shape: nz,nDM)
    noztau_in_noz=[]
    
    if grid.state.MW.sigmaDMG == 0.0 and grid.state.MW.sigmaHalo == 0.0:
        # here, each FRB only has two DM weightings (linear interolation)
        zidms1,zidms2,zdkdms1,zdkdms2 = grid.get_dm_coeffs(DMobs)
        tomult = rates[:,zidms1]*zdkdms1 + rates[:,zidms2]*zdkdms2
        # normalise to a p(z) distribution for each FRB
        tomult /= np.sum(tomult,axis=0)
    else:
        dm_weights, iweights = calc_DMG_weights(DMobs, survey.DMhalos[nozlist],
                                        survey.DMGs[nozlist], dmvals, grid.state.MW.sigmaDMG, 
                                         grid.state.MW.sigmaHalo, grid.state.MW.logu)
        # here, each FRB has many DM weightings
        tomult = np.zeros([grid.zvals.size,len(iweights)])
        # construct a p(z) distribution.
        for iFRB,indices in enumerate(iweights):
            # we construct a p(z) vector for each FRB
            indices = indices[0]
            tomult[:,iFRB] = np.sum(rates[:,indices] * dm_weights[iFRB],axis=1)
        # normalise to a p(z) distribution for each FRB
        tomult /= np.sum(tomult,axis=0)
    
    if PATH:
        PATH_OP["pzgdm"] = tomult # normalised p(z|DM) distribution
        
    
    ########### Calculation of p((Tau,w)) ##############
    if ptauw:
        # checks which have OK tau values - in general, this is a subset
        # ALSO: note that this only checks p(tau,iw | w)! It does NOT
        # evaluate p(w)!!! Which is a pretty key thing...
        noztaulist = []
        inoztaulist = []
        for i,iz in enumerate(nozlist):
            if iz in survey.OKTAU:
                noztaulist.append(iz) # for direct indexing of survey
                inoztaulist.append(i) # for getting a subset of zlist
        Wobs = survey.WIDTHs[noztaulist]
        Tauobs = survey.TAUs[noztaulist]
        Iwobs = survey.IWIDTHs[noztaulist]
        ztDMobs=survey.DMEGs[noztaulist]
        
        # gets indices of noztaulist within nozlist
        zt_tomult = tomult[:,inoztaulist]

        # This could all be precalculated within the survey.
        iws1,iws2,dkws1,dkws2 = survey.get_w_coeffs(Wobs) # total width in survey width bins
        itaus1,itaus2,dktaus1,dktaus2 = survey.get_internal_coeffs(Tauobs) # scattering time tau
        iis1,iis2,dkis1,dkis2 = survey.get_internal_coeffs(Iwobs) # intrinsic width
        
        # vectors below are [nz,NFRB] in length
        piws = survey.pws[:,iis1,iws1]*dkis1*dkws1 \
            + survey.pws[:,iis1,iws2]*dkis1*dkws2 \
            + survey.pws[:,iis2,iws1]*dkis2*dkws1 \
            + survey.pws[:,iis2,iws2]*dkis2*dkws2
        
        ptaus = survey.ptaus[:,itaus1,iws1]*dktaus1*dkws1\
            + survey.ptaus[:,itaus1,iws2]*dktaus1*dkws2 \
            + survey.ptaus[:,itaus2,iws1]*dktaus2*dkws1 \
            + survey.ptaus[:,itaus2,iws2]*dktaus2*dkws2
        
        # we now multiply by the z-dependencies
        ptaus *= zt_tomult
        piws *= zt_tomult
        
        # sum down the redshift axis to get sum p(tau,w|z)*p(z)
        ptaus = np.sum(ptaus,axis=0)
        piws = np.sum(piws,axis=0)
        
        bad1 = np.where(piws==0)
        bad2 = np.where(ptaus==0)
        piws[bad1] = 10**-PENALTY
        ptaus[bad2] = 10**-PENALTY
        pbars = 0.5*ptaus + 0.5*piws # take the mean of these two
        
        llptw = np.sum(np.log10(ptaus))
        llpiw = np.sum(np.log10(piws))
        
        # while we calculate llpiw, we don't add it to the sum
        # this is because w and tau are not independent!
        # p(iw|tau,w) = \delta(iw-(w**2 - tau**2)**0.5)
        # However, numerical differences will affect this
        # hence, we add half of eavh value here
        #llsum += 0.5*llpiw
        #llsum += 0.5*llptw
        llpbar = np.sum(np.log10(pbars))
        llsum += llpbar
        
        lllist["ptauw"]={}
        # appending total of each to log0-likelihood list
        lllist["ptauw"]["piw"]=llpiw
        lllist["ptauw"]["ptw"]=llptw
        lllist["ptauw"]["pbar"]=llpbar
        
        # appending individual FRB data to long long list
        longlist["ptauw"]={}
        longlist["ptauw"]["pbar"]=np.log10(pbars)
        longlist["ptauw"]["piw"]=np.log10(piws)
        longlist["ptauw"]["ptau"]=np.log10(ptaus)
        longlist["ptauw"]["w_indices"]=inoztaulist
    
    # this is updated version, and probably should overwrite the previous calculations
    if psnr:
        # We now evaluate p(snr) at every point in b,w,and z space
        # This is p(snr) = p(Eobs) dE / \int_Eth^inf p(E) dE
        # We then sum p(snr) over the three above dimensions,
        # normalising in each case.
        
        # calculate vector of grid thresholds
        Emax=10**grid.state.energy.lEmax
        Emin=10**grid.state.energy.lEmin
        gamma=grid.state.energy.gamma
        
        # Evaluate thresholds at the exact DMobs
        DMEGmeans = survey.DMs[nozlist] - np.median(survey.DMGs + survey.DMhalos)
        idmobs1,idmobs2,dkdmobs1,dkdmobs2 = grid.get_dm_coeffs(DMEGmeans)
        
        # Linear interpolation
        # gets thresholds as a function of the observed DM
        # These do not include 'b' yet. Dimensions are width, z, DM
        Eths = grid.thresholds[:,:,idmobs1]*dkdmobs1 + grid.thresholds[:,:,idmobs2]*dkdmobs2
                  
        # this has shape nz,nFRB - FRBs could come from any z-value
        nb = survey.beam_b.size
        nw,nz,nfrb = Eths.shape
        
        # array to hold p(z|DM) for each FRB
        zpsnr=np.zeros([nz,nfrb])
        # numpy flattens this to the order of [z0frb0,z0f1,z0f2,...,z1f0,...]
        # zpsnr = zpsnr.flatten()
        
        # determine if the weights have redshift dependence or not
        if grid.eff_weights.ndim ==2:
            zwidths = True
        else:
            zwidths = False
        
        # this variable keeps the normalisation of sums over p(b,w) as a function of z
        pbw_norm = 0
        
        if ptauw and not pwb:
            # hold array representing p(w)
            dpbws = np.zeros([nw,nz,nfrb])
        
        if pwb:
            psnrbws = np.zeros([nb,nw,nz*nfrb]) # holds psnr_gbw * p(b,w,) for each b,w bin
            psnr_gbws = np.zeros([nb,nw,nz*nfrb]) # holds psnr given b,w for each b,w bin
            pbws = np.zeros([nb,nw,nz*nfrb]) # holds p(bw given z,dm) for each b,w, bin
        
        for i,b in enumerate(survey.beam_b):
            #iterate over the grid of weights
            bEths=Eths/b #this is the only bit that depends on j, but OK also!
            #now wbEths is the same 2D grid
            # bEobs has dimensions Nwidths * Nz * NFRB
            
            bEobs=bEths*survey.Ss[nozlist] #should correctly multiply the last dimensions
            
            for j,w in enumerate(grid.eff_weights):
                # p(SNR | b,w,DM,z) is given by differential/cumulative
                # however, p(b,w|DM,z) is given by cumulative*w*Omegab / \sum_w,b cumulative*w*Omegab
                # hence, the factor of cumulative cancels when calculating p(SNR,w,b), which is what we do here
                # wait - p(b,w|DM,z) is calculated using cumulative at *threshold*, while
                # p(SNR) is calculated using cumulative at observed!
                differential = grid.array_diff_lf(bEobs[j,:,:],Emin,Emax,gamma) * bEths[j,:,:]
                cumulative = grid.array_cum_lf(bEths[j,:,:],Emin,Emax,gamma)
                
                if zwidths:
                    usew = np.repeat(w,nfrb).reshape([nz,nfrb]) # old
                else:
                    usew = w
                
                # this keeps track of the \sum_w,b cumulative*w*Omegab
                dpbw = survey.beam_o[i]*usew*cumulative
                pbw_norm += dpbw
                zpsnr += differential*survey.beam_o[i]*usew
                
                if ptauw and not pwb:
                    # record probability of this w summed over all beams for each FRB
                    dpbws[j,:,:] += dpbw
                if pwb:
                    # psnr given beam, width, z,dm
                    cumulative = cumulative.flatten() # first index is [0,0], next is [0,1]
                    differential = differential.flatten()
                    
                    OK = np.where(cumulative > 0)[0]
                    
                    if zwidths:
                        usew = usew.flatten()[OK]
                    
                    psnr_gbws[i,j,OK] = differential[OK]/cumulative[OK]
                    
                    # psnr given beam, width, z,dm
                    psnrbws[i,j,OK] = differential[OK]*survey.beam_o[i]*usew
                    
                    # total probability of that p(w,b)
                    pbws[i,j,OK] = survey.beam_o[i]*usew*cumulative[OK]
        
        # calculate p(w)
        if ptauw and not pwb:
            # we would like to calculate \int p(w|z) p(z) dz
            # we begin by calculating p(w|z), below, by normalising for each z
            # normalise over all w values for each z
            # Q: should we calculate p(w|b,z) then multiply by p(b,w)?
            dpbws /= np.sum(dpbws,axis=0)
            temp = dpbws[iws1,:,inoztaulist]
            # tomult is p(z) distribution
            temp *= tomult.T
            pws = np.sum(temp,axis=1) # sum in the linear domain - it's summing over p(z)
            bad = np.where(pws == 0.)[0]
            pws[bad] = 10**-PENALTY # prevents nans, but penalty is a bit arbitrary.
            llpws = np.sum(np.log10(pws))
            llsum += llpws
            
            # adds these to list of likelihood outputs
            lllist["ptauw"]["pws"]=llpws
            longlist["ptauw"]["pws"]=np.log10(pws)
        
        # calculates all metrics: (psnr|b,w,z,DM), p(b,w | z,DM), p(w|z,DM), p(b|z,dM), p(w|b,z,DM), p(b|w,z,DM)
        if pwb:
            # each of these is probability calculated at each particular value of z
            # to properly interpret, we should first calculate the probability within each z
            # and at the last, multiply by p(z)
            
            # we have previously go "tomult": which is calculated *only* for ptauw
            # this should be done for all cases, not just ptauw
            
            psnrbws = psnrbws.reshape([nb,nw,nz,nfrb]) # holds psnr_gbw * p(b,w,) for each b,w bin
            psnr_gbws = psnr_gbws.reshape([nb,nw,nz,nfrb]) # holds psnr_gbw * p(b,w,) for each b,w bin
            pbws = pbws.reshape([nb,nw,nz,nfrb]) # holds p(bw given z,dm) for each b,w, bin
            
            pw_norm = np.sum(pbws,axis=0) # sums along b axis, giving p(w)
            pb_norm = np.sum(pbws,axis=1) # sums along w axis, giving p(b)
            pwb_norm = np.sum(pw_norm,axis=0) # sums along w axis after b axis, giving pbw norm for all FRBs
            
            psnrbw = np.zeros([nz,nfrb])
            psnr_gbw = np.zeros([nz,nfrb])
            pbw = np.zeros([nz,nfrb])
            pw = np.zeros([nz,nfrb])
            pb = np.zeros([nz,nfrb])
            
            for i,b in enumerate(survey.beam_b):
                for j,w in enumerate(grid.eff_weights):
                    # multiplies by the width and beam weights for that FRB. These are pre-calculated in the survey
                    # each component below is a vector over nfrb
                    psnrbw += psnrbws[i,j,:,:]*bweights[:,i]*wweights[:,j] # multiply last axis
                    psnr_gbw += psnr_gbws[i,j,:,:]*bweights[:,i]*wweights[:,j] # multiply last axis
                    pbw += pbws[i,j,:,:]*bweights[:,i]*wweights[:,j] # multiply last axis for all z
            
            # normalises pbw by normalised sum over all b,w. This gives dual p(b,w) for each FRB
            # pwb_norm is 2D. pbw is 2D. Should work!
            pbw = pbw / pwb_norm
            psnrbw = psnrbw/pwb_norm
            
            # psnr_gbws needs no normalisation, provided weights in each dimension sum to unity. But we check here just to be sure
            # the division is along the last (FRB) axis
            psnr_gbw = psnr_gbw / (np.sum(bweights,axis=1) * np.sum(wweights,axis=1))
            psnrbw = psnrbw / (np.sum(bweights,axis=1) * np.sum(wweights,axis=1))
            
            
            # calculates p(w) values
            # then normalises probability over all pbw
            for j,w in enumerate(grid.eff_weights):
                pw[:,:] += pw_norm[j,:,:]*wweights[:,j]

            pw = pw/pwb_norm
            
            # calculates p(b) values.
            # then normalised probability over all pbw
            for i,b in enumerate(survey.beam_b):
                pb[:,:] += pb_norm[i,:,:]*bweights[:,i]
            
            pb = pb/pwb_norm
            
            # calculates p(b|w,z,dM), using p(b|w) p(w) = p(b,w)
            pb_gw = pbw / pw
            
            # calculates p(w|b,z,DM), using p(w|b) p(b) = p(b,w)
            pw_gb = pbw / pb
            
            # this is where we sum along the z-axis! (after multiplying by p(z) of course)
            
            pb = np.sum(pb*tomult,axis=0)
            pw = np.sum(pw*tomult,axis=0)
            pb_gw = np.sum(pb_gw*tomult,axis=0)
            pw_gb = np.sum(pw_gb*tomult,axis=0)
            pbw = np.sum(pbw*tomult,axis=0)
            psnr_gbw = np.sum(psnr_gbw*tomult,axis=0)
            
            if PATH:
                # store p(SNR,b,w(z) | DM)
                PATH_OP["psnrbwgzdm"] = psnrbw #tomult is returned separately
            
            psnrbw = np.sum(psnrbw*tomult,axis=0)
            
            # calcs p(width, beam)
            bad = np.where(pbw == 0.)
            pbw[bad] = 10**-PENALTY
            llpbw = np.sum(np.log10(pbw))
            #llsum += llpbw
            
            # cals psnr values
            bad = np.where(psnr_gbw == 0.)
            psnr_gbw[bad] = 10**-PENALTY
            llpsnr_gbw = np.sum(np.log10(psnr_gbw))
            
            # adds psnrbw values to the list
            bad = np.where(psnrbw == 0.)
            psnrbw[bad] = 10**-PENALTY
            llpsnrbw = np.log10(psnrbw)
            llsum += np.sum(llpsnrbw) # only count this if B is known. Won't be for all FRBs
            
            longlist["pbw"]={}
            longlist["pbw"]["pb"]=np.log10(pb)
            longlist["pbw"]["pw"]=np.log10(pw)
            longlist["pbw"]["pbgw"]=np.log10(pb_gw)
            longlist["pbw"]["pwgb"]=np.log10(pw_gb)
            longlist["pbw"]["pbw"]=np.log10(pbw)
            longlist["pbw"]["psnr_gbw"]=np.log10(psnr_gbw)
            longlist["pbw"]["psnrbw"]=np.log10(psnrbw)
            
            lllist["pbw"]={}
            lllist["pbw"]["pb"]=np.sum(np.log10(pb))
            lllist["pbw"]["pw"]=np.sum(np.log10(pw))
            lllist["pbw"]["pbgw"]=np.sum(np.log10(pb_gw))
            lllist["pbw"]["pwgb"]=np.sum(np.log10(pw_gb))
            lllist["pbw"]["pbw"]=np.sum(np.log10(pbw))
            lllist["pbw"]["psnr_gbw"]=np.sum(np.log10(psnr_gbw))
            lllist["pbw"]["psnrbw"]=np.sum(np.log10(psnrbw))
        
        
        # normalise by the beam and FRB width values
        #This ensures that regions with zero probability don't produce nans due to 0/0
        OK = np.where(pbw_norm.flatten() > 0.)
        zpsnr = zpsnr.flatten()
        zpsnr[OK] /= pbw_norm.flatten()[OK]
        zpsnr = zpsnr.reshape([nz,nfrb])
        
        # add simply psnr. Do this before normalisation over z - we want p(snr|z,DM), not p(snr|DM)
        if not pwb and PATH:
            PATH_OP["pzsnrdm"] = zpsnr*PATH_OP["pzgdm"]*PATH_OP["pdm"] # joint total probability
            PATH_OP["psnrdm"] = np.sum(PATH_OP["pzsnrdm"],axis=0) # p(snr and dm integrated over all z)
            PATH_OP["pzgsnrdm"] = np.copy(PATH_OP["pzsnrdm"])
            
            # protection against nans when a zero is encountered. NZ x NFRB
            OK = np.where(PATH_OP["psnrdm"] > 0.)[0]
            PATH_OP["pzgsnrdm"][:,OK] /= PATH_OP["psnrdm"][OK] #p(z) given snr and dm
            
            
        # perform the weighting over the redshift axis, i.e. to multiply by p(z|DM) and normalise \int p(z|DM) dz = 1
        # difference between rs and tomult is *only* that rs are NOT normalised by p(DM)
        fpsnr = np.sum(zpsnr*tomult,axis=0)
        
        # normalises for total probability of DM occurring in the first place.
        # We need to do this. This effectively cancels however the Emin-Emax factor.
        # sums down the z-axis
        
        # checks to ensure all frbs have a chance of being detected
        bad=np.array(np.where(fpsnr == 0.))
        
        # keeps individual FRB values
        fpsnr[bad] = 10**-PENALTY
        longlist["psnr"] = np.log10(fpsnr)
        longlist["psnr"][bad] = -PENALTY

        snrll = np.sum(longlist["psnr"])

        # add to likelihood list
        lllist["psnr"] = snrll
        
        if not pwb:
            # only do this if we are not already calculating psnr given p(w,b)
            llsum += snrll
        
    if grid_type==1 and pNreps:
        repll = 0
        allpReps=[]
        if len(survey.replist) != 0:
            for irep in survey.replist:
                pReps = grid.calc_exact_repeater_probability(Nreps=survey.frbs["NREP"][irep],DM=survey.DMs[irep],z=None)
                allpReps.append(float(pReps))
                if pReps == 0:
                    repll += -PENALTY
                else:
                    repll += np.log10(float(pReps))
        lllist["pReps"]=repll
        longlist["pReps"] = np.log10(np.array(allpReps))
        llsum += repll
        if PATH:
            PATH_OP["pReps"] = repll
    
    # if we're in PATH mode, do this first
    if PATH:
        # perform some calculations appropriate for PATH output.
        # What we want is p(z|snr,b,w,DM), p(snr,b,w|DM), and p(DM)
        # What we have is p(snr,b,w|z,DM), p(z|DM), and p(DM)
        # We begin noting that p(z,snr,b,w|DM) = p(z|snr,b,w,DM) * p(snr,b,w|DM) ... (1)
        # We calculate p(z,snr,b,w|DM) = p(snr,b,w|z,DM) * p(z|DM) ... (2)
        # in theory, we could calculate pwb without psnr. But we don't have this implemented
        if pwb and psnr:
            pzsnrbwgdm = PATH_OP["psnrbwgzdm"] * PATH_OP["pzgdm"] #dimensions: NZ x NFRB
            
            # and also p(snr,b,w|dm) = \int p(z,snr,b,w|DM) dz ....(3)
            psnrbwgdm = np.sum(pzsnrbwgdm,axis=0) # sums over z-axis. #dimensions: NFRB
            
            # hence, we find from (1) that p(z|snr,b,w,DM) = p(z,snr,b,w|DM) / p(snr,b,w|DM) ...(4)
            # dimensions: NZ x NFRB
            pzgsnrbwdm = np.copy(pzsnrbwgdm)
            # prevents against nans.
            OK = np.where(psnrbwgdm>0.)[0]
            pzgsnrbwdm[:,OK] /= psnrbwgdm[OK]
            
            # probability of snr, beam, width, and DM, summed over redshift
            psnrbwdm = psnrbwgdm * PATH_OP["pdm"]
        
            # add to dict
            PATH_OP["psnrbwdm"] = psnrbwdm
            PATH_OP["psnrbwgdm"] = psnrbwgdm
            PATH_OP["pzsnrbwgdm"] = pzsnrbwgdm
            PATH_OP["pzgsnrbwdm"] = pzgsnrbwdm
        
        # determine which set of parameters to base xrad and zgxrad
        # calculations on.
        if pwb:
            PATH_OP["pxrad"] = PATH_OP["psnrbwdm"]
            PATH_OP["pzgxrad"] = PATH_OP["pzgsnrbwdm"]
        elif psnr:
            PATH_OP["pxrad"] = PATH_OP["psnrdm"]
            PATH_OP["pzgxrad"] = PATH_OP["pzgsnrdm"]
        elif pdmz:
            PATH_OP["pxrad"] = PATH_OP["pdm"]
            PATH_OP["pzgxrad"] = PATH_OP["pzgdm"]
        
        # checks which are OK here
        OK = np.where(PATH_OP["pxrad"] > 1.1*10**-PENALTY)[0]
        BAD = np.where(PATH_OP["pxrad"] <= 1.1*10**-PENALTY)[0]
        for entry in BAD:
            PATH_OP["BAD"].append(nozlist[entry])
        PATH_OP["OK"] = OK # list of FRBs that are possible
        NZ,NFRB = PATH_OP["pzgxrad"].shape
        
        return PATH_OP
    
    # determines which list of things to return
    if dolist==0:
        return llsum
    elif dolist==1:
        return llsum,lllist
    elif dolist==2:
        return llsum,lllist,longlist
    

def calc_likelihoods_2D(grid,survey,doplot=False,norm=True,pdmz=True,psnr=True,printit=False,
                Pn=False,pNreps=True,ptauw=False,pwb=False,dolist=0,verbose=False,grid_type=0):
    """ Calculates 2D likelihoods using observed DM,z values
    
    grid: the grid object calculated from survey
    
    survey: survey object containing the observed z,DM values
    
    doplot: will generate a plot of z,DM values
    
    psnr:
        True: calculate probability of observing each FRB at the observed SNR
        False: do not calculate this

    Pn:
        True: calculate probability of observing N FRBs
        False: do not calculate this

    pNreps:
        True: calculate probability that each repeater detects the given number of bursts
        False: do not calculate this
    
    ptauw:
        True: calculate probability of intrinsic width and scattering *given* total width
        False: do not calculate this
    
    pwb:
        True: calculate probability of specific width and beam values, and psnr | bw
        False: do not calculate this; simply sum psnr over all possible p(b,w)
    
    dolist:
        0: returns total log10 likelihood llsum only [float]
        1: also returns a dict of individual statistical contributions to log-likelihood
        2: also returns the above for every FRB individually
        Structure of llsum and longlist:
            ["pzDM"]["pDM"]
            ["pN"]
            ["Nexpected"] (only for 
            ["ptauw"]
                ["pbar"]
                ["piw"]
                ["ptau"]
                ["w_indices"]
            ["pbw"]
                ["pb"]
                ["pw"]
                ["pbgw"]
                ["pwgb"]
                ["pbw"]
                ["psnr_gbw"]
                ["psnrbw"]
            lllist: <Nfrbs>
            longlist [list of lists]:
                Pn: float
                zDM: PzDM
                zDM extras: P(z) P(DM), P(DM|z), P(z|DM)
                ptauw: p(tau|wtot), p(wtot), p(snr|wtot)
                psnr: p_snr (over all beams/widths)
                pwb: p(snr|b,w,z,dm), p(snr,b,w|z,DM), p(b|zDM), p(w|zDM), p(b|w,zDM), p(w|b,zDM), p(wb|zDM)
        else: returns nothing (actually quite useful behaviour!)
    
    norm:
        True: calculates p(z,DM | FRB detected)
        False: calculates p(detecting an FRB with z,DM). Meaningless unless
            some sensible normalisation has already been applied to the grid.
    
    grid_type:
        0: normal zdm grid
        1: assumes the grid passed is a repeat_grid.zdm_repeat_grid object and calculates likelihood for repeaters
        2: assumes the grid passed is a repeat_grid.zdm_repeat_grid object and calculates likelihood for single bursts
    """

    ######## Calculates p(DM,z | FRB) ########
    # i.e. the probability of a given z,DM assuming
    # an FRB has been observed. The normalisation
    # below is proportional to the total rate (ish)
    
    if ptauw:
        if not survey.backproject:
            print("WARNING: cannot calculate ptauw for this survey, please initialised backproject")
    
    # Determine which array to perform operations on and initialise
    if grid_type == 1:
        rates = grid.get_exact_reps() 
        if survey.zreps is not None:
            DMobs=survey.DMEGs[survey.zreps]
            Zobs=survey.Zs[survey.zreps]
            zlist=survey.zreps
            bweights = survey.frb_zbweights_reps
            wweights = survey.frb_zwweights_reps
        else:
            raise ValueError("No localised singles in this survey, cannot calculate 2D likelihoods")
    elif grid_type == 2: 
        rates = grid.get_exact_singles() 
        if survey.zsingles is not None:
            DMobs=survey.DMEGs[survey.zsingles]
            Zobs=survey.Zs[survey.zsingles]
            zlist=survey.zsingles
            bweights = survey.frb_zbweights_singles
            wweights = survey.frb_zwweights_singles
        else:
            raise ValueError("No localised repeaters in this survey, cannot calculate 2D likelihoods")
    else: 
        rates=grid.get_rates() 
        if survey.zlist is not None:
            DMobs=survey.DMEGs[survey.zlist]
            Zobs=survey.Zs[survey.zlist]
            zlist=survey.zlist
            bweights = survey.frb_zbweights
            wweights = survey.frb_zwweights
        else:
            raise ValueError("No localised FRBs in this survey, cannot calculate 2D likelihoods")
    
    zvals=grid.zvals
    dmvals=grid.dmvals

    llsum=0
    lllist=[]

    longlist=np.zeros(len(zlist))

    llpzgdm = 0
    llpdmgz = 0
    llpdm = 0
    llpz = 0
    dolist5_return = [llpzgdm,llpdm,llpdmgz,llpz]

    # If there are no FRBs, cannot calculate p(z,DM) or p(SNR)
    if len(zlist) == 0:
        pdmz = False
        psnr = False
    
    # get coefficients. Pewrhaps these should be calculated by the survey? (speedup!)
    idms1,idms2,dkdms1,dkdms2 = grid.get_dm_coeffs(DMobs)
    izs1,izs2,dkzs1,dkzs2 = grid.get_z_coeffs(Zobs)
    
    if pdmz:
        # normalise to total probability of 1
        if norm:
            norm=np.sum(rates) # gets multiplied by event size later
        else:
            norm=1.
        
        # in the grid, each z and dm value represents the centre of a bin, with p(z,DM)
        # giving the probability of finding the FRB in the range z +- dz/2, dm +- dm/2.
        # threshold for when we shift from lower to upper is if z < zcentral,
        # weight slowly shifts from lower to upper bin
        
        ############## Calculate probability p(z,DM) ################
        if grid.state.MW.sigmaDMG == 0.0 and grid.state.MW.sigmaHalo == 0.0:
            baddm = DMobs <= 0.
            if np.any(baddm):
                # uses lowest DM bin available, then gives huge penalty
                idms1[baddm] = 0
                idms2[baddm] = 1
                dkdms1[baddm] = 1.
                dkdms2[baddm] = 0.
                flg_baddm = True
            else:
                flg_baddm = False
                
            # Linear interpolation
            pvals = rates[izs1,idms1]*dkdms1*dkzs1
            pvals += rates[izs2,idms1]*dkdms1*dkzs2
            pvals += rates[izs1,idms2]*dkdms2*dkzs1
            pvals += rates[izs2,idms2]*dkdms2*dkzs2
        else:
            flg_baddm = False #cannot have bad DM due to smearing of DM
            dm_weights, iweights = calc_DMG_weights(DMobs, survey.DMhalos[zlist], survey.DMGs[zlist], dmvals, grid.state.MW.sigmaDMG, 
                                                    grid.state.MW.sigmaHalo, grid.state.MW.logu)
            pvals = np.zeros(len(izs1))
            for i in range(len(izs1)):
                pvals[i] = np.sum(rates[izs1[i],iweights[i]] * dm_weights[i] * dkzs1[i] 
                                + rates[izs2[i],iweights[i]] * dm_weights[i] * dkzs2[i])
        
        bad = pvals <= 0.
        flg_bad = False
        if np.any(bad):
            # This avoids a divide by 0 but we are in a NAN regime
            pvals[bad] = 10**-PENALTY # small but not infinitely so
            flg_bad = True
        
        if flg_baddm:
            pvals[baddm] = 10**-PENALTY
        
        # holds individual FRB data
        longlist+=np.log10(pvals)-np.log10(norm)
        
        llsum=np.sum(np.log10(pvals))
        
        # should have caught the bad FRBs, with a penalty per FRB
        #if flg_bad:
        #    llsum = -PENALTY # in log-space
        # 
        llsum -= np.log10(norm)*Zobs.size # once per event
        lllist=[llsum]
        
        #### calculates zdm components p(DM),p(z|DM),p(z),p(DM|z)
        # does this by using previous results for p(z,DM) and
        # calculating p(DM) and p(z)
        if dolist==5:
            # calculates p(dm)
            pdmvals = np.sum(rates[:,idms1],axis=0)*dkdms1
            pdmvals += np.sum(rates[:,idms2],axis=0)*dkdms2
            
            # implicit calculation of p(z|DM) from p(z,DM)/p(DM)
            #neither on the RHS is normalised so this is OK!
            pzgdmvals = pvals/pdmvals
            
            #calculates p(z)
            pzvals = np.sum(rates[izs1,:],axis=1)*dkzs1
            pzvals += np.sum(rates[izs2,:],axis=1)*dkzs2
            
            # implicit calculation of p(z|DM) from p(z,DM)/p(DM)
            pdmgzvals = pvals/pzvals
            
            for array in pdmvals,pzgdmvals,pzvals,pdmgzvals:
                bad=np.array(np.where(array <= 0.))
                if bad.size > 0:
                    array[bad]=1e-20 # hopefully small but not infinitely so
            
            # logspace and normalisation
            llpzgdm += np.sum(np.log10(pzgdmvals))
            llpdmgz += np.sum(np.log10(pdmgzvals))
            llpdm += np.sum(np.log10(pdmvals)) - np.log10(norm)*Zobs.size
            llpz += np.sum(np.log10(pzvals)) - np.log10(norm)*Zobs.size
            dolist5_return = [llpzgdm,llpdm,llpdmgz,llpz]
        
    else:
        dm_weights, iweights = calc_DMG_weights(DMobs, survey.DMhalos[zlist], survey.DMGs[zlist], dmvals, grid.state.MW.sigmaDMG, 
                                                grid.state.MW.sigmaHalo, grid.state.MW.logu)
        pvals = np.zeros(len(izs1))
        for i in range(len(izs1)):
            pvals[i] = np.sum(rates[izs1[i],iweights[i]] * dm_weights[i] * dkzs1[i] 
                              + rates[izs2[i],iweights[i]] * dm_weights[i] * dkzs2[i])
    
    bad = (pvals <= 0.)
    flg_bad = False
    if np.any(bad):
        # This avoids a divide by 0 but we are in a NAN regime
        pvals[bad]=1e-50 # hopefully small but not infinitely so
        flg_bad = True
    
    # initialise dicts to return detailed log-likelihood information
    longlist={}
    lllist={}
    
    # holds individual FRB data
    # records p(z,DM) for each FRB. Analagous to lllist, but for each FRB
    longlist["pzDM"]={}
    longlist["pzDM"]["pzDM"]=np.log10(pvals/norm)
    
    # llsum is the total log-likelihood for the entire set
    llsum=np.sum(np.log10(pvals))
    if flg_bad:
        llsum = -1e10
    llsum -= np.log10(norm)*Zobs.size # once per event
    
    # creates a list of all z,DM results
    lllist["pzDM"]={} # pz,DM
    lllist["pzDM"]["pzDM"]=llsum
    
    #### calculates zdm components p(DM),p(z|DM),p(z),p(DM|z)
    # does this by using previous results for p(z,DM) and
    # calculating p(DM) and p(z)
    if dolist > 0:
        # calculates p(dm)
        pdmvals = np.sum(rates[:,idms1],axis=0)*dkdms1
        pdmvals += np.sum(rates[:,idms2],axis=0)*dkdms2
        
        # implicit calculation of p(z|DM) from p(z,DM)/p(DM)
        #neither on the RHS is normalised so this is OK!
        pzgdmvals = pvals/pdmvals
        
        #calculates p(z)
        pzvals = np.sum(rates[izs1,:],axis=1)*dkzs1
        pzvals += np.sum(rates[izs2,:],axis=1)*dkzs2
        
        # implicit calculation of p(z|DM) from p(z,DM)/p(DM)
        pdmgzvals = pvals/pzvals
        
        for array in pdmvals,pzgdmvals,pzvals,pdmgzvals:
            bad=np.array(np.where(array <= 0.))
            if bad.size > 0:
                array[bad]=1e-20 # hopefully small but not infinitely so
        
        llnorm = np.log10(norm)
        
        # logspace and normalisation
        llpzgdm = np.sum(np.log10(pzgdmvals))
        llpdmgz = np.sum(np.log10(pdmgzvals))
        llpdm = np.sum(np.log10(pdmvals)) - llnorm*Zobs.size
        llpz = np.sum(np.log10(pzvals)) - llnorm*Zobs.size
        
        # adds survey totals to log-likelihood list
        lllist["pzDM"]["pzgdm"] = llpzgdm
        lllist["pzDM"]["pdmgz"] = llpdmgz
        lllist["pzDM"]["pdm"] = llpdm
        lllist["pzDM"]["pz"] = llpz
        
        # adds individual FRB data to long list
        longlist["pzDM"]["pzgdm"] = np.log10(pzgdmvals)
        longlist["pzDM"]["pdmgz"] = np.log10(pdmgzvals)
        longlist["pzDM"]["pdm"] = np.log10(pdmvals) - llnorm
        longlist["pzDM"]["pz"] = np.log10(pzvals) - llnorm
    
    
    ############### Calculate p(N) ###############3
    if Pn and (survey.TOBS is not None):
        if grid_type == 1:
            observed=survey.NORM_REPS
            C = grid.Rc
            reps=True
        elif grid_type == 2:
            observed=survey.NORM_SINGLES
            C = grid.Rc
            reps=True
        else:
            observed=survey.NORM_FRB
            C = 10**grid.state.FRBdemo.lC
            reps=False
        expected=CalculateIntegral(rates,survey,reps)
        expected *= C
        
        Pn=Poisson_p(observed,expected)
        if Pn==0:
            Pll=-1e10
        else:
            Pll=np.log10(Pn)
        lllist["pN"]=Pll
        lllist["Nexpected"]=expected
        if verbose:
            print(f'Pll term = {Pll}')
        llsum += Pll
    else:
        # dummy values
        lllist["Nexpected"]=-1
        lllist["pN"]=0
    
    ################ Calculates p(tau,w| total width) ###############
    if ptauw:
        if not survey.backproject:
            raise ValueError("Cannot estimate p(tau,w) without survey.backproject being True!")
        
        # checks which have OK tau values - in general, this is a subset
        # ALSO: note that this only checks p(tau,iw | w)! It does NOT
        # evaluate p(w)!!! Which is a pretty key thing...
        ztaulist = []
        iztaulist = []
        for i,iz in enumerate(zlist):
            if iz in survey.OKTAU:
                ztaulist.append(iz) # for direct indexing of survey
                iztaulist.append(i) # for getting a subset of zlist
        Wobs = survey.WIDTHs[ztaulist]
        Tauobs = survey.TAUs[ztaulist]
        Iwobs = survey.IWIDTHs[ztaulist]
        ztDMobs=survey.DMEGs[ztaulist]
        ztZobs=survey.Zs[ztaulist]
        
        # This could all be precalculated within the survey.
        iws1,iws2,dkws1,dkws2 = survey.get_w_coeffs(Wobs) # total width in survey width bins
        itaus1,itaus2,dktaus1,dktaus2 = survey.get_internal_coeffs(Tauobs) # scattering time tau
        iis1,iis2,dkis1,dkis2 = survey.get_internal_coeffs(Iwobs) # intrinsic width
        
        #ztidms1,ztidms2,ztdkdms1,ztdkdms2 = grid.get_dm_coeffs(ztDMobs)
        ztizs1,ztizs2,ztdkzs1,ztdkzs2 = grid.get_z_coeffs(ztZobs)
        
        piws = survey.pws[ztizs1,iis1,iws1]*ztdkzs1*dkis1*dkws1 \
            + survey.pws[ztizs1,iis1,iws2]*ztdkzs1*dkis1*dkws2 \
            + survey.pws[ztizs1,iis2,iws1]*ztdkzs1*dkis2*dkws1 \
            + survey.pws[ztizs1,iis2,iws2]*ztdkzs1*dkis2*dkws2 \
            + survey.pws[ztizs2,iis1,iws1]*ztdkzs2*dkis1*dkws1 \
            + survey.pws[ztizs2,iis1,iws2]*ztdkzs2*dkis1*dkws2 \
            + survey.pws[ztizs2,iis2,iws1]*ztdkzs2*dkis2*dkws1 \
            + survey.pws[ztizs2,iis2,iws2]*ztdkzs2*dkis2*dkws2
        
        ptaus = survey.ptaus[ztizs1,itaus1,iws1]*ztdkzs1*dktaus1*dkws1 \
            + survey.ptaus[ztizs1,itaus1,iws2]*ztdkzs1*dktaus1*dkws2 \
            + survey.ptaus[ztizs1,itaus2,iws1]*ztdkzs1*dktaus2*dkws1 \
            + survey.ptaus[ztizs1,itaus2,iws2]*ztdkzs1*dktaus2*dkws2 \
            + survey.ptaus[ztizs2,itaus1,iws1]*ztdkzs2*dktaus1*dkws1 \
            + survey.ptaus[ztizs2,itaus1,iws2]*ztdkzs2*dktaus1*dkws2 \
            + survey.ptaus[ztizs2,itaus2,iws1]*ztdkzs2*dktaus2*dkws1 \
            + survey.ptaus[ztizs2,itaus2,iws2]*ztdkzs2*dktaus2*dkws2
        
        # safegaudr zero probabilities
        bad1 = np.where(piws==0)[0]
        bad2 = np.where(ptaus==0)[0]
        piws[bad1] = 1e-10
        ptaus[bad2] = 1e-10
        pbars = 0.5*piws + 0.5*ptaus
        
        llpbar = np.sum(np.log10(pbars))
        llpiw = np.sum(np.log10(piws))
        llptw = np.sum(np.log10(ptaus))
        # while we calculate llpiw, we don't add it to the sum
        # this is because w and tau are not independent!
        
        llsum += llpbar # now summing in linear space
        
        lllist["ptauw"]={}
        # appending total of each to log0-likelihood list
        lllist["ptauw"]["piw"]=llpiw
        lllist["ptauw"]["ptw"]=llptw
        lllist["ptauw"]["pbar"]=llpbar
        
        # appending individual FRB data to long long list
        longlist["ptauw"]={}
        longlist["ptauw"]["pbar"]=np.log10(pbars)
        longlist["ptauw"]["piw"]=np.log10(piws)
        longlist["ptauw"]["ptau"]=np.log10(ptaus)
        longlist["ptauw"]["w_indices"]=iztaulist
        
    
    ############ Calculates p(s | z,DM) #############
    # i.e. the probability of observing an FRB
    # with energy E given redshift and DM
    # this calculation ignores beam values
    # this is the derivative of the cumulative distribution
    # function from Eth to Emax
    # this does NOT account for the probability of
    # observing something at a relative sensitivty of b, i.e. assumes you do NOT know localisation in your beam...
    # to do that, one would calculate this for the exact value of b for that event. The detection
    # probability has already been integrated over the full beam pattern, so it would be trivial to
    # calculate this in one go. Or in other words, one could simple add in survey.Bs, representing
    # the local sensitivity to the event [keeping in mind that Eths has already been calculated
    # taking into account the burst width and DM, albeit for a mean FRB]
    # Note this would be even simpler than the procedure described here - we just
    # use b! Huzzah! (for the beam)
    # IF:
    # - we want to make FRB width analogous to beam, THEN
    # - we need an analogous 'beam' (i.e. width) distribution to integrate over,
    #     which gives the normalisation
    
    if psnr:
        # NOTE: to break this into a p(SNR|b) p(b) term, we first take
        # the relative likelihood of the threshold b value compare
        # to the entire lot, and then we calculate the local
        # psnr for that beam only. But this requires a much more
        # refined view of 'b', rather than the crude standard 
        # parameterisation

        # calculate vector of grid thresholds
        Emax=10**grid.state.energy.lEmax
        Emin=10**grid.state.energy.lEmin
        gamma=grid.state.energy.gamma

        # Evaluate thresholds at the exact DMobs
        # The thresholds have already been calculated at mean values
        # of the below quantities. Hence, we use the DM relative to
        # those means, not the actual DMEG for that FRB
        DMEGmeans = survey.DMs[zlist] - np.median(survey.DMGs + survey.DMhalos)
        idmobs1,idmobs2,dkdmobs1,dkdmobs2 = grid.get_dm_coeffs(DMEGmeans)
        
        # Linear interpolation
        Eths = grid.thresholds[:,izs1,idmobs1]*dkdmobs1*dkzs1
        Eths += grid.thresholds[:,izs2,idmobs1]*dkdmobs1*dkzs2
        Eths += grid.thresholds[:,izs1,idmobs2]*dkdmobs2*dkzs1
        Eths += grid.thresholds[:,izs2,idmobs2]*dkdmobs2*dkzs2
        
        FtoE = grid.FtoE[izs1]*dkzs1
        FtoE += grid.FtoE[izs2]*dkzs2
        
        # now do this in one go
        # We integrate p(snr|b,w) p(b,w) db dw.
        # Eths.shape[i] is the number of FRBs: length of izs1
        # this has shape nz,nFRB - FRBs could come from any z-value
        # Note: given that this includes p(b,w), we can use this loop
        # to simultaneously calculate p(b,w)
        nb = survey.beam_b.size
        nw,nfrb = Eths.shape
        psnr=np.zeros([nfrb])
        
        if grid.eff_weights.ndim ==2:
            zwidths = True
            usews = np.zeros([nfrb])
        else:
            zwidths = False
        
        # initialised to hold w-b normalisations
        pbw_norm = 0.
        
        if ptauw and not pwb:
            # hold array representing p(w) and p(b)
            dpbws = np.zeros([nw,nfrb]) # holds pw over the width only, i.e. summing over the beam
            
        if pwb:
            psnrbws = np.zeros([nb,nw,nfrb]) # holds psnr_gbw * p(b,w,) for each b,w bin
            psnr_gbws = np.zeros([nb,nw,nfrb]) # holds psnr_gbw * p(b,w,) for each b,w bin
            pbws = np.zeros([nb,nw,nfrb]) # holds p(bw given z,dm) for each b,w, bin
            
        for i,b in enumerate(survey.beam_b):
            bEths=Eths/b # array of shape NFRB, 1/b
            bEobs=bEths*survey.Ss[zlist]
            
            for j,w in enumerate(grid.eff_weights):
                # probability of observing an FRB at this z,DM with given b,w at this particular snr dsnr
                temp=grid.array_diff_lf(bEobs[j,:],Emin,Emax,gamma) # * FtoE #one dim in beamshape, one dim in FRB
                differential = temp.T*bEths[j,:] #multiplies by beam factors and weight
                
                # probability of observing an FRB at this z,DM with given b,w at *any* snr
                cumulative=grid.array_cum_lf(bEths[j,:],Emin,Emax,gamma).T # * FtoE #one dim in beamshape, one dim in FRB
                #multiplies by beam factors and weight
                
                
                if zwidths:
                    # a function of redshift
                    usew = w[izs1]*dkzs1 + w[izs2]*dkzs2
                    usews += usew
                    usew = usew
                else:
                    usew = w # just a scalar quantity
                
                # the product here is p(SNR|DM,z) = p(SNR|b,w,DM,z) * p(b,w|DM,z)
                # p(SNR|b,w,DM,z) = differential/cumulative
                # p(b,w|DM,z) = survey.beam_o[i]*usew * cumulative / sum(survey.beam_o[i]*usew * cumulative)
                # hence, the "cumulative" part cancels
                
                # this value normalises the pbw_gdmz value
                dpbw = survey.beam_o[i]*usew*cumulative
                
                if ptauw and not pwb:
                    # record probability of this w summed over all beams for each FRB
                    dpbws[i,j,:] += dpbw
                
                pbw_norm += dpbw
                
                # this is the psnr_gbw * pbw_gdmz contribution for this particular b,w. The "cumulative" value cancels
                psnr += differential*survey.beam_o[i]*usew
                
                ###### Breaks p(snr,b,w) into three components, and saves them #####
                # this allows computations of psnr given b and w values, collapsing these over the dimensions of b and w
                
                if pwb:
                    # psnr given beam, width, z,dm
                    OK = np.where(cumulative > 0)[0]
                    if zwidths:
                        usew = usew[OK]
                    
                    psnr_gbws[i,j,OK] = differential[OK]/cumulative[OK]
                    
                    # psnr given beam, width, z,dm. if differential is OK, cool!
                    psnrbws[i,j,OK] = differential[OK]*survey.beam_o[i]*usew
                    
                    # total probability of that p(w,b)
                    pbws[i,j,OK] = survey.beam_o[i]*usew*cumulative[OK]
        
        # calculate p(w)
        # Note that iws1 and iws2 is only defined for ztaulist
        # this leaves info on the table for FRBs with no tau but known total width
        if ptauw and not pwb:
            # normalise over all w values
            dpbws /= np.sum(dpbws,axis=0)
            # calculate pws
            pws = dpbws[iws1,iztaulist]*dkws1 + dpbws[iws2,iztaulist]*dkws2
            bad = np.where(pws == 0.)[0]
            pws[bad] = 1.e-10 # prevents nans, but 
            
            llpws = np.sum(np.log10(pws))
            llsum += llpws
            
            # adds these to list of likelihood outputs
            lllist["ptauw"]["pws"]=llpws
            longlist["ptauw"]["pws"]=np.log10(pws)
        
        # calculates all metrics: (psnr|b,w,z,DM), p(b,w | z,DM), p(w|z,DM), p(b|z,dM), p(w|b,z,DM), p(b|w,z,DM)
        if pwb:
            pw_norm = np.sum(pbws,axis=0) # sums along b axis, giving p(w)
            pb_norm = np.sum(pbws,axis=1) # sums along w axis, giving p(b)
            pwb_norm = np.sum(pw_norm,axis=0) # sums along w axis after b axis, giving pbw norm for all FRBs
            
            psnrbw = np.zeros([nfrb])
            psnr_gbw = np.zeros([nfrb])
            pbw = np.zeros([nfrb])
            pw = np.zeros([nfrb])
            pb = np.zeros([nfrb])
            
            for i,b in enumerate(survey.beam_b):
                for j,w in enumerate(grid.eff_weights):
                    # multiplies by the width and beam weights for that FRB. These are pre-calculated in the survey
                    # each component below is a vector over nfrb
                    
                    psnrbw += psnrbws[i,j,:]*bweights[:,i]*wweights[:,j]
                    psnr_gbw += psnr_gbws[i,j,:] *bweights[:,i]*wweights[:,j]
                    pbw += pbws[i,j,:]*bweights[:,i]*wweights[:,j]
                    
            
            # normalises pbw by normalised sum over all b,w. This gives dual p(b,w) for each FRB
            pbw = pbw / pwb_norm
            psnrbw = psnrbw / pwb_norm
            
            # psnr_gbws needs no normalisation, provided weights in each dimension sum to unity. But we check here just to be sure
            psnr_gbw = psnr_gbw / (np.sum(bweights,axis=1) * np.sum(wweights,axis=1))
            psnrbw = psnrbw / (np.sum(bweights,axis=1) * np.sum(wweights,axis=1))
            
            # calculates p(w) values
            # then normalises probability over all pbw
            for j,w in enumerate(grid.eff_weights):
                pw[:] += pw_norm[j,:]*wweights[:,j]
            pw = pw/pwb_norm
            
            # calculates p(b) values.
            # then normalised probability over all pbw
            for i,b in enumerate(survey.beam_b):
                pb[:] += pb_norm[i,:]*bweights[:,i]
            pb = pb/pwb_norm
            
            # calculates p(b|w,z,dM), using p(b|w) p(w) = p(b,w)
            pb_gw = pbw / pw
            
            # calculates p(w|b,z,DM), using p(w|b) p(b) = p(b,w)
            pw_gb = pbw / pb
            
            # adds p(widht, beam) to the list
            bad = np.where(pbw == 0.)
            pbw[bad] = 1.e-10
            llpbw = np.sum(np.log10(pbw))
            #llsum += llpbw
            
            # adds psnr values to the list
            bad = np.where(psnr_gbw == 0.)
            psnr_gbw[bad] = 1.e-10
            llpsnr_gbw = np.sum(np.log10(psnr_gbw))
            #llsum += llpsnr_gbw
            
            # add this, since it is more accurate than the components
            llpsnrbw = np.sum(np.log10(psnrbw))
            llsum += llpsnrbw
            
            longlist["pbw"]={}
            longlist["pbw"]["pb"]=np.log10(pb)
            longlist["pbw"]["pw"]=np.log10(pw)
            longlist["pbw"]["pbgw"]=np.log10(pb_gw)
            longlist["pbw"]["pwgb"]=np.log10(pw_gb)
            longlist["pbw"]["pbw"]=np.log10(pbw)
            longlist["pbw"]["psnr_gbw"]=np.log10(psnr_gbw)
            longlist["pbw"]["psnrbw"]=np.log10(psnrbw)
            
            lllist["pbw"]={}
            lllist["pbw"]["pb"]=np.sum(np.log10(pb))
            lllist["pbw"]["pw"]=np.sum(np.log10(pw))
            lllist["pbw"]["pbgw"]=np.sum(np.log10(pb_gw))
            lllist["pbw"]["pwgb"]=np.sum(np.log10(pw_gb))
            lllist["pbw"]["pbw"]=np.sum(np.log10(pbw))
            lllist["pbw"]["psnr_gbw"]=np.sum(np.log10(psnr_gbw))
            lllist["pbw"]["psnrbw"]=np.sum(np.log10(psnrbw))
            
        OK = np.where(pbw_norm > 0.)[0]
        psnr[OK] /= pbw_norm[OK]
        
        # checks to ensure all frbs have a chance of being detected
        bad=np.array(np.where(psnr == 0.))
        # if bad.size > 0:
        #     snrll = -1e10 # none of this is possible! [somehow...]
        # else:
        #     snrll = np.sum(np.log10(psnr))
        
        psnr[bad] = 10**-PENALTY
        longlist["psnr"] = np.log10(psnr)
        longlist["psnr"][bad] = -PENALTY

        snrll = np.sum(longlist["psnr"])
        
        # add to likelihood list
        lllist["psnr"] = snrll
        
        if not pwb:
            # only do this if we are not already calculating psnr given p(w,b)
            llsum += snrll
    
    if grid_type==1 and pNreps:
        repll = 0
        allpReps=[]
        if len(survey.replist) != 0:
            for irep in survey.replist:
                pReps = grid.calc_exact_repeater_probability(Nreps=survey.frbs["NREP"][irep],DM=survey.DMs[irep],z=survey.Zs[irep])
                allpReps.append(float(pReps))
                repll += np.log10(float(pReps))
        lllist["pReps"]=repll
        llsum += repll
        longlist["pReps"] = np.log10(np.array(allpReps))
    
    if verbose:
        print(f"rates={np.sum(rates):0.5f}," \
            f"nterm={-np.log10(norm)*Zobs.size:0.2f}," \
            f"pvterm={np.sum(np.log10(pvals)):0.2f}," \
            f"wzterm={np.sum(np.log10(psnr)):0.2f}," \
            f"comb={np.sum(np.log10(psnr*pvals)):0.2f}")
    
    # determines which list of things to return
    if dolist==0:
        return llsum
    elif dolist==1:
        return llsum,lllist
    elif dolist==2:
        return llsum,lllist,longlist

def calc_DMG_weights(DMEGs, DMhalos, DM_ISMs, dmvals, sigma_ISM=0.5, sigma_halo_abs=15.0, log=False):
    """
    Given an uncertainty on the DMG value, calculate the weights of DM values to integrate over

    Inputs:
        DMEGs       =   Extragalactic DMs
        DMhalo      =   Assumed constant (average) DMhalo
        DM_ISMs     =   Array of each DM_ISM value
        dmvals      =   Vector of DM values used
        sigma_ISM   =   Fractional uncertainty in DMG values
        sigma_halo  =   Uncertainty in DMhalo value (in pc/cm3)

    Returns:
        weights     =   Relative weights for each of the DM grid points
        iweights    =   Indices of the corresponding weights
    """
    weights = []
    iweights = []

    # Loop through the DMG of each FRB in the survey and determine the weights
    for i,DM_ISM in enumerate(DM_ISMs):
        # Determine lower and upper DM values used
        # From 0 to DM_total
        DM_total = DMEGs[i] + DM_ISM + DMhalos[i]

        idxs = np.where(dmvals < DM_total)

        # Get weights
        DMGvals = DM_total - dmvals[idxs] # Descending order because dmvals are ascending order
        ddm = dmvals[1] - dmvals[0]

        # Get absolute uncertainty in DM_ISM
        sigma_ISM_abs = DM_ISM * sigma_ISM

        # pISM
        if sigma_ISM_abs == 0.0:
            pISM = None
        elif log:
            pISM = st.lognorm.pdf(DMGvals, scale=DM_ISM, s=sigma_ISM) * ddm
        else:
            pISM = st.norm.pdf(DMGvals, loc=DM_ISM, scale=sigma_ISM_abs) * ddm
    
        # pHalo
        if sigma_halo_abs == 0.0:
            pDMG = None
        elif log:
            sigma_halo = sigma_halo_abs / DMhalos[i]
            pHalo = st.lognorm.pdf(DMGvals, scale=DMhalos[i], s=sigma_halo) * ddm
        else:
            pHalo = st.norm.pdf(DMGvals, loc=DMhalos[i], scale=sigma_halo_abs) * ddm
        
        if pISM is None:
            pDMG = pHalo 
        elif pHalo is None:
            pDMG = pISM
        else:
            pDMG = np.convolve(pISM, pHalo, mode='full')

        # Set upper limit of DMG = DM_total 
        # Reversed because DMGvals are descending order which corresponds to DMEGvals (dmvals) in ascending order
        pDMG = pDMG[-len(DMGvals):] 

        weights.append(pDMG)
        iweights.append(idxs)

    return weights, iweights
 
def CalculateMeaningfulConstant(pset,grid,survey,newC=False):
    """ Gets the flux constant, and quotes it above some energy minimum Emin """
    
    # Units: IF TOBS were in yr, it would be smaller, and raw const greater.
    # also converts per Mpcs into per Gpc3
    units=1e9*365.25
    if newC:
        rawconst=CalculateConstant(grid,survey) #required to convert the grid norm to Nobs
    else:
        rawconst=10**pset[7]
    const = rawconst*units # to cubic Gpc and days to year
    Eref=1e40 #erg per Hz
    Emin=10**pset[0]
    gamma=pset[3]
    factor=(Eref/Emin)**gamma
    const *= factor
    return const

def ConvertToMeaningfulConstant(state,Eref=1e39):
    """ Gets the flux constant, and quotes it above some energy minimum Emin """
    
    # Units: IF TOBS were in yr, it would be smaller, and raw const greater.
    # also converts per Mpcs into per Gpc3
    units=1e9*365.25
    
    const = (10**state.FRBdemo.lC)*units # to cubic Gpc and days to year
    #Eref=1e39 #erg per Hz
    Emin=10**state.energy.lEmin
    Emax=10**state.energy.lEmax
    gamma=state.energy.gamma
    if state.energy.luminosity_function == 0:
        # TODO: check normalisation here
        factor=(Eref/Emin)**gamma - (Emax/Emin)**gamma
    elif state.energy.luminosity_function == 4:
        factor = energetics.vector_cum_broken_power_law(
            np.array([Eref]),
            Emin,
            Emax,
            gamma,
            state.energy.gamma2,
            10 ** state.energy.lEb,
        )[0]
    elif state.energy.luminosity_function == 5:
        factor = energetics.vector_cum_double_broken_power_law(
            np.array([Eref]),
            Emin,
            Emax,
            gamma,
            state.energy.gamma2,
            state.energy.gamma3,
            10 ** state.energy.lEb,
            10 ** state.energy.lEb2,
        )[0]
    elif state.energy.luminosity_function == 6:
        factor = energetics.vector_cum_broken_schechter(
            np.array([Eref]),
            Emin,
            Emax,
            gamma,
            state.energy.gamma2,
            10 ** state.energy.lEb,
        )[0]
    else:
        factor = energetics.vector_cum_gamma(np.array([Eref]),Emin,Emax,gamma)[0]
    const *= factor
    return const

def Poisson_p(observed, expected):
    """ returns the Poisson likelihood """
    p=poisson.pmf(observed,expected)
    return p

def CalculateConstant(grid,survey):
    """ Calculates the best-fitting constant for the total
    number of FRBs. Units are:
        - grid volume units of 'per Mpc^3',
        - survey TOBS of 'days',
        - beam units of 'steradians'
        - flux for FRBs with E > Emin
    Hence the constant is 'Rate (FRB > Emin) Mpc^-3 day^-1 sr^-1'
    This should be scaled to be above some sensible value of Emin
    or otherwise made relevant.
    
    """
    
    expected=CalculateIntegral(grid.rates,survey,reps=False)
    observed=survey.NORM_FRB
    constant=observed/expected
    return constant

def CalculateIntegral(rates,survey,reps=False):
    """
    Calculates the total expected number of FRBs for that rate array and survey
    
    This does NOT include the aboslute number of FRBs (through the log-constant)
    """
    
    # check that the survey has a defined observation time
    if survey.TOBS is not None:
        if reps:
            TOBS=1 # already taken into account
        else:
            TOBS=survey.TOBS
    else:
        return 0
    
    if survey.max_dm is not None:
        idxs = np.where(survey.dmvals < survey.max_dm)
    else:
        idxs = None

    total=np.sum(rates[:,idxs])
    return total*TOBS
    
def GetFirstConstantEstimate(grids,surveys,pset):
    ''' simple 1D minimisation of the constant '''
    # ensure the grids are uo-to-date
    for i,g in enumerate(grids):
        update_grid(g,pset,surveys[i])
    
    NPARAMS=8
    # use my minimise in a single parameter
    disable=np.arange(NPARAMS-1)
    C_ll,C_p=my_minimise(pset,grids,surveys,disable=disable,psnr=False,PenTypes=None,PenParams=None)
    newC=C_p[-1]
    #print("Calculating C_ll as ",C_ll,C_p)
    return newC


def minus_poisson_ps(log10C,data):
    
    global PENALTY
    rs=data[0,:]
    os=data[1,:]
    # chages rs by the log-constant
    rsp = rs*10**log10C
    lp=0
    
    for i,r in enumerate(rsp):
        Pn=Poisson_p(os[i],r)
        if (Pn == 0):
            lp += -PENALTY
        else:
            lp += np.log10(Pn)
    return -lp

def minimise_const_only2(os,rs):
    """
    Only minimises for the constant, but returns the full likelihood
    It treats the rest as constants
    the grids must be initialised at the currect values for pset already

    Args:
        os (np.ndarray, ints): list of integer measurements of FRB rates
        rs (np.ndarray, floats): list of float expectations, based
            on previous log-constant
    
    Returns:
        tuple: required change in rate (logspace), and likelihood
    """
    
    # Check it is not an empty survey. We allow empty surveys as a 
    # non-detection still gives information on the FRB event rate.
    #data=np.array([rs,os])
    
    Nn = os.size
    data=np.zeros([2,Nn])
    data[0,:] = rs
    data[1,:] = os
    ratios=(os/rs)
    themin = np.min(ratios)
    themax = np.max(ratios)
    themean = np.mean(ratios)
    if themin == 0:
        themin = themax * 1e-10
    
    # first condition the data and
    bounds=[(np.log10(themin),np.log10(themax))]
    startlog10C=np.log10(themean)
    
    # If only 1 survey, the answer is trivial
    #print("about to minimize",startlog10C,data,bounds)
    #exit()
    result=minimize(minus_poisson_ps,startlog10C,
                        args=data,bounds=bounds)
    dC=result.x
    dC = np.array(dC) #ensures the type is a numpy array
    llC=-minus_poisson_ps(dC,data)
    
    return dC,llC

def minimise_const_only(vparams:dict,grids:list,surveys:list,
                        Verbose=False, use_prev_grid:bool=True, update=False):
    """
    Only minimises for the constant, but returns the full likelihood
    It treats the rest as constants
    the grids must be initialised at the currect values for pset already

    Args:
        vparams (dict): Parameter dict. Can be None if nothing has varied.
        grids (list): List of grids
        surveys (list): List of surveys
            A bit superfluous as these are in the grids..
        Verbose (bool, optional): [description]. Defaults to True.
        use_prev_grid (bool, optional): 
            If True, make use of the previous grid when 
            looping over them. Defaults to True.

    Raises:
        ValueError: [description]
        ValueError: [description]

    Returns:
        tuple: newC,llC,lltot
    """

    '''
    '''
    
    # specifies which set of parameters to pass to the dmx function
    
    if isinstance(grids,list):
        if not isinstance(surveys,list):
            raise ValueError("Grid is a list, survey is not...")
        ng=len(grids)
        ns=len(surveys)
        if ng != ns:
            raise ValueError("Number of grids and surveys not equal.")
    else:
        ng=1
        ns=1
    
    # calculates likelihoods while ignoring the constant term
    rs=[] #expected
    os=[] #observed
    lls=np.zeros([ng])
    dC=0
    for j,s in enumerate(surveys):
        # Update - but only if there is something to update!
        if vparams is not None:
            grids[j].update(vparams, 
                        prev_grid=grids[j-1] if (
                            j > 0 and use_prev_grid) else None)
        ### Assesses total number of FRBs ###
        if s.TOBS is not None:
            # If we include repeaters, then total number of FRB progenitors = number of repeater progenitors + number of single burst progenitors
            if isinstance(grids[j], zdm_repeat_grid.repeat_Grid):
                r1= CalculateIntegral(grids[j].exact_singles, s,reps=True)
                r2= CalculateIntegral(grids[j].exact_reps, s,reps=True)
                r= r1 + r2
                r*=grids[j].Rc
            # If we do not include repeaters, then we just integrate rates
            else:
                r=CalculateIntegral(grids[j].rates, s, reps=False)
                r*=10**grids[j].state.FRBdemo.lC #vparams['lC']

            o=s.NORM_FRB
            rs.append(r)
            os.append(o)

    
    
    # Check it is not an empty survey. We allow empty surveys as a 
    # non-detection still gives information on the FRB event rate.
    if len(rs) != 0:
        data=np.array([rs,os])
        ratios=data[1,:]/data[0,:]
        themin = np.min(ratios)
        themax = np.max(ratios)
        themean = np.mean(ratios)
        if themin == 0:
            themin = themax * 1e-10
        
        bounds=[(np.log10(themin),np.log10(themax))]
        startlog10C=np.log10(themean)
        bounds=[bounds]
        t0=time.process_time()
        # If only 1 survey, the answer is trivial
        if len(surveys) == 1:
            dC = startlog10C
        else:
            result=minimize(minus_poisson_ps,startlog10C,
                        args=data,bounds=bounds)
            # scipy returns a one-element array for this one-dimensional
            # optimization. Convert explicitly for NumPy 2 compatibility.
            dC = result.x.item()
        t1=time.process_time()
        dC = np.array(dC) #ensures the type is a numpy array
        
        # constant needs to include the starting value of .lC
        newC = grids[j].state.FRBdemo.lC + dC.astype('float')
        # likelihood is calculated  *relative* to the starting value
        llC=-minus_poisson_ps(dC,data)
    else:
        newC = grids[j].state.FRBdemo.lC
        llC = 0.0

    if update:
        for g in grids:
            g.state.FRBdemo.lC = newC

            if isinstance(g, zdm_repeat_grid.repeat_Grid):
                g.state.rep.RC *= 10**float(dC)
                g.Rc = g.state.rep.RC

    return newC,llC

def parse_input_dict(input_dict:dict):
    """ Method to parse the input dict for generating a cube
    It is split up into its various pieces

    Args:
        input_dict (dict): [description]

    Returns:
        tuple: dicts (can be empty):  state, cube, input
        
    This is almost deprecated, but not quite!
    """
    state_dict, cube_dict = {}, {}
    # 
    if 'state' in input_dict.keys():
        state_dict = input_dict.pop('state')
    if 'cube' in input_dict.keys():
        cube_dict = input_dict.pop('cube')
    # Return 
    return state_dict, cube_dict, input_dict
