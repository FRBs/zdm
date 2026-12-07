"""
Cosmology module for the zdm package.

This module implements standard Lambda CDM cosmology calculations for
Fast Radio Burst (FRB) redshift-dispersion measure analysis. It provides
functions for computing cosmological distance measures, volume elements,
and energy-fluence conversions.

The module uses a convention where the spectral index alpha is defined such
that F_nu ~ nu^(-alpha), i.e., positive alpha corresponds to steeper spectra
at higher frequencies.

Key Features
------------
- Hubble parameter and scale factor calculations
- Distance measures: comoving (DM), angular diameter (DA), luminosity (DL)
- Cosmological volume elements (dV) and time-volume elements (dVdtau)
- Interpolated lookup tables for fast array operations
- Energy-fluence conversions for FRB analysis
- Source evolution functions (SFR, power-law, DTDs)

Usage
-----
Before using interpolated functions (dm, da, dl, dv, dvdtau), call
`init_dist_measures()` to populate the lookup tables. The cosmology
can be configured via `set_cosmology()`.

Example
-------
>>> from zdm import cosmology as cos
>>> cos.init_dist_measures()
>>> z = 0.5
>>> d_L = cos.dl(z)  # Luminosity distance in Mpc

Author: Clancy W. James (clancy.w.james@gmail.com)
"""


import scipy.constants as constants
import numpy as np
import scipy.integrate as integrate
from zdm.zdm import parameters

import astropy.units as u
from astropy.cosmology import Planck18 as P18cosmo
from scipy.interpolate import interp1d
from scipy.stats import skewnorm, lognorm



'''
#### defines some default cosmological parameters ###
#cosmological parameters to use here 
# check are these Wmap
# photo density. Ignored here (we do not go back far enough)
DEF_Omega_k=0.
# dark energy / cosmological constant (in current epoch)
DEF_Omega_lambda=0.685
# matter density in current epoch
DEF_Omega_m=0.315 #Plank says 0.315
# baryon density
DEF_Omega_b=0.044
DEF_Omega_b_h2=0.0224 #Planck says 0.0224, WMAP 0.02264
# hubble constant in current epoch
DEF_H0 = igm.Planck15.H0.value #km s^-1 Mpc^-1 #planck15 used in frb.igm
'''


# default value for calculation of cosmological distance measures
DEF_ZMIN=0
DEF_ZMAX=10
DEF_NZ=1000
DZ=(DEF_ZMAX-DEF_ZMIN)/(DEF_NZ-1.)


c_light_kms=constants.c/1e3

'''
Omega_m=DEF_Omega_m
Omega_k=DEF_Omega_k
Omega_lambda=DEF_Omega_lambda
H0=DEF_H0
DH=c_light_kms/H0
'''

# dummy variables so Python recognises them as being global
dms=1
das=1
dls=1
zs=1
dvs=1
dvdtaus=1 

# tracks whether or not this module has been initialised
INIT=False

# this sets the cosmological parameters used in this work
cosmo = parameters.CosmoParams()


def print_cosmology(params):
    """Print the current cosmological parameters.

    Parameters
    ----------
    params : dict or State
        Parameter dictionary or State object containing 'cosmo' key
        with CosmoParams object.
    """
    print("Hubble constant in default cosmology, H0: ",params['cosmo'].H0," [km/s/Mpc]")
    #print("Hubble constant in current epoch, H0: ",params['cosmo'].current_H0," [km/s/Mpc]")

def set_cosmology(params):
    """Set the global cosmology parameters for this module.

    This function must be called before using distance measure functions
    if non-default cosmology is desired.

    Parameters
    ----------
    params : dict or State
        Parameter dictionary or State object containing 'cosmo' key
        with CosmoParams object specifying H0, Omega_m, Omega_lambda, Omega_k.
    """
    global cosmo
    cosmo = params['cosmo']

'''
def set_cosmology(H0=DEF_H0,Omega_k=DEF_Omega_k,
    Omega_lambda=DEF_Omega_lambda, Omega_m=DEF_Omega_m):
    """ Sets cosmological constants
    
    This routine allows the user to set various relevant cosmological
    parameters, within the framework of lambda CDM cosmology.
    It uses a stupid trick to get around having to re-define
    variable names to set global variables with a function.
    """
    
    stupid_trick(Omega_k,Omega_lambda,Omega_m,H0)
    init_dist_measures(this_ZMIN=DEF_ZMIN,this_ZMAX=DEF_ZMAX,this_NZ=DEF_NZ)
    #added init_dist_measure to be called from set_cosmology

def stupid_trick(a,b,c,d):
    global Omega_k,Omega_lambda,Omega_m,H0,DH,c_light_kms
    Omega_k=a
    Omega_lambda=b
    Omega_m=c
    H0=d
    DH=c_light_kms/H0
'''


# Routines to accurately evaluate cosmological
# parameters. They are designed to be
# sufficiently accurate but potentially
# slow.


def H(z):
    """Hubble parameter (km/s/Mpc)

    Args:
        z (float): redshift

    Returns:
        float: Hubble parameter [km/s/Mpc]
    """
    return E(z)*cosmo.H0


def E(z):
    """Dimensionless Hubble parameter E(z) = H(z)/H0.

    Computes the normalized expansion rate assuming flat Lambda CDM cosmology.

    Parameters
    ----------
    z : float or array_like
        Redshift(s) at which to evaluate E(z).

    Returns
    -------
    float or ndarray
        Dimensionless Hubble parameter E(z) = sqrt(Omega_m*(1+z)^3 + Omega_k*(1+z)^2 + Omega_lambda).
    """
    a=1.+z #inverse scale factor
    return (cosmo.Omega_m*a**3+cosmo.Omega_k*a**2+cosmo.Omega_lambda)**0.5


def inv_E(z):
    """Inverse of dimensionless Hubble parameter, 1/E(z).

    Used as integrand for computing comoving distance.

    Parameters
    ----------
    z : float
        Redshift.

    Returns
    -------
    float
        1/E(z), where E(z) is the dimensionless Hubble parameter.
    """
    return E(z)**-1


def DM(z):
    """Comoving distance (line-of-sight) via numerical integration.

    This is the slow but accurate version. For array operations,
    use the interpolated version `dm()` after calling `init_dist_measures()`.

    Parameters
    ----------
    z : float
        Redshift.

    Returns
    -------
    float
        Comoving distance in Mpc.
    """
    res,err=integrate.quad(inv_E,0,z)
    DH=c_light_kms/cosmo.H0
    return DH*res

def DA(z):
    """Angular diameter distance via numerical integration.

    This is the slow but accurate version. For array operations,
    use the interpolated version `da()` after calling `init_dist_measures()`.

    Parameters
    ----------
    z : float
        Redshift.

    Returns
    -------
    float
        Angular diameter distance in Mpc.
    """
    return DM(z)/(1+z)


def DL(z):
    """Luminosity distance via numerical integration.

    This is the slow but accurate version. For array operations,
    use the interpolated version `dl()` after calling `init_dist_measures()`.

    Parameters
    ----------
    z : float
        Redshift.

    Returns
    -------
    float
        Luminosity distance in Mpc.
    """
    return DM(z)*(1+z)

def dV(z):
    """Comoving volume element per unit redshift per steradian.

    Computes dV/dz/dOmega, the differential comoving volume element.
    This does not include any time dilation factor for rate conversions.

    Parameters
    ----------
    z : float
        Redshift.

    Returns
    -------
    float
        Volume element in Mpc^3 per unit redshift per steradian.
    """
    DH=c_light_kms/cosmo.H0
    return DH*(1+z)**2*DA(z)**2/E(z)


def dVdtau(z):
    """Time-weighted comoving volume element per unit redshift per steradian.

    Similar to dV(z) but includes an extra (1+z)^-1 factor to account for
    cosmological time dilation when converting between source-frame and
    observer-frame event rates.

    Parameters
    ----------
    z : float
        Redshift.

    Returns
    -------
    float
        Time-weighted volume element in Mpc^3 per unit redshift per steradian.
    """
    DH=c_light_kms/cosmo.H0
    return DH*(1+z)*DA(z)**2/E(z) #changed (1+z)**2 to (1+z)

#################### SECTION 2 ###################
# these functions are numerical, and require initialisation


def init_dist_measures(this_ZMIN=DEF_ZMIN,this_ZMAX=DEF_ZMAX,this_NZ=DEF_NZ,
                       verbose=False):
    """Initialize interpolation tables for fast distance measure calculations.

    This function populates lookup tables for comoving distance, angular
    diameter distance, luminosity distance, and volume elements. After
    initialization, the lowercase functions (dm, da, dl, dv, dvdtau) can
    be used for fast array operations.

    Must be called before using the interpolated distance functions.
    Uses current cosmological parameters set via `set_cosmology()`.

    Parameters
    ----------
    this_ZMIN : float, optional
        Minimum redshift for interpolation grid. Default is 0.
    this_ZMAX : float, optional
        Maximum redshift for interpolation grid. Default is 10.
    this_NZ : int, optional
        Number of redshift points in interpolation grid. Default is 1000.
    verbose : bool, optional
        If True, print confirmation message. Default is False.
    """
    
    #sets up initial grid of DMZ
    global zs, das, dms, dls, dvs,DZ, dvdtaus
    global ZMAX,ZMIN,NZ
    global INIT
    NZ=this_NZ
    ZMAX=this_ZMAX
    ZMIN=this_ZMIN
    DZ=(ZMAX-ZMIN)/(NZ-1.)
    
    zs=np.linspace(ZMIN,ZMAX,NZ)
    dms=np.zeros([NZ])
    dvs=np.zeros([NZ])
    dvdtaus=np.zeros([NZ])
    for i,z in enumerate(zs):
        dms[i]=DM(z)
        dvs[i]=dV(z)
        dvdtaus[i]=dVdtau(z) #created for iterpolation
    das=dms/(1.+zs)
    dls=dms*(1.+zs)
    INIT=True
    if verbose:
        print("Initialised distance measures")
    

# The following are interpolation functions
# they are designed to operate on np array inputs
# and return corresponding interpolated outputs.
# They are not 'safe', and input bounds should
# be checked independently


def dm(z):
    """Comoving distance via linear interpolation (fast, array-compatible).

    Requires prior call to `init_dist_measures()` to populate lookup tables.

    Parameters
    ----------
    z : float or array_like
        Redshift(s). Must be within [ZMIN, ZMAX] set during initialization.

    Returns
    -------
    float or ndarray
        Comoving distance in Mpc.
    """
    iz=np.array(np.floor(z/DZ)).astype('int')
    kz=z/DZ-iz
    return dms[iz]*(1.-kz)+dms[iz+1]*kz


def dl(z):
    """Luminosity distance via linear interpolation (fast, array-compatible).

    Requires prior call to `init_dist_measures()` to populate lookup tables.

    Parameters
    ----------
    z : float or array_like
        Redshift(s). Must be within [ZMIN, ZMAX] set during initialization.

    Returns
    -------
    float or ndarray
        Luminosity distance in Mpc.
    """
    iz=np.array(np.floor(z/DZ)).astype('int')
    kz=z/DZ-iz
    return dls[iz]*(1.-kz)+dls[iz+1]*kz


def da(z):
    """Angular diameter distance via linear interpolation (fast, array-compatible).

    Requires prior call to `init_dist_measures()` to populate lookup tables.

    Parameters
    ----------
    z : float or array_like
        Redshift(s). Must be within [ZMIN, ZMAX] set during initialization.

    Returns
    -------
    float or ndarray
        Angular diameter distance in Mpc.
    """
    iz=np.array(np.floor(z/DZ)).astype('int')
    kz=z/DZ-iz
    return das[iz]*(1.-kz)+das[iz+1]*kz


def dv(z):
    """Comoving volume element via linear interpolation (fast, array-compatible).

    Requires prior call to `init_dist_measures()` to populate lookup tables.

    Parameters
    ----------
    z : float or array_like
        Redshift(s). Must be within [ZMIN, ZMAX] set during initialization.

    Returns
    -------
    float or ndarray
        Volume element in Mpc^3 per unit redshift per steradian.
    """
    iz=np.array(np.floor(z/DZ)).astype('int')
    kz=z/DZ-iz
    return dvs[iz]*(1.-kz)+dvs[iz+1]*kz


def dvdtau(z):
    """Time-weighted volume element via linear interpolation (fast, array-compatible).

    Includes (1+z)^-1 factor for source-frame to observer-frame rate conversion.
    Requires prior call to `init_dist_measures()` to populate lookup tables.

    Parameters
    ----------
    z : float or array_like
        Redshift(s). Must be within [ZMIN, ZMAX] set during initialization.

    Returns
    -------
    float or ndarray
        Time-weighted volume element in Mpc^3 per unit redshift per steradian.
    """
    iz=np.array(np.floor(z/DZ)).astype('int')
    kz=z/DZ-iz
    return (dvdtaus[iz]*(1.-kz)+dvdtaus[iz+1]*kz) #removed the 1/(1+z) dependency

#################### SECTION 3 ###################
# functions related to FRB scaling


def E_to_F(E,z,alpha=0, bandwidth=1e9):
    """Convert isotropic-equivalent energy to observed fluence.

    Uses the formula from Macquart & Ekers (2018) to convert burst energy
    at the source to observed fluence at the telescope.

    Parameters
    ----------
    E : float or array_like
        Isotropic-equivalent burst energy in erg.
    z : float or array_like
        Redshift of the source.
    alpha : float, optional
        Spectral index where F_nu ~ nu^(-alpha). Default is 0 (flat spectrum).
    bandwidth : float, optional
        Observation bandwidth in Hz. Default is 1e9 (1 GHz).

    Returns
    -------
    float or ndarray
        Fluence in Jy ms.
    """
    F=E/(4*np.pi*(dl(z))**2/(1.+z)**(2.-alpha))
    F /= 9.523396e22*bandwidth # see below for constant calculation
    return F


def F_to_E(F,z,alpha=0, bandwidth=1e9, Fobs=1.3e9, Fref=1.3e9):
    """Convert observed fluence to isotropic-equivalent energy.

    Uses the formula from Macquart & Ekers (2018) to convert observed
    fluence to source-frame burst energy. Supports array inputs for z.

    Parameters
    ----------
    F : float or array_like
        Observed fluence in Jy ms.
    z : float or array_like
        Redshift of the source.
    alpha : float, optional
        Spectral index where F_nu ~ nu^(-alpha). Default is 0 (flat spectrum).
        Note: This uses the convention F ~ nu^(-alpha), opposite to some papers.
    bandwidth : float, optional
        Observation bandwidth in Hz. Default is 1e9 (1 GHz).
    Fobs : float, optional
        Observation frequency in Hz. Default is 1.3e9 (1.3 GHz, ASKAP/Parkes).
    Fref : float, optional
        Reference frequency for energy normalization in Hz. Default is 1.3e9.

    Returns
    -------
    float or ndarray
        Isotropic-equivalent burst energy in erg.

    Notes
    -----
    Unit conversion factor 9.523396e22 accounts for:
    - 10^-26 from Jy to W/m^2/Hz
    - 1e-3 from ms to s
    - (3.086e22 m/Mpc)^2 for distance conversion
    - 1e7 from J to erg
    """
    E=F*4*np.pi*(dl(z))**2/(1.+z)**(2.-alpha)
	# now convert from dl in MPc and F in Jy ms
	# 10^-26 from Jy to W per m2 per Hz
	# 1e-3 from Jy ms to J per m2 per Hz
	# (3.086e16 m in 1 pc x 10^6 Mpc)^2 for dl in m
	# 1e7 from J to erg
	# total factor is 9.523396e22
    E *= 9.523396e22*bandwidth

	# now corrects for reference frequency
	# according to value of alpha
	# effectively: if fluence was X at F0, it was X*(F0/Fref)**alpha at Fref
	# i.e. if alpha is positive (stronger at low frequencies), we reduce E
	# This acts to reduce the telescope threshold at higher frequencies
    E *= (Fobs/Fref)**alpha

    return E


def dFnu_to_dEnu(z,alpha=0,bandwidth=1.e9):
    """Compute the Jacobian dE/dF for fluence-to-energy transformations.

    Useful for converting "per fluence" statistics to "per energy" statistics.
    This is the derivative of energy with respect to fluence at fixed z.

    Parameters
    ----------
    z : float or array_like
        Redshift.
    alpha : float, optional
        Spectral index where F_nu ~ nu^(-alpha). Default is 0.
    bandwidth : float, optional
        Observation bandwidth in Hz. Default is 1e9.

    Returns
    -------
    float or ndarray
        Jacobian dE/dF for the transformation.
    """
    #Fnu is Jy
    #Jy: 1e-26 J/s /m2 /Hz
    #   E in J/s (Mpc/m)^2 /Hz
    dE = 4*np.pi*(dl(z))**2/(1.+z)**(2.-alpha)
    return dE

######### possible source evolution functions go here ##########

def choose_source_evolution_function(which=0):
    """Select a source evolution function for FRB population modeling.

    Returns a function that computes the relative FRB source density
    as a function of redshift. These functions are parameterized to
    allow for different evolution scenarios.

    Parameters
    ----------
    which : int, optional
        Model selection:
        - 0: Star formation rate from Madau & Dickinson (2014) raised to power n.
             SFR(z)^n where SFR follows the cosmic star formation history.
             This is typically CCSNe evolution, to within a constant
        - 1: Simple power law (1+z)^(2.7*n), without the high-z turnover.
             Useful for comparison with SFR model.
        - 2: Power-law delay time distribution convolved with Madau & Dickinson (2014) SFRD
        - 3: WD-WD merger (GC-like) evolution
        - 4: Mixture evolution of GC-like and CCSN-like
        - 5: Lognormal delay time distribution convolved with Madau & Dickinson (2014) SFRD
        
        Default is 0.

    Returns
    -------
    callable
        Source evolution function with variable signature. Arguments will
        by redshift z, plus model params.

    Raises
    ------
    ValueError
        If `which` is not 0, 1, 2, 3, 4, or 5.
    """
    if which==0:
        source_evolution=sfr_evolution
    elif which==1:
        source_evolution=opz_evolution
    elif which==2:
        source_evolution=powerlaw_DTD_evolution
    elif which==3:
        source_evolution=GC_evolution
    elif which==4:
        source_evolution=GC_and_CCSNe_evolution
    elif which==5:
        source_evolution=lognormal_DTD_evolution
    else:
        raise ValueError("Undefined source evolution function ",which," choose 0, 1, 2, 3, 4, or 5")
    return source_evolution

def sfr_evolution(z,*params):
    """Star formation rate evolution model from Madau & Dickinson (2014).

    Computes the cosmic star formation rate raised to a power n, normalized
    to unity at z=0.

    Parameters
    ----------
    z : float or array_like
        Redshift.
    *params : float
        First parameter is n, the power to which the SFR is raised.
        Typically n=1 for direct SFR tracking.

    Returns
    -------
    float or ndarray
        Relative source density at redshift z, normalized to 1 at z=0.
    """
    return (1.0025738*(1+z)**2.7 / (1. + ((1+z)/2.9)**5.6))**params[0]


def opz_evolution(z,*params):
    """Simple power-law source evolution model.

    Computes (1+z)^(2.7*n), which matches the low-z behavior of the SFR
    model but lacks the high-z turnover. The factor 2.7 ensures that
    n-values are comparable between models.

    Parameters
    ----------
    z : float or array_like
        Redshift.
    *params : float
        First parameter is n, the evolution power parameter.

    Returns
    -------
    float or ndarray
        Relative source density at redshift z.
    """
    return (1+z)**(2.7*params[0])

def powerlaw_DTD_evolution(z,*params):
    '''
    Function to convolve a power-law delay time distribution with the 
    Madau & Dickinson 2014 star formation rate density for
    FRB redshifts z. Implements equations 2, 3, and 4 of Zevin et al 2022
    generalized to any transient.

    Parameters
    ----------
    z : float or array_like [dimensionless]
        Redshift
    *params : floats 
        Power-law parameters. First is pl_beta [dimensionless] the power-law index,
        second is pl_tmin [Gyr] the minimum delay time
        third is pl_tmax [Gyr] the maximum delay time.

    Returns
    -------
    n : float or nd array
        Relative source density at redshift z [formally Mpc^-3 yr^-1]
        Normalised to unity at z=0
    '''
    # pull out DTD params
    pl_beta = params[0]
    pl_tmin = params[1]
    pl_tmax = params[2]
    
    if pl_tmax < pl_tmin:
        raise ValueError("power law DTD has max time < min time!, i.e.",pl_tmax," < ",pl_tmin)

    # convert power law time bounds to yrs
    pl_tmin = (pl_tmin*(u.Gyr)).to(u.yr).value
    pl_tmax = (pl_tmax*(u.Gyr)).to(u.yr).value

    # set up fine redshift grid for interpolations
    z_grid = np.linspace(0.0, 30.0, 10000)
    SFRD = sfr(z_grid)
    
    # compute dtdz over fine redshift grid and convert to yr
    dtdz = (1.0 / (H(z_grid) * (1.0 + z_grid)))*(1/(u.km/u.s/u.Mpc)).to(u.yr).value
    dtdz_interp = interp1d(z_grid, dtdz)
    
    # set up simple interpolation
    t_lookback_3 = np.cumsum(dtdz)*(z_grid[1]-z_grid[0])
    lookback_time_interp = interp1d(z_grid, t_lookback_3)
    
    # set up powerlaw
    def integral_powerlaw(td1,td2, beta, t_min, t_max):
        """
        Integrates power-law from td1 to td2
        """
        # ensure t_d is a numpy array
        td1 = np.asarray(td1)
        td2 = np.asarray(td2)
        
        # the above are integration limits. We now truncate these
        # at t_min and t_max limits
        toolow1 = np.where(td1 < t_min)[0]
        td1[toolow1] = t_min
        toolow2 = np.where(td2 < t_min)[0]
        td2[toolow2] = t_min
        
        toohigh1 = np.where(td1 > t_max)[0]
        td1[toohigh1] = t_max
        toohigh2 = np.where(td2 > t_max)[0]
        td2[toohigh2] = t_max
        
        # compute normalization constant
        if beta == -1:
            norm = 1.0 / np.log(t_max / t_min)
            p = norm * (np.log(td2/td1))
        else:
            norm = (1.0 + beta) / (t_max**(1.0 + beta) - t_min**(1.0+beta))
    
            # power-law
            p = norm * (np.power(td2, beta+1) - np.power(td1, beta+1))/(beta+1)

        # set values outside tmin/tmax bounds to (essentially) zero
        #p = np.where(((t_d < t_min) | (t_d > t_max)), 1e-40, p)
        
        return np.asarray(p)
    
    
    # handle scalar or array z
    scalar_z = np.isscalar(z)
    z_arr = np.atleast_1d(z)
    z_arr = np.insert(z_arr, 0, 0.) # insert a leading zero. We remove it later. This is purely for normalisation.
    
    # initialize array to store merger rates
    n = np.zeros_like(z_arr, dtype=float)
    
    # new method. This one assumes the power-law can turn on arbitrarily quickly, but SFR is slow
    # hence, we treat SFR as being constant over each dz bin, and integrate the power-law exactly
    lam=1
    for i, z_val in enumerate(z_arr):
        # convert dzs into dts for lookback time purposes
        # the idea is that we begin at some time lookback_time_interp(z_val)
        # and our grid of z has effectively shorter lookback times
        dts = t_lookback_3 - lookback_time_interp(z_val)
        
        # note that dts will go from negative to positive
        ltz = np.where(dts < 0.)[0]
        if len(ltz) > 0:
            firsti = ltz[-1]
            use_dts = dts[firsti:]
            use_dts[0] = 0. # set first dt, which would have been negative, to zero
        else:
            use_dts = dts
            firsti=0
        # the below is slightly innaccurate when we substitute a zero as the first dt, since it still calculates 
        vals = integral_powerlaw(use_dts[:-1],use_dts[1:], pl_beta, pl_tmin, pl_tmax)  * lam * 0.5*(SFRD[firsti:-1]+SFRD[firsti+1:])
        
        # sums total, and adds contribution near zero via trapezoidal rule
        total = np.sum(vals)
        n[i] = total
    
    # remove fake first z=0 bin, but normalise by it
    n = n[1:] / n[0]
    
    return float(n[0]) if scalar_z else n

def GC_evolution(z,*params):
    ''' 
    Function to implement source evolution following the Kremer+23a globular
    cluster white dwarf merger evolution. Parameterizes their empirical rate
    in fig 8 as a normal plus skew Gaussian. The rate is clipped to 0 where
    the extrapolated curve becomes negative (approximately z>11).
    
    Parameters
    ----------
    z : float [dimensionless]
        Redshift
    *params : floats
        Optional parameters to pass to function, none explicitly required

    Returns
    -------
    n : float
        Relative source density at redshift z [formally Gpc^-3 yr^-1]
    '''

    # handle scalar or array z
    scalar_z = np.isscalar(z)
    z_arr = np.atleast_1d(z)
    z_arr = np.insert(z_arr, 0, 0.) # insert a leading zero. We remove it later. This is purely for normalisation.
    
    # define redshift cut to avoid negative GC curve
    z_cut = 11.0

    # define curve parameters
    A1 = 4.00453    # Amplitude of the Gaussian component centered at z=0.
    sigma1 = 0.30564    #  Width of the Gaussian component centered at z=0.
    A2 = 23.973 # Amplitude scaling for the skew-normal component.
    mu2 = 1.5   # Location parameter of the skew-normal component, near the second peak.
    sigma2 = 4.21046    # scale parameter controlling the width of the skew-normal component.
    alpha2 = 5.1927 # Shape parameter controlling the skewness of the second peak.
    c = -0.389043   # Constant baseline offset added to both components.

    # define gaussians
    peak1 = A1 * np.exp(-0.5 * (z_arr / sigma1)**2)
    peak2 = A2 * skewnorm.pdf(z_arr, a=alpha2, loc=mu2, scale=sigma2)

    # combine curves
    n = peak1 + peak2 + c
    
    # cut when rate goes negative
    n = np.where(z_arr <= z_cut, np.clip(n, 0.0, None), 0.0)
    
    #normalisation to unity at z=0
    n = n[1:]/n[0]
    
    return float(n[0]) if scalar_z else n
    
def GC_and_CCSNe_evolution(z, *params):
    ''' 
    Function to allow for mixed source evolution between white dwarf mergers (Kremer+23a) and the comoving volumetric core-collapse supernova rate from MD14. Each component is normalized to 1. The WD merger rate is clipped to 0 where the extrapolated curve becomes negative at z>11; for consistency the CCSN curve is clipped at the same redshift.
    NOTE: the number of core collapse supernovae formed per unit stellar mass (which we don't normalise here) is
        k=0.00668 Msun^-1 from Vassallo+26
        k=0.0128 Msun^-1 from Zapartas+17
    
    Parameters
    ----------
    z : float [dimensionless]
        Redshift
    *params : float [0,1], string
        params[0] = f_GC, fraction of sources following WD-WD evolution (0 = none aka pure CCSNe; 1 = all aka pure GC, ~WD-WD)
        
        
    Returns
    -------
    n : float
        Relative source density at redshift z [dimensionless]
    '''
    f_GC = params[0]
    scalar_z = np.isscalar(z)
    
    # combine CCSN and GC curves with normalizations
    n = (1-f_GC)*sfr(z) + f_GC*GC_evolution(z)
    
    # n will always have correct form - scalar if z scalar, array if array
    return n

def lognormal_DTD_evolution(z,*params):
    ''' 
    Function to convolve a lognormal delay time distribution with the
    Madau & Dickinson 2014 star formation rate density for a single or
    array of FRB redshifts. Takes structure of powerlaw_DTD_evolution,
    implementing the lognormal distribution from Hao & Yuan 2013 (eqn 16).

    Parameters
    ----------
    z : float [dimensionless]
        Redshift
    *params : floats
        Lognormal parameters. First is lognorm_tau [Gyr] the characteristic
        (median) delay time (tau_* in HY13), second is lognorm_sigma 
        [dimesionless] the characteristic width in ln(t).

    Returns1
    -------
    n : float
        Relative source density at redshift z [formally Gpc^-3 yr^-1, before normalisation]
    '''

    # pull out DTD params
    lognorm_tau = params[0] # this will be scale in scipy fnc
    lognorm_sigma = params[1] # this will be s in scipy fnc
    
    # set up fine redshift grid for interpolations
    z_grid = np.linspace(0.0, 30.0, 10000)
    
    # compute MD14 SFRD over fine redshift grid
    SFRD = sfr(z_grid)
    SFRD_interp = interp1d(z_grid, SFRD)
    
    # compute dtdz over fine redshift grid and convert to yr
    dtdz = (1.0 / (H(z_grid) * (1.0 + z_grid)))*(1/(u.km/u.s/u.Mpc)).to(u.yr).value
    dtdz_interp = interp1d(z_grid, dtdz)
    
    # set up simple interpolation of lookback time
    tlb = np.cumsum(dtdz)*(z_grid[1]-z_grid[0])
    tlb_interp = interp1d(z_grid, tlb)
    
    # compute lookback time grid
    #tlb = P18cosmo.lookback_time(z_grid).to(u.Gyr).value
    #tlb_interp = interp1d(z_grid, tlb)
    z_of_tlb = interp1d(tlb, z_grid)
    tlb_max = tlb[-1]
    
    # handle scalar or array z
    scalar_z = np.isscalar(z)
    z_arr = np.atleast_1d(z)
    z_arr = np.insert(z_arr, 0, 0.) # insert a leading zero. We remove it later. This is purely for normalisation.
    
    # initialize array to store merger rates
    n = np.zeros_like(z_arr, dtype=float)
    
    def integral_lognormal(t1s,t2s):
        """
        cumulative distribution function from t1s to t2s, to calculate
        exactly the probability between t1 and t2 for each instance
        Could speed this up by a factor of 2 by assuming t1s = t0,t1,...,tn-1,
        and t2s = t1,t2,...,tn
        """
        
        c1s = lognorm.cdf(t1s,s=lognorm_sigma,loc=0,scale=lognorm_tau)
        c2s = lognorm.cdf(t2s,s=lognorm_sigma,loc=0,scale=lognorm_tau)
        cums = c2s-c1s
        return cums
    
    # new method. This one assumes the power-law can turn on arbitrarily quickly, but SFR is slow
    # hence, we treat SFR as being constant over each dz bin, and integrate the power-law exactly
    lam=1
    for i, z_val in enumerate(z_arr):
        # convert dzs into dts for lookback time purposes
        # the idea is that we begin at some time lookback_time_interp(z_val)
        # and our grid of z has effectively shorter lookback times
        dts = tlb - tlb_interp(z_val)
        
        # note that dts will go from negative to positive. We only consider positive cases
        ltz = np.where(dts < 0.)[0]
        if len(ltz) > 0:
            firsti = ltz[-1]
            use_dts = dts[firsti:]
            use_dts[0] = 0. # set first dt, which would have been negative, to zero
        else:
            use_dts = dts
            firsti=0
        
        # the below is slightly innaccurate when we substitute a zero as the first dt, since it still calculates 
        vals = integral_lognormal(use_dts[:-1],use_dts[1:])  * lam * 0.5*(SFRD[firsti:-1]+SFRD[firsti+1:])
        
        # sums total, and adds contribution near zero via trapezoidal rule
        total = np.sum(vals)
        n[i] = total
    
    # convert to Gpc^-3 yr^-1
    # these are officially unitless
    n = n[1:]/n[0] # normalise to unity at z=0
    
    return float(n[0]) if scalar_z else n


def sfr(z):
    """Star formation rate density from Madau & Dickinson (2014).

    .. deprecated::
        Use `sfr_evolution(z, 1)` instead for parameterized models.

    Parameters
    ----------
    z : float or array_like
        Redshift.

    Returns
    -------
    float or ndarray
        Star formation rate in solar masses per year per cubic Mpc,
        normalized to approximately 1 at z=0.
    """
    return 1.0025738*(1+z)**2.7 / (1 + ((1+z)/2.9)**5.6)
