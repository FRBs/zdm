"""
Parameter dataclasses for the zdm package.

This module defines the central configuration system for FRB z-DM analysis.
All model parameters are organized into dataclasses grouped by category:

Parameter Classes
-----------------
AnalysisParams
    Analysis-level settings (grid generation, FRB cuts).
CosmoParams
    Cosmological parameters (H0, Omega_m, Omega_b, etc.).
FRBDemoParams
    FRB population demographics (source evolution, rates).
RepeatParams
    Repeating FRB parameters (rate distribution).
MWParams
    Milky Way DM contributions (ISM, halo).
HostParams
    Host galaxy DM distribution parameters.
IGMParams
    Intergalactic medium parameters (cosmic DM variance).
WidthParams
    Intrinsic FRB width distribution parameters.
ScatParams
    Scattering timescale distribution parameters.
EnergeticsParams
    FRB energy/luminosity function parameters.

State Class
-----------
The `State` class aggregates all parameter dataclasses into a single object
that can be passed to grid and survey calculations. It provides methods for
updating individual parameters and importing astropy cosmologies.

Example
-------
>>> from zdm.parameters import State
>>> state = State()
>>> state.cosmo.H0  # Access Hubble constant
67.66
>>> state.update_param('gamma', -1.5)  # Update energy distribution slope

Notes
-----
All dataclasses inherit from `data_class.myDataClass` which provides
serialization and parameter metadata handling.
"""

from IPython import embed
import numpy as np
from dataclasses import dataclass, field
from typing import IO, List
from astropy.cosmology import Planck18


from zdm import data_class


@dataclass
class AnalysisParams(data_class.myDataClass):
    """Analysis-level configuration parameters."""
    NewGrids: bool = field(default=True, metadata={"help": "Generate new z, DM grids?"})
    sprefix: str = field(
        default="Std",
        metadata={
            "help": "Full:  more detailed estimates. Takes more space and time \n"
            + "Std: faster - fine for max likelihood calculations, not as pretty"
        },
    )
    min_lat: float = field(
        default=-1.0,
        metadata={
            "help": "Discard FRBs below this absolute galactic latitude",
            "unit": "Degrees"
        }
    )
    DMG_cut: float = field(
        default=None,
        metadata={
            "help": "Discard FRBs above this DMG",
            "unit": "pc / cm3"
        }
    )

@dataclass
class CosmoParams(data_class.myDataClass):
    """Cosmological parameters for Lambda CDM universe."""
    H0: float = field(
        default=Planck18.H0.value,
        metadata={
            "help": "Hubble's constant",
            "unit": "km s$^{-1}$ Mpc$^{-1}$",
            "Notation": "H_0",
        },
    )
    Omega_k: float = field(
        default=0.0,
        metadata={"help": "photo density. Ignored here (we do not go back far enough)"},
    )
    Omega_lambda: float = field(
        default=Planck18.Ode0,
        metadata={
            "help": "dark energy / cosmological constant (in current epoch)",
            "unit": "",
            "Notation": "\Omega_{\Lambda}",
        },
    )
    Omega_m: float = field(
        default=Planck18.Om0,
        metadata={
            "help": "matter density in current epoch",
            "unit": "",
            "Notation": "\Omega_m",
        },
    )
    Omega_b: float = field(
        default=Planck18.Ob0,
        metadata={
            "help": "baryon density in current epoch",
            "unit": "",
            "Notation": "\Omega_b",
        },
    )
    Omega_b_h2: float = field(
        default=Planck18.Ob0 * (Planck18.H0.value / 100.0) ** 2,
        metadata={
            "help": "baryon density weighted by $h_{100}^2$",
            "unit": "",
            "Notation": "\Omega_b h^2",
        },
    )
    fix_Omega_b_h2: bool = field(
        default=True, metadata={"help": "Fix Omega_b_h2 by the Placnk18 value?"}
    )


@dataclass
class FRBDemoParams(data_class.myDataClass):
    """FRB population demographics parameters."""
    source_evolution: int = field(
        default=0,
        metadata={
            "help": "Integer flag specifying the function used:\n"
            + "0: SFR^n; scaled Madau Dickinson rate to power n. Takes 1 argument: n;\n"
            + "1: (1+z)^(2.7n); power law; takes 1 argument: n;\n"
            + "2: power-law DTD; takes 3 arguments: slope pl_beta, min and max times td_min and td_max;\n"
            + "3: GC rate; takes no arguments;\n"
            + "4: Mixed GC and SFRD rate: takes 1 argument as fraction f of GC, SFR is 1-f;\n"
            + "5: lognormal DTD, takes 2 args: lognorm_tau and lognorm_sigma",
            "options": [0, 1, 2, 3, 4, 5],
        },
    )
    alpha_method: int = field(
        default=1,
        metadata={
            "help": "Integer flag specifying the nature of scaling. "
            + "0: spectral index interpretation: includes k-correction. Slower to update "
            + "1: rate interpretation: extra factor of (1+z)^alpha in source evolution",
            "options": [0, 1],
        },
    )
    sfr_n: float = field(
        default=1.77,
        metadata={
            "help": "scaling of FRB rate density with star-formation rate",
            "unit": "",
            "Notation": "n_{\\rm sfr}",
        },
    )
    lC: float = field(
        default=3.3249,
        metadata={"help": "log10 constant in number per Mpc^-3 day^-1 at z=0"},
    )
    pl_beta: float = field(
        default = -1.0,
        metadata={
            "help": "Power-law delay time distribution power-law index",
            "unit": "",
            "Notation": "\\beta_{dtd}",
        }
    )
    pl_tmin: float = field(
        default = 0.01,
        metadata={
            "help": "Power-law minimum delay time",
            "unit": "Gyr",
            "Notation": "t_{\\rm min}",
        }
    )
    pl_tmax: float = field(
        default = 14.0,
        metadata={
            "help": "Power-law maximum delay time. Universe age is ~13.8 Gyr",
            "unit": "Gyr",
            "Notation": "t_{\\rm max}",
        }
    )
    f_GC: float = field(
        default = 0.5,
        metadata={
            "help": "Fraction of FRBs from WD-WD merger at z=0",
            "unit": "",
        }
    )

    k_type: int = field(
        default = 0,
        metadata={
            "help": "Integer flag specifying assumption on number of CCSNe formed per unit stellar mass." + "0: single star only, k=0.00668 Msun^-1" + "1: binary, k=0.0128 Msun^-1",
            "options": [0,1],
        }
    )

    lognorm_tau: float = field(
        default = 1,
        metadata={
            "help": "Characteristic median delay time",
            "unit": "Gyr",
            "Notation": "\\tau_{\\rm lognorm}",
        }
    )

    lognorm_sigma: float = field(
        default = 0.3,
        metadata={
            "help": "Characteristic width of lognorm DTD",
            "unit": "",
            "Notation": "\\sigma_{\\rm lognorm}",
        }
    )


@dataclass
class RepeatParams(data_class.myDataClass):
    """Parameters for repeating FRB population modeling."""
    lRmin: float = field(
        default=-3.,
        metadata={'help': 'Minimum repeater rate',
                  'unit': 'day^-1',
                  'Notation': '$R_{\rm min}$',
                  })
    lRmax: float = field(
        default=1.,
        metadata={'help': 'Maximum repeater rate',
                  'unit': 'day^-1',
                  'Notation': '$R_{\rm max}$',
                  })
    Rgamma: float = field(
        default = -2.375,
        metadata={'help': 'differential index of repeater density',
                  'unit': '',
                  'Notation': '$\gamma_r$',
                  })
    RC: float = field(
        default = 1e-2,
        metadata={'help': 'Constant repeater density. Gets calculated by code.',
                  'unit': 'Repeaters / Mpc^-3',
                  'Notation': '$C_R$',
                  })
    RE0: float = field(
        default = 1.e39,
        metadata={'help': 'Energy at which rates are defined',
                  'unit': 'erg',
                  'Notation': '$E_R$',
                  })
                  
@dataclass
class MWParams(data_class.myDataClass):
    """Milky Way DM contribution parameters (ISM and halo)."""
    ISM: float = field(
        default=35.,
        metadata={'help': 'Assumed DM for the Galactic ISM',
                  'unit': 'pc cm$^{-3}$',
        })
    logu: bool = field(
        default=False,
        metadata={'help': 'Use log normal distributions for DMG values'}
    )
    sigmaDMG: float = field(
        default=0.0,
        metadata={'help': 'Fractional uncertainty in DM from Galactic ISM',
                  'unit': '',
        })
    sigmaHalo: float = field(
        default=15.0,
        metadata={'help': 'Uncertainty in DM from Galactic Halo',
                  'unit': 'pc cm$^{-3}$',
        })
    halo_method: int = field(
        default=0,
        metadata={'help': '0: Uniform halo' +
                          '1: Directionally dependent halo (Yamasaki and Totani 2020)' +
                          '2: Das+ 2021'
        })
    DMhalo: float = field(
        default=50.,
        metadata={'help': 'DM for the Galactic halo',
                  'unit': 'pc cm$^{-3}$',
                  'Notation': '{\\rm DM}_{\\rm halo}',
        })

@dataclass
class HostParams(data_class.myDataClass):
    """Host galaxy DM contribution distribution parameters."""
    lmean: float = field(
        default=2.16,
        metadata={
            "help": "$\log_{10}$ mean of DM host contribution in pc cm$^{-3}$",
            "unit": "pc cm$^{-3}$",
            "Notation": "\mu_{\\rm host}",
        },
    )
    lsigma: float = field(
        default=0.51,
        metadata={
            "help": "$\log_{10}$ sigma of DM host contribution in pc cm$^{-3}$",
            "unit": "pc cm$^{-3}$",
            "Notation": "\sigma_{\\rm host}",
        },
    )
    n_z: float = field(
        default=0.0,
        metadata={
            "help": "power-law index for redshift evolution of host DM contribution. DM_host(z) = DM_host(z=0) * (1+z)^n_z.",
            "unit": "dimensionless",
            "Notation": "n_z",
        },
    )


@dataclass
class IGMParams(data_class.myDataClass):
    """Intergalactic medium parameters for cosmic DM distribution."""
    logF: float = field(
        default=np.log10(0.32),
        metadata={
            "help": "logF parameter in DM$_{\\rm cosmic}$ PDF for the Cosmic web",
            "unit": "",
            "Notation": "$\log_{10} F$",
        },
    )


@dataclass
class WidthParams(data_class.myDataClass):
    """FRB intrinsic width distribution parameters."""
    WidthFunction: int = field(
        default=2,
        metadata={
            "help": "ID of function to describe width distribution. 0: log-constant, 1:log-normal, 2: half-lognormal",
            "unit": "",
            "Notation": "",
        },
    )
    Wmethod: int = field(
        default=2, 
        metadata={'help': "Code for width method. 0: ignore it (all 1ms), 1: intrinsic lognormal, 2: include scattering, 3: scat & z-dependence, 4: specific FRB", 
                  'unit': '', 
                  'Notation': '',
                  })
    Wlogmean: float = field(
        default=-0.29,
        metadata={
            "help": "$\log_{10}$ mean of intrinsic width distribution in ms",
            "unit": "ms",
            "Notation": "\mu_{w}",
        },
    )
    Wlogsigma: float = field(
        default=0.65,
        metadata={
            "help": "$\log_{10}$ sigma of intrinsic width distribution in ms",
            "unit": "ms",
            "Notation": "\sigma_{w}",
        },
    )
    Wthresh: int = field(
        default=0.5,
        metadata={
            "help": "Starting fraction of intrinsic width for histogramming",
            "unit": "",
            "Notation": "w_{\\rm min}",
        },
    )
    WNbins: int = field(
        default=12,
        metadata={"help": "Number of bins for FRB width distribution", "unit": ""},
    )
    WNInternalBins: int = field(
        default=10000,
        metadata={
            "help": "Number of internal bins to use for calculation purposes in numerical estimates of the width distribution",
            "unit": "",
            "Notation": "",
        },
    )
    WMin: int = field(
        default=0.01,
        metadata={"help": "Minimum width value to model", "unit": "ms"},
    )
    WMax: int = field(
        default=100,
        metadata={"help": "Maximum width value to model", "unit": "ms"},
    )


@dataclass
class ScatParams(data_class.myDataClass):
    """Scattering timescale distribution parameters."""
    ScatFunction: int = field(
        default=2,
        metadata={
            "help": "Which scattering function to use. 0: log-constant. 1: lognormal. 2: half log-normal",
            "unit": "",
            "Notation": "",
        },
    )
    Slogmean: float = field(
        default=-1.3,
        metadata={
            "help": "Mean of log-scattering distribution at 600\,Mhz",
            "unit": "ms",
            "Notation": "\log \mu_{s}",
        },
    )
    Slogsigma: float = field(
        default=0.2,
        metadata={
            "help": " Standard deviation of log-scattering distribution at 600\,MHz ",
            "unit": "ms",
            "Notation": "\log \sigma_{s}",
        },
    )
    Smaxsigma: float = field(
        default=3.,
        metadata={
            "help": " Multiple of the Slogsigma out to which to model the width distribution ",
            "unit": "",
            "Notation": "N_{\sigma_{s}}",
        },
    )
    Sfnorm: float = field(
        default=1000,
        metadata={
            "help": "Frequency of scattering width",
            "unit": "MHz",
            "Notation": "\\nu_{\\tau}",
        },
    )
    Sfpower: float = field(
        default=-4.0,
        metadata={
            "help": "Power-law scaling with frequency, nu^lambda",
            "unit": "",
            "Notation": "\lambda",
        },
    )
    ScatDist: int = field(
        default=2,
        metadata={
            "help": "Method for describing scattering distribution. 0 log uniform, 1 is lognormal, 2 upper lognormal",
            "unit": "",
            "Notation": "",
        },
    )
    Sbackproject: bool = field(
        default=False,
        metadata={
            "help": "If TRUE, calculate internal arrays to estimate p(tau|w,DM,z)",
            "unit": "",
            "Notation": "",
        },
    )


@dataclass
class EnergeticsParams(data_class.myDataClass):
    """FRB energy/luminosity function parameters."""
    lEmin: float = field(
        default=30.0,
        metadata={
            "help": "$\log_{10}$ of minimum FRB energy ",
            "unit": "erg",
            "Notation": "\\log_{10} E_{\\rm min}",
        },
    )
    lEmax: float = field(
        default=41.84,
        metadata={
            "help": "$\log_{10}$ of maximum FRB energy",
            "unit": "erg",
            "Notation": "\\log_{10} E_{\\rm max}",
        },
    )
    alpha: float = field(
        default=1.54,
        metadata={
            "help": "power-law index of frequency dependent FRB rate, $R \sim \\nu^\\alpha$",
            "unit": "",
            "Notation": "\\alpha",
        },
    )
    gamma: float = field(
        default=-1.16,
        metadata={
            "help": "slope of luminosity distribution function; gamma1 for a broken power law",
            "unit": "",
            "Notation": "\gamma",
        },
    )
    gamma2: float = field(
        default=-2.0,
        metadata={
            "help": "second slope of a broken power law, or Schechter-segment shape index for a broken-Schechter function",
            "unit": "",
            "Notation": "\\gamma_2",
        },
    )
    gamma3: float = field(
        default=-3.0,
        metadata={
            "help": "highest-energy slope of a doubly-broken power-law luminosity function",
            "unit": "",
            "Notation": "\\gamma_3",
        },
    )
    lEb: float = field(
        default=40.0,
        metadata={
            "help": "$\\log_{10}$ of the break energy for a broken power law or broken-Schechter function",
            "unit": "erg",
            "Notation": "\\log_{10} E_{\\rm b}",
        },
    )
    lEb2: float = field(
        default=41.0,
        metadata={
            "help": "$\\log_{10}$ of the second break energy for a doubly-broken power law",
            "unit": "erg",
            "Notation": "\\log_{10} E_{\\rm b,2}",
        },
    )
    luminosity_function: int = field(
        default=2,
        metadata={
            "help": "luminosity function applied (0=power-law, 1=gamma, 2=spline+gamma, 3=gamma+linear+log10, 4=broken power-law, 5=doubly-broken power-law, 6=broken-Schechter)",
        },
    )


class State(data_class.myData):
    """Central configuration object containing all model parameters.

    The State class aggregates all parameter dataclasses into a single object
    that is passed to Grid, Survey, and other components. It provides dictionary-like
    access to parameter groups and methods for updating parameters.

    Attributes
    ----------
    analysis : AnalysisParams
        Analysis-level settings.
    cosmo : CosmoParams
        Cosmological parameters.
    FRBdemo : FRBDemoParams
        FRB population parameters.
    rep : RepeatParams
        Repeater parameters.
    MW : MWParams
        Milky Way parameters.
    host : HostParams
        Host galaxy parameters.
    IGM : IGMParams
        IGM parameters.
    width : WidthParams
        Width distribution parameters.
    scat : ScatParams
        Scattering parameters.
    energy : EnergeticsParams
        Energy function parameters.

    Example
    -------
    >>> state = State()
    >>> state.cosmo.H0
    67.66
    >>> state['cosmo'].H0  # Dictionary-style access
    67.66
    >>> state.update_param('gamma', -1.5)
    """

    def __init__(self):
        self.set_dataclasses()
        self.set_params()

    def set_dataclasses(self):
        """Initialize all parameter dataclass instances with defaults."""
        self.scat = ScatParams()
        self.width = WidthParams()
        self.MW = MWParams()
        self.analysis = AnalysisParams()
        self.FRBdemo = FRBDemoParams()
        self.cosmo = CosmoParams()
        self.host = HostParams()
        self.IGM = IGMParams()
        self.energy = EnergeticsParams()
        self.rep = RepeatParams()
        self.photo=PhotometricParams()

    def update_param(self, param: str, value):
        """Update a single parameter by name.

        Automatically finds which dataclass contains the parameter and
        updates it. Handles special cases like H0 updating Omega_b.

        Parameters
        ----------
        param : str
            Parameter name (e.g., 'H0', 'gamma', 'lEmax').
        value : any
            New value for the parameter.
        """
        # print(self.params)
        DC = self.params[param]
        setattr(self[DC], param, value)
        # Special treatment
        if DC == "cosmo" and param == "H0":
            if self.cosmo.fix_Omega_b_h2:
                self.cosmo.Omega_b = (
                    self.cosmo.Omega_b_h2 / (self.cosmo.H0 / 100.0) ** 2
                )

    def set_astropy_cosmo(self, cosmo):
        """Import cosmological parameters from an astropy Cosmology object.

        Parameters
        ----------
        cosmo : astropy.cosmology.Cosmology
            Astropy cosmology object (e.g., Planck18, WMAP9).
        """
        self.cosmo.H0 = cosmo.H0.value
        self.cosmo.Omega_lambda = cosmo.Ode0
        self.cosmo.Omega_m = cosmo.Om0
        self.cosmo.Omega_b = cosmo.Ob0
        self.cosmo.Omega_b_h2 = cosmo.Ob0 * (cosmo.H0.value / 100.0) ** 2
        return

################################################################################
@dataclass
class PhotometricParams(data_class.myDataClass):
    
    smearing:bool =field(default=False)

    sigma:float =field(default=0.035)

    sigma_width:int =field(default=6)
