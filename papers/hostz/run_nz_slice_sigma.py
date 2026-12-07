"""
Evaluate the likelihood along a slice through n_z for a survey.

The host-galaxy DM contribution is modelled as a lognormal whose median
scales with redshift as DM_host ∝ (1+z)^n_z. This is the counterpart of
``run_nz_slice.py`` that varies the lognormal width instead of the mean: for
a fixed host lognormal width ``lsigma`` (passed as ``--mu``; ``lmean`` is
fixed at 2.18) this script evaluates the
log10-likelihood of the survey(s) at ``-n`` values of n_z between ``--min``
and ``--max`` and stores the result as one column of a 2D array.

Usage
-----
Example::

    python run_nz_slice_sigma.py -n 20 --min=-2.2 --max=5.2 --mu 0.1 --nz 1.0 \\
        -f CRAFT_ICS_1300 --arrayname CRAFT_zmin_0_zmax_0_nz_1_nfrbs_1000_sig_h --it 0

and repeat with ``--mu`` = 0.1, 0.3, ..., 1.3 and ``--it`` = 0, 1, ..., 6 to
fill the (n_z, sigma) grid used by ``plotstuff_sigma.py``.

Input files
-----------
``<survey>.ecsv`` in the current directory (``-f``; survey file names
without extension, loaded with ``sdir="./"``).

Output files
------------
``<arrayname>.npz``
    Single array ``arr_0`` of shape (n_nz, n_sigma) = (20, 7) of log10
    likelihoods; axis 0 = n_z (``np.linspace(-2.2, 5.2, 20)`` in the paper
    runs, so ``-n`` must be 20), axis 1 = sigma_host
    (``np.arange(0.1, 1.5, 0.2)``). Each run writes/accumulates its n_z slice
    into column ``--it``. If the file already exists it is loaded and the new
    slice is added to it.

The directory ``nz/`` is also created (it is not written to at present).
"""

import argparse
import numpy as np
import os

# CHANGED (2026-12-06): removed unused imports (zdm.zdm.figures, iteration,
# repeat_grid, states, numpy.random, matplotlib.pyplot).
from zdm.zdm import parameters
from zdm.zdm import MCMC_for_slices
from zdm.zdm import survey
from astropy.cosmology import Planck18

import time


def main():
    """
    Evaluate the survey log-likelihood along n_z and store it in an array.

    Parses the command-line arguments (see the module docstring), sets up
    the model state (Planck18 cosmology, fixed population parameters with
    ``lmean = 2.18``, ``lsigma = --mu`` and ``n_z = --nz``), loads the surveys, evaluates the
    log-likelihood at each n_z value with
    ``MCMC_for_slices.calc_log_posterior`` and, if ``--arrayname`` is given,
    adds the result to column ``--it`` of ``<arrayname>.npz``.

    Run with, e.g.::

        python run_nz_slice_sigma.py -n 20 --min=0.0 --max=2.0 -f  DSA
    """
    t0 = time.time()
    parser = argparse.ArgumentParser()
    #parser.add_argument(dest='param',type=str,help="Parameter to do the slice in")
    parser.add_argument('--min',type=float,help="Minimum n_z value of the slice")
    parser.add_argument('--max',type=float,help="Maximum n_z value of the slice")
    parser.add_argument('-f', '--files', default=None, nargs='+', type=str, help="Survey file names (without .ecsv; read from the current directory)")
    parser.add_argument('-n',dest='n',type=int,default=50,help="Number of n_z values in the slice (must match the array's first dimension, 20)")
    # parser.add_argument('-r',dest='repeaters',default=False,action='store_true',help="Surveys are repeater surveys")
    parser.add_argument('--mu', type=float, default='0.0', help="Host lognormal width lsigma (sigma_host) held fixed for this slice (named --mu for consistency with run_nz_slice.py)")
    parser.add_argument('--nz', type=float, default='0.0', help="Initial n_z value in the state (overwritten along the slice)")
    parser.add_argument('--arrayname', type=str, default=None, help="Output array name; likelihoods are stored in <arrayname>.npz")
    parser.add_argument('--it', type=int, default=0, help="Column of the array (index of the sigma value) to fill")
    args = parser.parse_args()

    # Load existing array if it exists
    # TODO (review 2026-12-06): if <arrayname>.npz exists it is loaded and the new slice is
    # added to it (`+=` below), so re-running an existing configuration silently adds onto
    # the old log-likelihoods; with several realisations they are summed (equivalent to
    # N x nfrbs FRBs), not averaged.
    if args.arrayname is not None:
        arrayfile = str(args.arrayname)+".npz"
        if os.path.exists(arrayfile):
            print(f"Loading array from {arrayfile}")
            l_array = np.load(arrayfile)['arr_0']
        else:
            l_array = np.zeros((20,7),dtype=float)

    # n_z values of the slice
    vals = np.linspace(args.min, args.max, args.n)

    # Set state
    param_dict={'sfr_n': 0.21, 'alpha': 0.11, 'lmean': 2.18, 'lsigma': args.mu, 'lEmax': 41.37, 'logF': -0.49,
                'lEmin': 39.47, 'gamma': -1.04, 'H0': 67.0, 'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0, 'n_z': args.nz, 'ISM':0.0, 'DMhalo':0.0, 'sigmaHalo':0.0}

    state = parameters.State()
    state.set_astropy_cosmo(Planck18)
    state.update_params(param_dict)

    # z-DM grid definition
    grid_params = {}
    grid_params['dmmax'] = 7000.0
    grid_params['ndm'] = 1400
    grid_params['nz'] = 500
    ddm = grid_params['dmmax'] / grid_params['ndm']
    dmvals = (np.arange(grid_params['ndm']) + 1) * ddm

    # Initialise surveys
    surveys = []
    if args.files is not None:
        for survey_name in args.files:
            print("Loading survey ",survey_name)
            s = survey.load_survey(survey_name, state, dmvals,sdir="./")
            surveys.append(s)

    # state.update_param('halo_method', 1)
    # state.update_param(args.param, vals[0])

    outdir = 'nz/'
    if not os.path.exists(outdir):
        os.makedirs(outdir)

    # Log-likelihood of each survey at each n_z value
    ll_lists = []
    for val in vals:
        param = {"n_z": {'min': -np.inf, 'max': np.inf}}
        ll=0
        ll_list=[]
        sll, sll_list = MCMC_for_slices.calc_log_posterior([val], state, param,[surveys,[]], grid_params, ind_surveys=True)#,psnr=True)

        ll_lists.append(sll_list)

    ll_lists = np.asarray(ll_lists)

    #np.save(outdir+"ll_lists.npy",ll_lists)
    #np.save(outdir+"nzvals.npy",vals)

    #plt.figure()
    #plt.clf()

    # Clean up the log-likelihoods: very negative values and NaNs -> -inf
    # TODO (review 2026-12-06): only ll_lists[:,0] (the first survey) is used; any further
    # surveys given with -f are ignored.
    llsum = np.zeros(ll_lists.shape[0])
    #for i in range(len(surveys)):
    #   s = surveys[i]
    lls = ll_lists[:,0]

    lls[lls < -1e10] = -np.inf
    lls[np.argwhere(np.isnan(lls))] = -np.inf

    llsum += lls

    # Accumulate into column --it of the output array and save
    if args.arrayname is not None:
        l_array[:,args.it] += llsum
        np.savez(str(args.arrayname)+".npz", l_array)

    # CHANGED (2026-12-06): the old disabled plotting code below was a bare triple-quoted
    # string (ending in the crash token `klasdfa`); turned into comments, kept for reference.
    # print("llsum", llsum)
    #
    # # plt.figure()
    # # plt.clf()
    # plt.plot(vals, lls, label=s.name)
    # plt.xlabel("$n_z$")
    # plt.ylabel('log likelihood')
    # # plt.savefig(os.path.join(outdir, s.name + ".pdf"))
    #
    # print(vals)
    # print(llsum)
    # peak=vals[np.argwhere(llsum == np.max(llsum))[0]]
    # print("peak", peak)
    # plt.axvline(peak)
    # plt.legend()
    # #plt.savefig(outdir + args.param + ".pdf")
    # plt.show()
    #
    # # llsum = llsum - np.max(llsum)
    # # llsum[llsum < -1e10] = -np.inf
    # plt.figure()
    # plt.clf()
    # plt.plot(vals, llsum, label='Total')
    # plt.axvline(peak)
    # # plt.plot(vals, llsum2)
    # plt.xlabel("$n_z$")
    # plt.ylabel('log likelihood')
    # plt.legend()
    # plt.show()


#==============================================================================
# CHANGED (2026-12-06): the module-level string describing commasep was moved into its
# docstring.
def commasep(s):
    """
    Turn a string of variables separated by commas into a list.

    Not used by this script (kept as a helper). Written 23/08/2022.

    Parameters
    ----------
    s : str
        String of variables separated by commas.

    Returns
    -------
    list of str
        List conversion of ``s``.
    """
    return list(map(str, s.split(',')))

#==============================================================================

# CHANGED (2026-12-06): wrapped the bare `main()` call in `if __name__ == "__main__":`.
if __name__ == "__main__":
    main()
