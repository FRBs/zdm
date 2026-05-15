"""
Evaluates the likelihood of a slice through n_z for various surveys
"""

import argparse
import numpy as np
import os

from zdm.zdm import figures
from zdm.zdm import iteration as it

from zdm.zdm import parameters
from zdm.zdm import repeat_grid as zdm_repeat_grid
from zdm.zdm import MCMC_for_slices
from zdm.zdm import survey
from zdm.zdm import states
from astropy.cosmology import Planck18

from numpy import random
import matplotlib.pyplot as plt
import time
 
def main():
    """
    run with:
    python run_nz_slice.py -n 20 --min=0.0 --max=2.0 -f  DSA
    
    """
    t0 = time.time()
    parser = argparse.ArgumentParser()
    #parser.add_argument(dest='param',type=str,help="Parameter to do the slice in")
    parser.add_argument('--min',type=float,help="Min value")
    parser.add_argument('--max',type=float,help="Max value")
    parser.add_argument('-f', '--files', default=None, nargs='+', type=str, help="Survey file names")
    parser.add_argument('-n',dest='n',type=int,default=50,help="Number of values")   
    # parser.add_argument('-r',dest='repeaters',default=False,action='store_true',help="Surveys are repeater surveys")  
    parser.add_argument('--mu', type=float, default='0.0', help="Parameter to slice through") 
    parser.add_argument('--nz', type=float, default='0.0', help="Parameter to slice through")
    parser.add_argument('--arrayname', type=str, default=None, help="Array name likelihoods")
    parser.add_argument('--it', type=int, default=0, help="Iteration number for mu array")
    args = parser.parse_args()


    # Load existing array if it exists
    if args.arrayname is not None:
        arrayfile = str(args.arrayname)+".npz"
        if os.path.exists(arrayfile):
            print(f"Loading array from {arrayfile}")
            l_array = np.load(arrayfile)['arr_0']
        else:
            l_array = np.zeros((20,10),dtype=float)


    vals = np.linspace(args.min, args.max, args.n)

    # Set state
    param_dict={'sfr_n': 0.21, 'alpha': 0.11, 'lmean': args.mu, 'lsigma': 0.42, 'lEmax': 41.37, 'logF': -0.43,
                'lEmin': 39.47, 'gamma': -1.04, 'H0': 68, 'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0, 'n_z': args.nz}

    state = parameters.State()
    state.set_astropy_cosmo(Planck18)
    state.update_params(param_dict)
    
    grid_params = {}
    grid_params['dmmax'] = 10000.0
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

    ll_lists = []
    for val in vals:
        #print("val:", val)
        param = {"n_z": {'min': -np.inf, 'max': np.inf}}
        ll=0
        ll_list=[]
        sll, sll_list = MCMC_for_slices.calc_log_posterior([val], state, param,[surveys,[]], grid_params, ind_surveys=True)#,psnr=True)
        
        ll_lists.append(sll_list)
        
    
    ll_lists = np.asarray(ll_lists)
    #print ("Arguments slice:")
    #print ( args.nz)
    #print (ll_lists)
    #print (vals)
    

    #np.save(outdir+"ll_lists.npy",ll_lists)
    #np.save(outdir+"nzvals.npy",vals)

    
    #plt.figure()
    #plt.clf()

    llsum = np.zeros(ll_lists.shape[0])
    #for i in range(len(surveys)):
    #   s = surveys[i]
    lls = ll_lists[:,0]
        
    lls[lls < -1e10] = -np.inf
    lls[np.argwhere(np.isnan(lls))] = -np.inf
        
    llsum += lls

    if args.arrayname is not None:
        l_array[:,args.it] += llsum
        np.savez(str(args.arrayname)+".npz", l_array)


    """
    print("llsum", llsum)

    # plt.figure()
    # plt.clf()
    plt.plot(vals, lls, label=s.name)
    plt.xlabel("$n_z$")
    plt.ylabel('log likelihood')
    # plt.savefig(os.path.join(outdir, s.name + ".pdf"))
    
    print(vals)
    print(llsum)
    peak=vals[np.argwhere(llsum == np.max(llsum))[0]]
    print("peak", peak)
    plt.axvline(peak)
    plt.legend()
    #plt.savefig(outdir + args.param + ".pdf")
    plt.show()

    # llsum = llsum - np.max(llsum)
    # llsum[llsum < -1e10] = -np.inf
    plt.figure()
    plt.clf()
    plt.plot(vals, llsum, label='Total')
    plt.axvline(peak)
    # plt.plot(vals, llsum2)
    plt.xlabel("$n_z$")
    plt.ylabel('log likelihood')
    plt.legend()
    plt.show()
    klasdfa
    """
#==============================================================================
"""
Function: commasep
Date: 23/08/2022
Purpose:
    Turn a string of variables seperated by commas into a list

Imports:
    s = String of variables

Exports:
    List conversion of s
"""
def commasep(s):
    return list(map(str, s.split(',')))

#==============================================================================

main()
