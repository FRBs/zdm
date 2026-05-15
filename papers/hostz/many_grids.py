from astropy.cosmology import Planck18
#from zdm.zdm import cosmology as cos
#from zdm.zdm import misc_functions
from zdm.zdm import parameters
from zdm.zdm import figures
#from zdm import survey
from zdm.zdm import pcosmic
#from zdm import iteration as it
from zdm.zdm import loading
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
from zdm.zdm import iteration as it
import emcee
import corner
import sys
from zdm.zdm import MCMC_for_slices

delta_mus = 0.1
delta_n_zs = 0.1
delta_Hos = 0.5
delta_logFs = 0.2

mus = np.arange(1.5, 2.4, delta_mus)
n_zs = np.arange(0.0, 2.5, delta_n_zs)
Hos = np.arange(67., 71, delta_Hos)
logFs = np.arange(-1., -0.18, delta_logFs)


#mus = np.array([1.6, 2.2])
#n_zs = np.array([0.0, 1.5])
#Hos = np.array([65, 71])
#print (len(mus))
#print (len(n_zs))
#print (len(Hos))
#print (len(logFs))
#print (len(mus)*len(n_zs)*len(Hos)*len(logFs), "total number of grids to compute")
#kljasd

sdir = '/Users/lmasriba/FRBs/zdm/zdm/data/Surveys'

#surveys = ['DSA', 'CRAFT_ICS_1300']



surveys = ["CRAFT_ICS_892","CRAFT_ICS_1632"]

param_dict={'sfr_n': 0.21, 'alpha': 0.11, 'lsigma': 0.42, 'lEmax': 41.37, 
                'lEmin': 39.47, 'gamma': -1.04,  'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0}


filename = "nz_mu_H0_logF_likelihood_two_crafts_new_limits.txt"




def set_state(nz, mu, ho, loF):
    """
    Initializes the state with the given power-law index, host mean value and H0.
    """
    state = parameters.State()
    state.set_astropy_cosmo(Planck18)
    state.update_params(param_dict)
    params = {'n_z': nz, 'lmean': mu, 'H0': ho, 'logF': loF}
    state.update_params(params)
    return state


def creategrid(state,sur=surveys):
    # creates a grid object with the given state parameters
    survs, grids = loading.surveys_and_grids(init_state=state, survey_names = sur,   
        repeaters=False, sdir=sdir)
    return survs,grids


def compute_likelihood(surv, grit):
    # computes the likelihood for the given state parameters and survey/grid
    valid = np.asarray(surv.DMEGs) > 0

    # Keep only entries with positive DMEGs across survey arrays
    for attr, value in vars(surv).items():
        if isinstance(value, np.ndarray) and value.shape[0] == valid.shape[0]:
            setattr(surv, attr, value[valid])

    if hasattr(surv, "NFRB"):
        surv.NFRB = int(np.sum(valid))
    like = it.get_log_likelihood(grit, surv)
    return like


def info_filename(nz, mu, ho, loF, like1, like2=None, filena=None):
    # writes the likelihood information to the nz_mu_H0_logF_likelihood.txt without deleting previous information
    with open(filena, "a") as f:
            f.write(f"{nz}\t{mu}\t{ho}\t{loF}\t{like1}\t{like2}\n")
    return 


def save_grids(survs, grids, nz, mu=None, ho=None, loF=None, filena=None):
    # computes the likelihoods for each survey and grid
    likes = [compute_likelihood(surv, grit) for surv, grit in zip(survs, grids)]
    if len(likes) == 1:
        like2 = None
        like1 = likes[0]
    else:
        like1, like2 = likes
    # saves the grids to a file for later use
    #np.savez("grid"+str(nz)+"_"+str(mu)+"_"+str(ho)+".npz", surveys=survs, grids=grids, loglikes=likes)
    # writes the likelihood information to the nz_mu_H0_logF_likelihood.txt
    info_filename(nz, mu, ho, loF, like1, like2, filena=filena)
    return

def create_many_grids():
    # loops through the parameter space and creates grids for each combination of parameters
    for nz in n_zs:
        for mu in mus:
            for ho in Hos:
                for loF in logFs:
                    state = set_state(nz, mu, ho, loF)
                    surs, grids = creategrid(state)
                    save_grids(surs, grids, nz, mu, ho, loF, filena=filename)

def create_many_grids_with_MCMC():
    # loops through the parameter computes likelihoods for each combination of parameters
    for nz in n_zs:
        for mu in mus:
            for ho in Hos:
                for loF in logFs:
                    state = set_state(nz, mu, ho, loF)


                    tot, indiv =  MCMC_for_slices.calc_log_posterior([nz, mu, ho, loF], state=state, params={'n_z': {'min': 0.0, 'max': 2.2}, 
                            'lmean': {'min': 1.4, 'max': 2.4}, "H0": {'min': 65.0, 'max': 71.0}, "logF": {'min': -2.0, 'max': -0.1}}, 
                            surveys_sep = [["DSA", "CRAFT_ICS_1300"]], Pn=False, pNreps=False, ptauw=False,
                            log_halo=False, lin_host=False, ind_surveys=True, g0info=None)
                    info_filename(nz, mu, ho, loF, indiv[0], indiv[1], filena="likelihoods_MCMC.txt")


def create_meer_frbs_mcmc():

    """ 
    Creates 5000 FRBs from the MeerTRAP grid with SNR > 8.5  and saves their DM, z, b, w and SNR values to a file.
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
        sys.exit("One or both of the MeerTRAPcoherent files are missing. Please ensure both files are present before running the script.")
        return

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
    # defines the prior for the parameters
    if 0.0  < p[0] < 2.2 and 1.8 < p[1] < 2.4 :
        return 0.0
    return -np.inf

def get_grid(nz, mu, file):
    # gets the grid for the given parameters
        data = np.loadtxt(file, usecols=(0, 1, 4))
        for row in data:
            if row[0] == nz and row[1] == mu:
                return row[2]
        return None

def log_probability(theta, file):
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
    return lp + log




def run_mcmc(tmp_file):
    # main function to run the MCMC sampling

    nwalkers = 16
    ndim = 2
    pos = np.array([np.random.uniform(0.0, 2.2, nwalkers), np.random.uniform(1.8, 2.4, nwalkers)]).T


    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability, args=(tmp_file,))
    sampler.run_mcmc(pos, 2000, progress=False)
    return sampler, ndim

def plot_chain(sampler, dims):
    # plots the MCMC chains for each parameter
    fig, axes = plt.subplots(dims, figsize=(10, 10), sharex=True)
    labels = [ "$n_z$", "$\mu$"]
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
    tau = sampler.get_autocorr_time()
    print(f"Autocorrelation time: {tau}")
    print(f"Mean acceptance fraction: {np.mean(sampler.acceptance_fraction)}")

def corner_plot(flat_samples):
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
        sys.exit("MeerTRAPcoherent.ecsv and/or MeerTRAPcoherent_iterat.ecsv not found.")
        return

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
    np.savez("mcmc_meer_1.npz", sixteen=sixteen, median=median, eightyfour=eightyfour)
    # save the median and posterior

def sample_and_mcmc():
    """ 
    sample and run mcmc each time step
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
            sys.exit("One or both of the MeerTRAP files are missing. Please ensure both files are present before running the script.")
            return

        para={'sfr_n': 0.21, 'alpha': 0.11, 'lmean': 2., 'lsigma': 2.18, 'lEmax': 41.37, 
                    'lEmin': 39.47, 'gamma': -1.04, 'H0': 67.0, 'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                    'lC': -7.61, 'min_lat': 0.0, 'n_z': 1.0, 'logF': -0.43}
        
        param_sampl={'sfr_n': 0.21, 'alpha': 0.11,  'lEmax': 41.37, 
                'lEmin': 39.47, 'gamma': -1.04,  'H0': 67.0, 'halo_method': 0, 'sigmaDMG': 0.0, 'sigmaHalo': 0.0,
                'lC': -7.61, 'min_lat': 0.0, 'logF': -0.43}
        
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
            sys.exit("MeerTRAPcoherent.ecsv and/or MeerTRAPcoherent_iterat.ecsv not found.")
            return

        # creates grids for the MeerTRAP survey for a range of parameters
        nz_arr = np.arange(0.0, 2.2, 0.1)
        mus = np.arange(1.4, 2.4, delta_mus)

        # build the observed FRBs 
    
        dm_all = dmx
        snr_all = snrs
        z_all = zs
        w_all = ws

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
    np.savez("mcmc_meer_1.npz", sixteen=sixteen, median=median, eightyfour=eightyfour)
    # save the median and posterior