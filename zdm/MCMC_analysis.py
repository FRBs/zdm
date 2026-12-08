"""
This file contains routines for analysing MCMC results

Routines here were written by Jordan Hoffmann

"""


import numpy as np
from matplotlib import pyplot as plt

# Here are different plotting functions

def plot_walkers(samples,labels,outfile,burnin=None,legend=True,xlim=None,truths=None):
    """
    Puts all walkers from all samples on one plot
    If you want different samples per plot, call this function
    multiple times
    
    
    Args:
        
        outfile (string): name of outfile to print to
        burnin (int): length of initial burnin to discard
        legend (bool): Plot legend or not
        xlim (None or [xmin,xmax] flots): apply x limit, to zoom in for
                    visibility purposes
    """
    plt.rcParams['font.size'] = 16
    # get the number of parameters
    fig, axes = plt.subplots(len(labels), 1, figsize=(20,30), sharex=True)
    #plt.title("Sample: " + filenames[j])
    maxsize=0
    for j,sample in enumerate(samples):
        
        for i,ax in enumerate(axes):
            for k in range(sample.shape[1]):
                if burnin is None:
                    ax.plot(sample[:,k,i], '.-', label=str(k))
                    size=sample[:,k,i].size
                    if size > maxsize:
                        maxsize = size
                else:
                    ax.plot(sample[burnin[j]:,k,i], '.-', label=str(k))
                    size=sample[burnin[j]:,k,i].size
                    if size > maxsize:
                        maxsize = size
                        
            ax.set_ylabel(labels[i])
            if xlim is not None:
                ax.set_xlim(xlim[0],xlim[1])
        axes[-1].set_xlabel("Step number")
        if legend:
            axes[-1].legend()
    
    # adds truths
    if truths is not None:
        for i,ax in enumerate(axes):
            ax.plot([0,maxsize],[truths[i],truths[i]],linewidth=2,color="black",linestyle="--")
            
    plt.tight_layout()
    plt.savefig(outfile)
    plt.close()  

def plot_autocorrelations(samples,opfile):
    """
    Plot the autocorrelation time to estimate the burnin
    Do this once bad walkers have been discarded.
    To be done: proper explanation of what this routine is doing
    """
    burnin = []
    fig, ax = plt.subplots(1,1,figsize=(8,6))
    for isample,sample in enumerate(samples):
        # Compute the estimators for a few different chain lengths
        N = np.exp(np.linspace(np.log(10), np.log(sample.shape[0]), 10)).astype(int)
        new = np.empty(len(N))
        for i, n in enumerate(N):
            new[i] = autocorr(sample[:, :n, 0].T)
    
        # Plot the comparisons
        
        ax.loglog(N, new, "o-", label="new")
        ylim = ax.get_ylim()
        ax.plot(N, N / 50.0, "--k", label=r"$\tau = N/50$")
        ax.set_ylim(ylim)
        ax.legend(fontsize=14);

        burnin.append(int(1.5*new[-1]))
    
    ax.set_xlabel("number of samples, $N$")
    ax.set_ylabel(r"$\tau$ estimates")
    plt.tight_layout()
    plt.savefig(opfile)
    plt.close()


# # Implement burnin and change priors
# 
# - Changes prior to discard samples outside the specified prior range
# - Implements the burnin using either the predefined burnin or a constant specified

# Enforce more restrictive priors on a parameter
# get rid of burnin first!
def change_priors(sample, param_num, max=np.inf, min=-np.inf):

    condition = np.logical_and(sample[:,param_num] > min, sample[:,param_num] < max)
    good_idxs = np.flatnonzero(condition)

    return sample[good_idxs, :]

# Here we present different methods to get the burnin from
# https://emcee.readthedocs.io/en/stable/tutorials/autocorr/#a-more-realistic-example
# however we note that in actuality it is generally easier and more useful to specify
# burnin=200 or something similar which is done further below.

def next_pow_two(n):
    i = 1
    while i < n:
        i = i << 1
    return i

def autocorr_func_1d(x, norm=True):
    x = np.atleast_1d(x)
    if len(x.shape) != 1:
        raise ValueError("invalid dimensions for 1D autocorrelation function")
    n = next_pow_two(len(x))

    # Compute the FFT and then (from that) the auto-correlation function
    f = np.fft.fft(x - np.mean(x), n=2 * n)
    acf = np.fft.ifft(f * np.conjugate(f))[: len(x)].real
    acf /= 4 * n

    # Optionally normalize
    if norm and acf[0] != 0:
        acf /= acf[0]

    return acf

# Automated windowing procedure following Sokal (1989)
def auto_window(taus, c):
    m = np.arange(len(taus)) < c * taus
    if np.any(m):
        return np.argmin(m)
    return len(taus) - 1

def autocorr(y, c=5.0):
    f = np.zeros(y.shape[1])
    for yy in y:
        f += autocorr_func_1d(yy)
    f /= len(y)
    taus = 2.0 * np.cumsum(f) - 1.0
    window = auto_window(taus, c)
    return taus[window]



# - Discards any walkers that do not converge
# Reject walkers with bad autocorrelation values
def auto_corr_rej(samples, burnin=0):
    good_samples = []

    # Loop through each sample and generate a list of good walkers and bad walkers
    for j,sample in enumerate(samples): 
        # burnin=200
        good_walkers = []
        bad_walkers = []


        # for i in range(sample.shape[1]):
        #     # if np.all(sample[burnin:burnin+30,i,0] == sample[burnin,i,0]):
        #     if ( np.std(sample[burnin:burnin+30,i,0] ) )
        #         bad_walkers.append(i)
        #     else:
        #         good_walkers.append(i)

        # Loop through each walker in the current sample
        for i in range(sample.shape[1]):
            bad = False

            # Loop through each parameter for the walker
            for k in range(sample.shape[2]):

                # If any of the parameters have a bad autocorrelation function then set as a bad walker
                acf = autocorr_func_1d(sample[burnin:,i,k], norm=False)
                if np.max(acf) < 1e-10:
                    bad = True
                    break

            if bad:
                bad_walkers.append(i)
            else:
                good_walkers.append(i)


        print("Discarded walkers for sample " + str(j) + ": " + str(bad_walkers))

        # Add the new sample with the bad walkers discarded to the good_samples list
        good_samples.append(sample[burnin:,good_walkers,:])

    return good_samples

# Reject walkers with small standard deviations
def std_rej(samples, burnin=0):
    good_samples = []

    if not type(burnin) == list:
        burnin = [burnin for i in range(len(samples))]

    # Loop through each sample
    for i, sample in enumerate(samples):
        bad_walkers = []
        good_walkers = []

        # For each parameter
        for k in range(sample.shape[2]):
            sd = []

            # Loop through every walker and get a list of the standard deviations
            for j in range(sample.shape[1]):
                sd.append(np.std(sample[burnin[i]:burnin[i]+100,j,k]))

            # Normalise standard deviation
            sd = sd / np.max(sd)

            # Flag any walkers with standard deviations less than 1e-2
            bad_walkers = [] # np.flatnonzero(sd < 1e-2)
            temp = []
            for m in range(len(sd)):
                if sd[m] < 1e-2:
                    bad_walkers.append(m)

        bad_walkers = np.unique(np.array(bad_walkers))
        
        print("Discarded walkers for sample " + str(i) + ": " + str(bad_walkers))
        for l in range(sample.shape[1]):
            if l not in bad_walkers:
                good_walkers.append(l)

        # Add the new sample with the bad walkers discarded to the good_samples list
        good_samples.append(sample[:,good_walkers,:])

    return good_samples


# Here are routines for storing and reading small copies of chains

def find_stuck_walkers(log_prob, accepted=None, n_iterations=None, min_acceptance=0.5):
    """
    Finds walkers that have stopped sampling.

    A walker is stuck if its log probability is exactly the same at every
    step, or (if the acceptance counts are given) if its acceptance fraction
    is less than min_acceptance times the median of all the walkers.
    Always check your own chain: the stuck walkers differ from run to run.

    Args:
        log_prob (np.ndarray): log probabilities, shape (nsteps, nwalkers)
        accepted (np.ndarray, optional): number of accepted proposals per walker
        n_iterations (int, optional): number of steps those counts refer to.
            Defaults to nsteps; give it if the counts come from a longer chain.
        min_acceptance (float): fraction of the median acceptance below which
            a walker is flagged

    Returns:
        list of int: the indices of the stuck walkers
    """
    log_prob = np.asarray(log_prob)
    nsteps, nwalkers = log_prob.shape
    stuck = {w for w in range(nwalkers) if np.all(log_prob[:, w] == log_prob[0, w])}
    if accepted is not None:
        fraction = np.asarray(accepted, dtype=float) / (nsteps if n_iterations is None else n_iterations)
        threshold = min_acceptance * np.median(fraction)
        stuck |= {w for w in range(nwalkers) if fraction[w] < threshold}
    return sorted(stuck)


def open_chain(filename):
    """
    Opens an emcee HDF5 chain, which may be gzip-compressed (a name ending in .gz).
    A compressed file is decompressed to a temporary file first.

    Args:
        filename (str): the .h5 or .h5.gz file

    Returns:
        backend (emcee.backends.HDFBackend): the chain, opened read-only
        info (dict): the HDF5 attributes stored in the file, if any. If it was
            written by thin_chain, this includes "parameter_names" (list of str)
            and the original walker and step numbers.
    """
    import gzip
    import shutil
    import tempfile

    import emcee
    import h5py

    filename = str(filename)
    if filename.endswith(".gz"):
        with gzip.open(filename, "rb") as source, tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as target:
            shutil.copyfileobj(source, target)
            filename = target.name
    backend = emcee.backends.HDFBackend(filename, read_only=True)
    with h5py.File(filename, "r") as f:
        info = dict(f["mcmc"].attrs)
    if "parameter_names" in info:
        info["parameter_names"] = [name.decode() if isinstance(name, bytes) else str(name) for name in info["parameter_names"]]
    return backend, info


def thin_chain(infile, outfile, parameter_names=None, keep=None, ngood=10, nstuck=1,
               max_steps=None, stride=1, dtype=np.float32, compress=True, note=None):
    """
    Writes a small, self-describing copy of an emcee chain, for tutorials,
    tests or sharing. A full chain from MCMC_wrap.py can be tens of MB.

    A subset of the walkers is kept: up to nstuck stuck walkers (found with
    find_stuck_walkers, so that they can be used to show how to spot them), and
    ngood well-behaved walkers chosen evenly through the rest. A subset of the
    parameters and of the steps can be kept too. The result is still a normal
    emcee file (read it with open_chain, or emcee.backends.HDFBackend), plus
    attributes recording what was kept. Note that the "accepted" counts are
    those of the ORIGINAL run, not of the kept steps.

    Args:
        infile (str): the chain to read (an emcee .h5 file)
        outfile (str): the file to write. If the name ends in .gz the result is
            also gzip-compressed. An existing file is overwritten.
        parameter_names (list of str, optional): names of ALL the parameters in
            the chain, in order. The file itself does not hold them (they are
            the "parameter_order" of the input JSON files).
        keep (list, optional): the parameters to keep, as names (needs
            parameter_names) or as indices. Default: all of them.
        ngood (int or None): number of well-behaved walkers to keep. None keeps all.
        nstuck (int): number of stuck walkers to keep (0 for none)
        max_steps (int, optional): keep only the first max_steps steps
        stride (int): keep every stride-th step
        dtype: numerical type of the kept values (float32 halves the size)
        compress (bool): use HDF5 gzip compression inside the file
        note (str, optional): free text to store in the file

    Returns:
        dict: "walkers" (original indices kept), "stuck" (all stuck walkers in
        the original chain), "parameters" (the names or indices kept), "nsteps",
        and the file sizes in bytes ("size_in", "size_out").
    """
    import gzip
    import os
    import shutil
    import tempfile

    import emcee
    import h5py

    backend = emcee.backends.HDFBackend(str(infile), read_only=True)
    chain, log_prob, accepted = backend.get_chain(), backend.get_log_prob(), backend.accepted
    nsteps, nwalkers, ndim = chain.shape

    if parameter_names is not None and len(parameter_names) != ndim:
        raise ValueError(f"the chain has {ndim} parameters but {len(parameter_names)} names were given")
    if keep is None:
        indices = list(range(ndim))
    else:
        indices = []
        for item in keep:
            if isinstance(item, str):
                if parameter_names is None:
                    raise ValueError("parameter_names must be given to keep parameters by name")
                if item not in parameter_names:
                    raise ValueError(f"unknown parameter {item!r}; the names are {list(parameter_names)}")
                indices.append(list(parameter_names).index(item))
            else:
                if not 0 <= int(item) < ndim:
                    raise ValueError(f"parameter index {item} is out of range for {ndim} parameters")
                indices.append(int(item))
    kept_names = [parameter_names[i] for i in indices] if parameter_names is not None else None

    stuck = find_stuck_walkers(log_prob, accepted, n_iterations=backend.iteration)
    good = [w for w in range(nwalkers) if w not in stuck]
    if ngood is None or ngood >= len(good):
        chosen = good
    elif ngood <= 0:
        chosen = []
    else:
        chosen = [good[i] for i in np.linspace(0, len(good) - 1, ngood).round().astype(int)]
    walkers = stuck[:max(nstuck, 0)] + chosen
    if not walkers:
        raise ValueError("no walkers selected")
    steps = np.arange(nsteps)[:max_steps][::stride]

    subset = chain[steps][:, walkers][:, :, indices].astype(dtype)
    subset_logp = log_prob[steps][:, walkers].astype(dtype)

    writing_gz = str(outfile).endswith(".gz")
    work_dir = tempfile.mkdtemp() if writing_gz else None
    h5_path = os.path.join(work_dir, "chain.h5") if writing_gz else str(outfile)
    if os.path.exists(h5_path):
        os.remove(h5_path)
    try:
        out = emcee.backends.HDFBackend(h5_path, dtype=dtype, compression="gzip" if compress else None,
                                        compression_opts=9 if compress else None)
        out.reset(len(walkers), len(indices))
        out.grow(len(steps), None)
        with h5py.File(h5_path, "a") as f:
            g = f["mcmc"]
            g["chain"][...] = subset
            g["log_prob"][...] = subset_logp
            g["accepted"][...] = accepted[walkers]
            g.attrs["iteration"] = len(steps)
            if kept_names is not None:
                g.attrs["parameter_names"] = np.array(kept_names, dtype="S")
            g.attrs["original_walkers"] = np.array(walkers)
            g.attrs["original_steps"] = steps
            g.attrs["original_total_steps"] = nsteps
            g.attrs["original_nwalkers"] = nwalkers
            g.attrs["original_nparameters"] = ndim
            g.attrs["original_file"] = os.path.basename(str(infile))
            g.attrs["note"] = note or ("thinned copy of a chain; 'accepted' counts are those of the full original run, "
                                       "not of the kept steps")
        if writing_gz:
            with open(h5_path, "rb") as source, gzip.open(str(outfile), "wb", compresslevel=9) as target:
                shutil.copyfileobj(source, target)
    finally:
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)

    return {"walkers": walkers, "stuck": stuck, "parameters": kept_names if kept_names is not None else indices,
            "nsteps": len(steps), "size_in": os.path.getsize(str(infile)), "size_out": os.path.getsize(str(outfile))}
