"""
Plot and summarise the n_z -- sigma_host likelihood slices.

Context
-------
The host-galaxy DM contribution is modelled as a lognormal whose median
scales with redshift as DM_host ∝ (1+z)^n_z. ``run_nz_slice.py`` evaluates
the log10-likelihood of a (mock) survey on a grid of n_z values for a fixed
host lognormal width ``lsigma`` (sigma_host; ``lmean`` fixed at 2.18) and
stores it, one ``lsigma`` value per column, in ``<arrayname>.npz``. This script reads those arrays and
makes the figures used in the paper.

Input files
-----------
``<survey>_zmin_<..>_zmax_<..>_nz_<..>_nfrbs_<..>.npz``
    Written by ``run_nz_slice_sigma.py``. A single array ``arr_0`` of shape
    (n_nz, n_sigma) = (20, 7) holding log10 L, with

    * axis 0 = n_z  = ``np.linspace(-2.2, 5.2, 20)``
    * axis 1 = sigma_host = ``np.arange(0.1, 1.5, 0.2)``

    (``plotstuff.py`` handles the arrays where axis 1 is log10 mu_host
    instead).

Output files
------------
``plot_likelihood_slice`` saves the 2D likelihood map as a pdf (file name
hard-coded in the function); ``plotslice`` and ``howmany`` only show figures
(the ``savefig`` call in ``plotslice`` is commented out).

Usage
-----
Edit the hard-coded file names / toggles below, then run::

    python plotstuff_sigma.py

By default this runs ``plot_likelihood_slice()``; ``plotslice()`` and
``howmany()`` can be enabled at the bottom of the file.
"""

# CHANGED (2026-12-06): removed unused `from turtle import color` (it also imports tkinter)
# and unused `import seaborn as sns`.

import numpy as np
# CHANGED (2026-12-06): `_trapz` helper -- np.trapz was removed in NumPy 2 (renamed
# np.trapezoid); support both. Used in howmany() and calc_per().
_trapz = getattr(np, "trapezoid", None) or np.trapz

import matplotlib.pyplot as plt
import os


def _linear_pad_2d(z, pad):
    """
    Pad a 2D array on all sides by linear extrapolation of its edges.

    Used so that contours drawn on the cell centres extend smoothly to the
    edges of the plotted image.

    Parameters
    ----------
    z : array-like, shape (ny, nx)
        Array to pad.
    pad : int
        Number of cells to add on each side.

    Returns
    -------
    z_pad : numpy.ndarray, shape (ny + 2*pad, nx + 2*pad)
        Padded array; the original values sit in the centre and the padding
        continues the slope of the first/last row and column.
    """
    z = np.asarray(z, dtype=float)
    ny, nx = z.shape
    z_pad = np.empty((ny + 2 * pad, nx + 2 * pad), dtype=float)
    z_pad[pad:pad + ny, pad:pad + nx] = z

    # Extrapolate along x (columns) using the slope of the outermost columns
    if nx > 1:
        left_slope = z[:, 1] - z[:, 0]
        right_slope = z[:, -1] - z[:, -2]
    else:
        left_slope = np.zeros(ny)
        right_slope = np.zeros(ny)

    for i in range(pad):
        step = pad - i
        z_pad[pad:pad + ny, i] = z[:, 0] - left_slope * step
        z_pad[pad:pad + ny, -(i + 1)] = z[:, -1] + right_slope * step

    # Extrapolate along y (rows), including the already x-padded columns
    if ny > 1:
        top_slope = z_pad[pad + 1, :] - z_pad[pad, :]
        bottom_slope = z_pad[pad + ny - 1, :] - z_pad[pad + ny - 2, :]
    else:
        top_slope = np.zeros(nx + 2 * pad)
        bottom_slope = np.zeros(nx + 2 * pad)

    for i in range(pad):
        step = pad - i
        z_pad[i, :] = z_pad[pad, :] - top_slope * step
        z_pad[-(i + 1), :] = z_pad[pad + ny - 1, :] + bottom_slope * step

    return z_pad


# Likelihood array plotted by plot_likelihood_slice() (used there as a module-level
# global). Change the file name here to plot a different configuration.
data = np.load('DSA_zmin_0_zmax_02_nz_1_nfrbs_1000_sig_h.npz')


def plot_likelihood_slice():
    """
    Plot the 2D log10-likelihood map L(n_z, sigma_host) with contours.

    Reads every array in the module-level ``data`` (an npz written by
    ``run_nz_slice_sigma.py``), shows it with ``imshow`` (x = n_z,
    y = sigma_host), overlays contours at the 10th/50th/90th percentiles of the
    log-likelihood values, saves the figure as a pdf (hard-coded name) and
    shows it.

    Notes
    -----
    Arrays that are not 2D are skipped.
    """
    print("Available arrays:", data.files)
    # Get data dimensions to verify axes alignment
    first_array = data[list(data.files)[0]]
    print(f"Array shape: {first_array.shape}")

    # Grid on which run_nz_slice_sigma.py evaluated the likelihood (mu_axis holds sigma_host)
    nz_axis =  np.linspace(-2.2,5.2,20)#np.linspace(0.0, 2.0, 20)
    mu_axis =  np.arange(0.1, 1.5, 0.2)# np.arange(1.4, 2.4, 0.1)

    # TODO (review 2026-12-06): the imshow extent [nz[0], nz[-1], sigma[0], 1.3] treats
    # the grid values as cell edges, so cell centres are drawn half a cell off the true
    # grid values (x_ctr/y_ctr below inherit this offset); in y, 7 sigma cells
    # (0.1..1.3, step 0.2) squeezed into 0.1..1.3 also compresses the scale.
    x_min, x_max = nz_axis[0], nz_axis[-1]
    y_min, y_max = mu_axis[0], 1.3

    # Plot each 2D array with imshow
    for key in data.files:
        array = data[key]
        if array.ndim != 2:
            print (f"Skipping array '{key}' with shape {array.shape} (not 2D)")
            # CHANGED (2026-12-06): removed stray `ladfs` line (undefined name that
            # crashed here); skipping the array with `continue` is the intended behaviour.
            continue

        # Transpose so that rows = sigma_host (y) and columns = n_z (x)
        z = np.asarray(array, dtype=float).T
        print (z)
        plt.figure(figsize=(6, 5))
        plt.imshow(
            z,
            aspect="auto",
            origin="lower",
            cmap="turbo",
            extent=[x_min, x_max, y_min, y_max],
            #vmin=-24000,#-6723, # -7240,
            interpolation="spline16",
            alpha=0.6,
        )
        plt.colorbar(label=r"$\log_{10} L(n_z, \sigma_{\rm host})$")

        finite = z[np.isfinite(z)]
        if finite.size == 0:
            continue

        # TODO (review 2026-12-06): these levels are percentiles of the log-L values over
        # the grid, not confidence regions, although they are labelled 10/50/90%.
        pct_levels = np.percentile(finite, [10, 50, 90]).astype(float)
        # Contour levels must be strictly increasing
        for idx in range(1, len(pct_levels)):
            if pct_levels[idx] <= pct_levels[idx - 1]:
                pct_levels[idx] = pct_levels[idx - 1] + np.finfo(float).eps

        # Cell-centre coordinates of the image, padded so contours reach the edges
        ny, nx = z.shape
        dx = (x_max - x_min) / nx
        dy = (y_max - y_min) / ny

        x_ctr = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, nx)
        y_ctr = np.linspace(y_min + 0.5 * dy, y_max - 0.5 * dy, ny)

        pad = 5
        xpad = np.concatenate(
            [
                x_ctr[0] - dx * np.arange(pad, 0, -1),
                x_ctr,
                x_ctr[-1] + dx * np.arange(1, pad + 1),
            ]
        )
        ypad = np.concatenate(
            [
                y_ctr[0] - dy * np.arange(pad, 0, -1),
                y_ctr,
                y_ctr[-1] + dy * np.arange(1, pad + 1),
            ]
        )
        z_pad = _linear_pad_2d(z, pad)

        cs = plt.contour(
            xpad,
            ypad,
            z_pad,
            levels=np.sort(pct_levels),
            colors=["white", "white", "white"],
            linestyles=["dotted", "dashed", "solid"],
            linewidths=2.5,
        )

        # Contour labels and their (manual) positions along the diagonal
        fmt = {
            pct_levels[0]: r"$90\%$",
            pct_levels[1]: r"$50\%$",
            pct_levels[2]: r"$10\%$",
        }
        manual_locs = [
            (x_min + 0.10 * (x_max - x_min), y_min + 0.10 * (y_max - y_min)),
            (x_min + 0.30 * (x_max - x_min), y_min + 0.30 * (y_max - y_min)),
            #(x_min + 0.50 * (x_max - x_min), y_min + 0.50 * (y_max - y_min)),
            #(x_min + 0.70 * (x_max - x_min), y_min + 0.70 * (y_max - y_min)),
            (x_min + 0.90 * (x_max - x_min), y_min + 0.90 * (y_max - y_min)),
        ]
        plt.clabel(cs, cs.levels, fmt=fmt, inline=True, fontsize=13, manual=manual_locs)

        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)

        cbar_ax = plt.gcf().axes[-1]
        cbar_ax.set_ylabel(r"$\log_{10} L(n_z, \sigma_{\rm host})$", fontsize=15)

        # Optional marker at the simulated truth
        #plt.scatter(1., 2.18, color="k", marker="+", s=350)

        plt.tick_params(axis="both", labelsize=16.5)
        plt.xlabel(r"$n_z$", fontsize=17.5)
        plt.ylabel(r"$\log \sigma_{\rm host}$", fontsize=16.5)
        plt.tight_layout()
        plt.title("$0.2>z>0$ FRBs", fontsize=17)
        plt.savefig("dsa_nz1_degeneracies_z0_02_1000.pdf", dpi=300, bbox_inches="tight")
        plt.show()


def sample(ax,pdf):
    """
    Overplot histograms of many small random samples drawn from a pdf.

    Draws 5000 samples of 50 values each from ``ax`` with probabilities
    proportional to ``pdf`` and overplots their histograms, to visualise the
    scatter expected for a 50-FRB sample.

    Parameters
    ----------
    ax : numpy.ndarray
        Values to draw from (e.g. the n_z axis).
    pdf : numpy.ndarray
        Unnormalised probability of each value in ``ax``.
    """
    for a in range(5000):
        sampli = np.random.choice(ax,size=50,p=pdf/np.sum(pdf))
        plt.hist(sampli, bins=20,histtype='stepfilled',alpha=0.1,color='k')
    plt.show()


def howmany():
    """
    Estimate the n_z constraint obtainable from a small sample of FRBs.

    Marginalises the likelihood in a hard-coded npz file over sigma_host to get
    p(n_z), draws ``draws`` samples of ``sample_size`` n_z values from it,
    prints the 16/50/84 percentiles of the sample means and medians and
    shows a histogram of each sample.
    """
    draws = 1
    sample_size = 10
    allsamples = []
    means =np.empty(draws,dtype=float)
    medians = np.empty(draws,dtype=float)
    file = 'MeerTRAP_zmin_1_zmax_none_nz_1_neg_nfrbs_1000.npz'
    data = np.load(file)
    for key in data.files:
        array = data[key]
        # TODO (review 2026-12-06): this axis ends at 4.83 but the slice grid is
        # np.linspace(-2.2, 5.2, 20) (step 0.389), so n_z labels are shifted
        # (by ~-0.16 at n_z=1).
        xaxis =np.arange(-2.2, 5.2,0.37)
        if array.ndim == 2:
            # CHANGED (2026-12-06): array holds log10 L on the grid: convert to linear
            # likelihood 10**(logL - max) (shifted by the max to avoid underflow; NaN/-inf
            # -> 0) and marginalise by summing L over the second axis, instead of summing
            # log L and using `summed - min(summed)` as a pdf (which is not a posterior).
            logL = np.where(np.isfinite(array), array, -np.inf)
            like = 10.0**(logL - np.max(logL[np.isfinite(logL)]))
            # CHANGED (2026-12-06): sum over axis=1 (keep the n_z axis) instead of axis=0,
            # which gave a 10-element array that crashed np.interp against the 20-point
            # n_z axis. Array is (n_z, sigma): marginalise over sigma.
            summed = np.sum(like, axis=1)
            new_xaxis = np.linspace(-2.2, 5.2, 201)
            summed_interp = np.interp(new_xaxis, xaxis, summed)
            #plt.plot(new_xaxis, summed_interp)
            #plt.show()
            #cdf = np.cumsum(summed_interp/np.min(summed_interp))
            # Normalise summed_interp to get a PDF
            # CHANGED (2026-12-06): use _trapz (np.trapz was removed in NumPy 2).
            pdf = summed_interp / _trapz(summed_interp, new_xaxis)

        for a in range(draws):
            sampli = np.random.choice(new_xaxis,size=sample_size,p=pdf/np.sum(pdf))
            allsamples.append(sampli)
            means[a] = np.mean(sampli)
            medians[a] = np.median(sampli)
            plt.hist(sampli, bins=21,histtype='stepfilled',alpha=0.1,color='k')

        print (' 16, 50 , 84 from means: ', get_percentiles(means))
        print (' 16, 50 , 84 from medians: ', get_percentiles(medians))
        plt.show()

        #samples = np.random.choice(new_xaxis, size=500000, p=pdf/np.sum(pdf))
        #plt.hist(samples, bins=20,histtype='stepfilled',alpha=0.1,color='k')
        #print (' 16, 50 , 84 from medians: ', get_percentiles(samples))
        #plt.show()


def calc_per(file):
    """
    Marginalised n_z posterior and samples from a likelihood-slice file.

    Converts the log10-likelihood grid to linear likelihood, marginalises
    over sigma_host (axis 1), interpolates onto a 200-point n_z grid,
    normalises to a pdf and draws 500000 samples from it.

    Parameters
    ----------
    file : str
        npz file written by ``run_nz_slice*.py`` (array of shape (n_nz, n_param)).

    Returns
    -------
    samples : numpy.ndarray
        500000 n_z values drawn from the marginalised pdf.
    summed_interp : numpy.ndarray
        Marginalised (unnormalised, peak-scaled) likelihood on ``new_xaxis``.
    new_xaxis : numpy.ndarray
        The 200-point n_z grid, ``np.linspace(-2.2, 5.2, 200)``.

    Notes
    -----
    Only the first 2D array in the file is used. Returns None if the file
    contains no 2D array.
    """
    data = np.load(file)
    for key in data.files:
        array = data[key]
        # TODO (review 2026-12-06): this axis ends at 4.83 but the slice grid is
        # np.linspace(-2.2, 5.2, 20) (step 0.389), so n_z labels are shifted
        # (by ~-0.16 at n_z=1).
        xaxis =np.arange(-2.2, 5.2, 0.37)
        if array.ndim == 2:
            # CHANGED (2026-12-06): array holds log10 L on the grid: convert to linear
            # likelihood 10**(logL - max) (shifted by the max to avoid underflow; NaN/-inf
            # -> 0) and marginalise by summing L over the second axis (sigma), instead of
            # summing log L and using `summed - min(summed)` as a pdf (not a posterior).
            logL = np.where(np.isfinite(array), array, -np.inf)
            like = 10.0**(logL - np.max(logL[np.isfinite(logL)]))
            summed = np.sum(like, axis=1)
            new_xaxis = np.linspace(-2.2, 5.2, 200)
            summed_interp = np.interp(new_xaxis, xaxis, summed)
            #plt.plot(new_xaxis, summed_interp)
            #plt.show()
            #cdf = np.cumsum(summed_interp/np.min(summed_interp))
            # Normalise summed_interp to get a PDF
            # CHANGED (2026-12-06): use _trapz (np.trapz was removed in NumPy 2).
            pdf = summed_interp / _trapz(summed_interp, new_xaxis)

            #sample(new_xaxis,pdf)

            #plt.plot(new_xaxis, pdf)
            #plt.xlabel('$n_z$')
            #plt.show()
            # Draw 500000 samples from the (discretised) PDF
            samples = np.random.choice(new_xaxis, size=500000, p=pdf/np.sum(pdf))

            #plt.figure(figsize=(8, 5))
            #plt.hist(samples,  density=True, alpha=0.7, color='skyblue', edgecolor='black',bins=200)
            #plt.xlabel('$n_z$')
            #plt.ylabel('Probability Density')
            #plt.title(f'Histogram of samples for {key}')
            #plt.grid(True)
            #plt.show()

            return samples, summed_interp, new_xaxis


def get_percentiles(samples):
    """
    Calculate the 16th, 50th, and 84th percentiles of the given samples.

    Parameters
    ----------
    samples : array-like
        The samples to calculate percentiles for.

    Returns
    -------
    tuple
        (p16, p50, p84) percentiles.
    """
    p16 = np.percentile(samples, 16)
    p50 = np.percentile(samples, 50)
    p84 = np.percentile(samples, 84)
    return p16, p50, p84


def plotslice():
    """
    Plot the marginalised p(n_z) for a likelihood-slice file.

    For the selected survey(s) and redshift cuts, loads the (hard-coded)
    npz file, computes the marginalised n_z posterior with ``calc_per`` and
    plots it with the truth line, the 16/50/84 percentiles and a text box
    with the median and 1-sigma errors. The figure is shown, not saved
    (the ``savefig`` line is commented out).
    """
    sur = ["MeerTRAP", "DSA", "CRAFT"]
    sur_name = ["MeerTRAP coherent", "DSA-110", "ASKAP"]
    nfrbs = [10, 50]
    zmins = [15]#0, 0, 1]
    zmaxs = [800]#, 0, 800]
    #fig, axes = plt.subplots(1, 1, figsize=(5, 5))
    # Mask out the last panel (bottom right) by turning it off
    #axes[0, 1].axis('off')
    #axes[0, 2].axis('off')
    #axes[1, 1].axis('off')
    #axes[1, 2].axis('off')
    #axes[1, 0].axis('off')

    for i, survey in enumerate(sur):
        # Only the first survey in `sur` is plotted
        if i!=0:
            continue
        for j, nf in enumerate(zmins):
        #    if j!=0:
        #        continue

            fig, axes = plt.subplots(1, 1, figsize=(5, 5))
            #filename = f"{survey}_zmin_{zmins[j]}_zmax_{zmaxs[j]}_nz_1_nfrbs_1000.npz" #
            filename = "DSA_zmin_1_zmax_none_nz_1_neg_nfrbs_1000.npz"
            print (filename)
            if not os.path.isfile(filename):
                continue
            samples, summed_interp, new_xaxis = calc_per(filename)
            p16, p50, p84 = get_percentiles(samples)

            ax = axes
            ax.plot(new_xaxis, summed_interp,'k')
            ax.set_xlim(-2.2, 5.2)

            # TODO (review 2026-12-06): titles are hard-coded and do not follow `filename`.
            if zmaxs[j] == 00:
                ax.set_title( f'$z>{zmins[j]}$ FRBs',fontsize=14)#(f"{sur_name[i]}, $N_{{\\text{{FRBs}}}} (z>1)={nf}$")
            else:
                ax.set_title( '$z>0.15$ FRBs',fontsize=14)
            ax.tick_params(axis='x', labelsize=12)
            #if i == 1:
            ax.set_ylabel("$p(n_z)$ [a.u.]",fontsize=14)
            #if j == 1:
            ax.set_xlabel("$n_z$",fontsize=14)
            # TODO (review 2026-12-06): the truth line is drawn at n_z=0, but the plotted
            # file was simulated with n_z=1.
            if j == 0 and i == 2:
                ax.axvline(0., color='m', linestyle='solid', label=f'$n_z$=0 (truth)')
                ax.axvline(p16, color='DeepSkyBlue', linestyle='dashed' , label='$16\% - 84\%$',alpha=0.35)
                ax.axvline(p50, color='DarkOrange', linestyle='dashed', label='$50\%$', alpha=0.9)
                ax.axvline(p84, color='DeepSkyBlue', linestyle='dashed', alpha=0.35)#, label=f'84th: {p84:.2f}')
                ax.legend()
            else:
                ax.axvline(0., color='m', linestyle='solid')
                ax.axvline(p16, color='DeepSkyBlue', linestyle='dashed' ,alpha=0.35)
                ax.axvline(p50, color='DarkOrange', linestyle='dashed', alpha=0.9)
                ax.axvline(p84, color='DeepSkyBlue', linestyle='dashed', alpha=0.35)#, label=f'84th: {p84:.2f}')
            # Add a textbox with 50th percentile and errors
            textstr = (
                f"$n_z={{{p50:.2f}}}^{{+{p84-p50:.2f}}}_{{-{p50-p16:.2f}}}$"
            )
            ax.text(
                0.05, 0.05, textstr,
                transform=ax.transAxes,
                fontsize=14,
                verticalalignment='bottom',
                horizontalalignment='left',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
            )

            plt.tight_layout()
            #plt.savefig(str(survey)+f"_zmin_{zmins[j]}_zmax_{zmaxs[j]}_nz_0_nfrbs_1000.pdf", dpi=300, bbox_inches='tight')
            plt.show()


# CHANGED (2026-12-06): module-level calls wrapped in `if __name__ == "__main__":` so the
# functions can be imported without running/plotting. Uncomment to select what to run.
if __name__ == "__main__":
    plot_likelihood_slice()

    #plotslice()

    #howmany()
