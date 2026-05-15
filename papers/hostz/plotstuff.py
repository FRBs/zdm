from turtle import color

import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
import os


def _linear_pad_2d(z, pad):
    z = np.asarray(z, dtype=float)
    ny, nx = z.shape
    z_pad = np.empty((ny + 2 * pad, nx + 2 * pad), dtype=float)
    z_pad[pad:pad + ny, pad:pad + nx] = z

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

data = np.load('CRAFT_zmin_15_zmax_800_nz_0_nfrbs_1000.npz')


def plot_likelihood_slice():
    # Load the npz file

    print("Available arrays:", data.files)
    # Get data dimensions to verify axes alignment
    first_array = data[list(data.files)[0]]
    print(f"Array shape: {first_array.shape}")

    nz_axis = np.linspace(0.0, 2.0, 20)
    mu_axis = np.arange(1.4, 2.4, 0.1)

    x_min, x_max = nz_axis[0], nz_axis[-1]
    y_min, y_max = mu_axis[0], 2.4

    # Load and plot the data with imshow
    for key in data.files:
        array = data[key]
        if array.ndim != 2:
            continue

        z = np.asarray(array, dtype=float).T

        plt.figure(figsize=(6, 5))
        plt.imshow(
            z,
            aspect="auto",
            origin="lower",
            cmap="turbo",
            extent=[x_min, x_max, y_min, y_max],
            vmin=-6604,#-6723, # -7240,
            interpolation="spline16",
            alpha=0.6,
        )
        plt.colorbar(label=r"$\log_{10} L(n_z, \mu_{\rm host})$")

        finite = z[np.isfinite(z)]
        if finite.size == 0:
            continue

        pct_levels = np.percentile(finite, [10, 50, 88]).astype(float)
        for idx in range(1, len(pct_levels)):
            if pct_levels[idx] <= pct_levels[idx - 1]:
                pct_levels[idx] = pct_levels[idx - 1] + np.finfo(float).eps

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

        fmt = {
            pct_levels[0]: r"$90\%$",
            pct_levels[1]: r"$50\%$",
            pct_levels[2]: r"$10\%$",
        }
        manual_locs = [
            #(x_min + 0.10 * (x_max - x_min), y_min + 0.10 * (y_max - y_min)),
            (x_min + 0.30 * (x_max - x_min), y_min + 0.30 * (y_max - y_min)),
            (x_min + 0.50 * (x_max - x_min), y_min + 0.50 * (y_max - y_min)),
            (x_min + 0.70 * (x_max - x_min), y_min + 0.70 * (y_max - y_min)),
            (x_min + 0.90 * (x_max - x_min), y_min + 0.90 * (y_max - y_min)),
        ]
        plt.clabel(cs, cs.levels, fmt=fmt, inline=True, fontsize=13, manual=manual_locs)

        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)

        cbar_ax = plt.gcf().axes[-1]
        cbar_ax.set_ylabel(r"$\log_{10} L(n_z, \mu_{\rm host})$", fontsize=15)

        plt.tick_params(axis="both", labelsize=16.5)
        plt.xlabel(r"$n_z$", fontsize=17.5)
        plt.ylabel(r"$\mu_{\rm host}$", fontsize=16.5)
        plt.tight_layout()
        plt.title("$z>0.15$ FRBs", fontsize=17)
        plt.savefig("craft_nz0_degeneracies_z15_800_1000.pdf", dpi=300, bbox_inches="tight")
        plt.show()

def sample(ax,pdf):
    for a in range(5000):
        sampli = np.random.choice(ax,size=50,p=pdf/np.sum(pdf))
        plt.hist(sampli, bins=20,histtype='stepfilled',alpha=0.1,color='k')
    plt.show()


def howmany():

    draws = 5000
    sample_size = 10
    means =np.empty(draws,dtype=float)
    medians = np.empty(draws,dtype=float)
    file = 'CRAFT_zmin_0_zmax_800_nz_1_nfrbs_1000.npz'
    data = np.load(file)
    for key in data.files:
        array = data[key]
        xaxis =np.arange(0.,2.,0.1)
        if array.ndim == 2:
            summed = np.sum(array, axis=1)
            new_xaxis = np.linspace(0., 1.91, 201)
            summed_interp = np.interp(new_xaxis, xaxis, summed-np.min(summed))
            #plt.plot(new_xaxis, summed_interp)
            #plt.show()
            #cdf = np.cumsum(summed_interp/np.min(summed_interp))
            # Normalize summed_interp to get a PDF
            pdf = summed_interp / np.trapz(summed_interp, new_xaxis)

        for a in range(draws):
            sampli = np.random.choice(new_xaxis,size=sample_size,p=pdf/np.sum(pdf))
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
    data = np.load(file)
    for key in data.files:
        array = data[key]
        xaxis =np.arange(0.,2.,0.1)
        if array.ndim == 2:
            summed = np.sum(array, axis=1)
            new_xaxis = np.linspace(0., 1.91, 200)
            summed_interp = np.interp(new_xaxis, xaxis, summed-np.min(summed))
            #plt.plot(new_xaxis, summed_interp)
            #plt.show()
            #cdf = np.cumsum(summed_interp/np.min(summed_interp))
            # Normalize summed_interp to get a PDF
            pdf = summed_interp / np.trapz(summed_interp, new_xaxis)



            #sample(new_xaxis,pdf)
            #lkjafds
            
            #plt.plot(new_xaxis, pdf)
            #plt.xlabel('$n_z$')
            #plt.show()
            # Draw 100000 samples from the PDF using inverse transform sampling
            samples = np.random.choice(new_xaxis, size=500000, p=pdf/np.sum(pdf))




            
            #print (file)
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
        if i!=2:
            continue
        for j, nf in enumerate(zmins):
        #    if j!=0:
        #        continue



            fig, axes = plt.subplots(1, 1, figsize=(5, 5))
            #filename = f"{survey}_zmin_{zmins[j]}_zmax_{zmaxs[j]}_nz_1_nfrbs_1000.npz" #
            filename = "CRAFT_zmin_15_zmax_800_nz_0_nfrbs_1000.npz"
            print (filename)
            if not os.path.isfile(filename):
                continue
            samples, summed_interp, new_xaxis = calc_per(filename)
            p16, p50, p84 = get_percentiles(samples)


            ax = axes
            ax.plot(new_xaxis, summed_interp,'k')
            ax.set_xlim(-0.005, 1.91)
            
            if zmaxs[j] == 00:
                ax.set_title( f'$z>{zmins[j]}$ FRBs',fontsize=14)#(f"{sur_name[i]}, $N_{{\\text{{FRBs}}}} (z>1)={nf}$")
            else:
                ax.set_title( '$z>0.15$ FRBs',fontsize=14)
            ax.tick_params(axis='x', labelsize=12)
            #if i == 1:
            ax.set_ylabel("$p(n_z)$ [a.u.]",fontsize=14)
            #if j == 1:
            ax.set_xlabel("$n_z$",fontsize=14)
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
            plt.savefig(str(survey)+f"_zmin_{zmins[j]}_zmax_{zmaxs[j]}_nz_0_nfrbs_1000.pdf", dpi=300, bbox_inches='tight')
            plt.show()


plot_likelihood_slice()

plotslice()

#howmany()