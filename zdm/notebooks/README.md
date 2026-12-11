# zdm tutorial notebooks

A series of notebooks that teach `zdm`, from installation to fitting. Start at **00_start_here.ipynb**.

Run order: follow the **core path** (00 to 03) once, then choose the **track** for what you want to do.

| | Notebook | Topic | Needs |
|---|---|---|---|
| 00 | `00_start_here` | what `zdm` does, the three objects, installation check, map | |
| 01 | `01_surveys_and_grids` | load, plot and modify a survey | 00 |
| 02 | `02_the_state` | model parameters and what they do | 01 |
| 03 | `03_likelihoods` | measure how well a model matches data | 01, 02 |
| A1 | `A1_z_from_dm` | **use the model**: z from DM, DM given z | 01 |
| A2 | `A2_forecasts` | forecast a new telescope; write your own survey file | 01, 02 |
| A3 | `A3_simulations` | draw Monte Carlo FRBs from a grid | 01 |
| B1 | `B1_parameter_scans` | **fit the model**: likelihood scans | 03 |
| C1 | `C1_repeat_grid` | **repeaters**: the repeat grid | 01 |
| D1 | `D1_grid_internals` | **under the hood**: arrays inside a Grid | 01 |
| C2 | `C2_repeater_fits` | **repeaters**: the CHIME likelihood and the repeater parameters (advanced) | C1, 03, B2 |
| G1 | `G1_energetics_numerics` | **advanced numerics**: the spline table, its cost and accuracy | D4, E2, B2 |
| G6 | `G6_dm_grid_numerics` | **advanced numerics**: normalisation, truncation and cell size of the cosmic-DM grid | E4, D5 |
| G7 | `G7_profiling` | **advanced numerics**: profiling time and memory | B2, D5 |
| D2 | `D2_widths_and_scattering` | burst widths, scattering and their frequency dependence | 02 |
| D3 | `D3_dm_pieces` | cosmic, host and Milky Way DM | 02 |
| D4 | `D4_energetics` | luminosity functions and source evolution | 02 |
| D5 | `D5_resolution` | resolution and convergence of the grid, beam and widths | 01, 02, 03 |
| E1 | `E1_maximum_likelihood` | **background**: shape versus number | none |
| E2 | `E2_gamma_function` | the incomplete-gamma energy distribution | E1 |
| E3 | `E3_macquart_relation` | the Macquart relation, $H_0$ and baryons | 02 |
| E4 | `E4_cosmic_dm_distribution` | the distribution of the cosmic DM | E3 |
| B2 | `B2_mcmc_runs` | **fit the model**: launching an MCMC, the cost of a step, a toy chain | B1 |
| B3 | `B3_mcmc_results` | **fit the model**: checking and reading a chain (needs a chain file, see below) | B2 |
| F1 | `F1_path_basics` | **hosts**: PATH, finding an FRB's host | 01 |
| F2 | `F2_host_models` | **hosts**: the optical side: three host models, image completeness, and the unseen fraction P(U\|z) | F1 |
| F3 | `F3_zdm_priors` | **hosts**: priors on host magnitude and P(U) from the DM | F1, F2, A1 |
| F4 | `F4_pxopt_given_xrad` | **hosts**: the combined likelihood p(x_opt\|x_rad), and why the image size drops out | F2, F3, 03 |
| F5 | `F5_fitting_host_parameters` | **hosts**: a toy MCMC for host parameters (advanced) | F4, MCMC series |

Planned: the rest of the **advanced numerics** track (G2 Beam numerics, G3 Source-evolution numerics, G4 Width and scattering numerics, G5 Repeater numerics); G1, G6 and G7 are written.

## Extra requirements for B3

B3 reads `zdm/data/MCMC/example.h5.gz` (about 90 KB), a deliberately small copy of a real chain: 11 of the 40 walkers (one of the two stuck ones), 3 of the 11 parameters (`gamma`, `sfr_n`, `alpha`) and the first 1,500 of the 2,400 steps, in single precision. It was cut from `f1.5_Bridget_mcmc_v1_output_W40.h5`, written by `papers/CombinedPathzDM/MCMC/run_Bridget_MC_slurm_v1.sh`. The notebook decompresses it to a temporary file. The `.gz` extension means `.gitignore`'s `*.h5` rule does not apply, so no `git add -f` is needed.

## Extra requirements for track F

Track F (hosts) needs the `astropath` and `FRB` packages (both installed with `zdm`'s dependencies) and the Loudas data file
`zdm/data/optical/p_mr_distributions_dz0.01_z_in_0_2.0.h5`. On `main` this file is not tracked, because `*.h5` is git-ignored; on the `tutorials` branch it has been force-added (`git add -f`) to the lowercase `optical` directory that the code reads.
The patch `fix3_loudas_lowest_redshift.patch` (applied on the `tutorials` branch) is needed on `main`: without it the Loudas model fails on grids whose first redshift is exactly 0.01 (for example `nz=250`); the F notebooks use the default resolution, which is not affected.

## Patches the series needs

The notebooks use two small additions to `zdm` that are not yet in `main`. **On the `tutorials` branch all of the patches listed here are already applied** (apart from the optional one); on `main`, apply them first (they apply cleanly together to `main` at 299ad43):

* `survey_list_surveys.patch`: adds `survey.list_surveys` (used by notebooks 00 and 01);
* `add_states_cases.patch`: adds the module-level lists `states.cases`, `states.scats` and `states.reps` (used by notebooks 02 and 03), with a test.

Optional: `add_thin_chain.patch` adds `find_stuck_walkers`, `thin_chain` and `open_chain` to `zdm/MCMC_analysis.py` (with tests). `thin_chain` writes small, self-describing copies of a chain like `example.h5.gz`; B3 mentions it but does not need it.

Four further patches fix bugs that the series works around (known issues 1, 2, 16 and 25 below): `fix1_minimise_const_only_bounds.patch`, `fix2_pn_double_counting.patch`, `fix3_loudas_lowest_redshift.patch` and `fix4_mcmc_wrap_float_args.patch`. The tests that go with them are in `zdm/tests/`.

## Running and testing

Open the notebooks in Jupyter. Each states its prerequisites and run time (the whole series takes about 35 minutes).
`zdm/tests/test_tutorial_notebooks.py` checks that the notebooks are valid and that their links resolve (always), and executes them
if `ZDM_TEST_NOTEBOOKS=1` is set. Executing needs `nbclient` and `ipykernel`.

The notebooks are saved **with their outputs**, so readers can see what to expect. If you change the code, re-run and re-save them.

## Conventions for authors

* Open with a title, prerequisites (as links), run time, and what the reader will learn; close with pitfalls, exercises and a "Next" link.
* Build grids at `nz=250, ndm=700` unless the notebook is about resolution; state that likelihoods are only comparable at one resolution.
* `zdm` likelihoods and `lC`, `lEmax` and similar parameters are **base-10 logs**; say so wherever it matters.
* Put the warning filters at the top of the first code cell, before importing `zdm`.
* Check every claim in the text against the output it sits next to. Several early drafts described plots incorrectly.
* Do not import from `docs/nb`; the series is independent of it.

## Known issues found while writing the series (checked against `main` commit 299ad43, 2026-11-30, after PR #92)

These are problems in `zdm` itself. The notebooks work around them and say so. Patches for the first two are in `patches/`.

1. **`Pn=True` double-counts the rate constant** (regression from commit `77e0755`, 2026-05-12). `calc_likelihoods_1D/2D` switched from `grid.rates` *Fixed on the `tutorials` branch (`fix2_pn_double_counting.patch`).*
   to `grid.get_rates()` (which includes `10**lC`), but the `Pn` block still multiplies by `10**lC` (by `Rc` for repeater grids), so the expected number is wrong by that factor
   and the Poisson term is the -100 penalty. `MCMC.calc_log_posterior` is unaffected (it uses `Pn=False`). Patch: `fix2_pn_double_counting.patch`.
2. **`minimise_const_only` fails for more than one survey** (regression from commit `4a46486`, 2026-05-13). That commit made `bounds` a list but left the older *Fixed on the `tutorials` branch (`fix1_minimise_const_only_bounds.patch`).*
   `bounds=[bounds]`, giving a nested list that SciPy rejects (`ValueError: not enough values to unpack`). A single survey skips the minimiser, so the bug is hidden there.
   Patch: `fix1_minimise_const_only_bounds.patch`.
3. The `zdm_pzdm` console script and `bin/zdm_pzdm` import `zdm.scripts.pzdm`, which does not exist. `scripts/Plotting_zDM/pz_given_dm.py` and `pdm_given_z.py`
   import modules or functions that no longer exist (`imp`, `zdm.MC_sample`, `figures.get_zdm_grid`).
4. Documentation only: the `energetics` docstrings call `gamma` a differential index, but the code consistently uses a cumulative index (kept for now).
5. `Grid.__init__` documents that grids share the `State`, but `misc_functions.initialise_grids` deep-copies it for every grid.
6. `repeat_Grid.update` raises `NotImplementedError`.
7. `survey.Survey.adjust_widths` refers to an undefined `DM` when `WCODE == 0`, so such surveys cannot be loaded.
8. All `CHIME/CHIME_decbin_*_of_30.ecsv` files have an obsolete `WMETHOD` header key and cannot be loaded.
9. `figures.plot_grid` raises `TypeError` for `FRBZs=[None]`; it saves `temp.pdf` by default (`save=True`) and closes the figure unless `showplot=True`.
10. `luminosity_function = 3` fails (`energetics.vector_cum_gamma_linear` calls `embed()` after a failed interpolation and then uses an unset variable); `luminosity_function = 1` is wired to start a debugger in `Grid.init_luminosity_functions`.
11. Importing `zdm.repeat_grid` (which `zdm.loading` does) changes the module-level spline settings of `zdm.energetics` from (-9, 6, 1500) to (-10, 6, 16000).
12. The mean of the tabulated `p(DM_cosmic|z)` is 2.5 to 3% below `pcosmic.get_mean_DM` at z = 1 to 2 with the default `dmmax`. *Explained in notebook G6: it is the heavy high-DM tail cut off at `dmmax`; the gap closes as `dmmax` grows.* A residual +0.6% at z = 0.1 that does not depend on the cell size is not explained.
13. `survey_dict`/`State` `halo_method = 1` fails with `ValueError: assignment destination is read-only` under pandas 3 (arrays taken from the DataFrame are read-only; `survey.process_dmhalo` modifies them).
14. `Wmethod = 1` gives width weights `s.wplist` summing to about 1.8 rather than at most 1 (not investigated), and the `"updated"` scattering preset needs several GiB for a 250 x 700 grid.
15. `np.trapz` no longer exists in NumPy 2; avoid it in new code.

Likelihood values depend on the grid resolution by design (the model is a probability per cell), so the notebooks only compare numbers at one resolution.
Notebook D5 covers resolution and convergence for the grid, the beam and the width bins.
16. `loudas_model.get_pmr_gz` raises `IndexError` when the first grid redshift equals the first tabulated redshift (0.01), e.g. `nz=250`; patch `fix3_loudas_lowest_redshift.patch`. *Fixed on the `tutorials` branch.*
17. The data file `p_mr_distributions_dz0.01_z_in_0_2.0.h5`, the default of `loudas_model`, is not tracked on `main` (`.gitignore` has `*.h5`). *On the `tutorials` branch it is tracked (force-added) in `zdm/data/optical/`, the lowercase directory the code reads; `main` also has a separate `zdm/data/Optical/` that differs only by case.*
18. Several scripts in `zdm/scripts/Path/` are out of date: `path_interface.py` (`opt.host_model` no longer exists) and `estimate_path_priors.py` (`run_path` now returns a dictionary). The upstream `astropath` and `FRB` notebooks (`docs/nb`) also have failing cells (`FRB_example`, `P_U_x`, `FRB_Galaxies`, `FRB_Host_Associations`).
19. `papers/CombinedPathzDM/MCMC/run_CRAFT_slurm.sh` refers to `Input/ics_path_mcmc_inputs.json`, which is not among the shipped input files (the shipped one is `path_mcmc_inputs.json`), and that file uses `pU_method = 1`, valid only for its synthetic catalogue.
20. In the committed MCMC scripts the analysis hard-codes the stuck walkers (`badlist = [11, 39]` in `visualise_Bridget_MC.py`). In the chain this refers to two walkers whose log posterior is exactly 0 at every step; the cause (a likelihood that never evaluated?) has not been investigated.
21. `run_Bridget_MC_slurm_v1.sh` repeats its command six times (600 steps) but the stored chain it is said to have produced has 2,400 steps, and `BridgetMC/Surveys/short_fake_CRACO_900.ecsv`, the survey it fits, is not in the repository.
22. Every MCMC step rebuilds the incomplete-gamma spline (`init_igamma_splines`, `NSpline` = 16000 after `import zdm.loading`) and the width convolution (`WNInternalBins` = 10000): together they dominate the cost of a step and do not depend on the grid size. See B2.
23. `average_grids.py` says example MCMC outputs are in `zdm/data/MCMC/`; until `example.h5.gz` (used by B3) was added that directory held only parameter files.
24. `repeat_Grid.calc_expected_repeat_bursts` divides by `Rgamma + 2`, so `Rgamma = -2.0` exactly raises `ZeroDivisionError` (the integral over the repeater rate distribution becomes logarithmic there and is not special-cased).
25. `MCMC_wrap.py` parsed `--zmax` and `--dmmax` as integers, so decimal values were rejected. *Fixed on the `tutorials` branch (`fix4_mcmc_wrap_float_args.patch`).*
26. `energetics.vector_cum_broken_schechter` raises `NameError: name 'floor' is not defined` when its break energy is more than 10^10 below its cut-off (`_broken_schechter_upper_gamma` also refers to an undefined `Spline_Min`).
27. `pcosmic.iterate_C0` defaults to `Niter=10`, which has not converged at low redshift (the mean of the distribution over its own range is 1.039 at z = 0.1 and 1.014 at z = 0.5; with 100 iterations it is 1.0000), and it is calibrated to delta < 10. It only affects `get_zdm_grid(orig=True)`; the default uses a table from the `frb` package.
28. The docstring of `astropath.path.PATH.init_theta_prior` gives `scale = 2.0` as an example of `exp(-2*theta/phi)`, but the code in `astropath/bayesian.py` uses a decay length of `phi * scale` (so `scale = 2.0` would be `exp(-theta/(2*phi))`). F1 follows the code.

## Series notes

How the series was built is recorded in `series_handoff.md`: the plan and the decisions taken, what each notebook covers, the numerical results checked while writing it, and the problems found in the code along the way (the known issues above are a summary of those). It is a working log rather than documentation. At the moment it sits next to this file, and it is due to move to `claude_prompts/`, where the project keeps its logs of work done with Claude; look there if it is no longer here.

