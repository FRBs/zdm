# zdm tutorial series: handoff notes (updated 2026-12-01)

## What exists
Twenty-six notebooks in `zdm/notebooks/` (the user's tutorials branch) or `zdm/notebooks/tutorials/` (see the README there for the map):
00_start_here, 01_surveys_and_grids, 02_the_state, 03_likelihoods, A1_z_from_dm, B1_parameter_scans,
C1_repeat_grid, D1_grid_internals, E1_maximum_likelihood, the second batch A2_forecasts, A3_simulations, D5_resolution, and the D/E batch D2_widths_and_scattering, D3_dm_pieces, D4_energetics, E2_gamma_function, E3_macquart_relation, E4_cosmic_dm_distribution. All were executed top to bottom against `main`
(commit 299ad43, 2026-11-30, after PR #92 `local_DTD`) plus the `survey.list_surveys` patch and the two fix patches, and are saved with outputs.
The three patches were re-checked against that commit: they apply cleanly, and the full suite passes (38 tests).

Plus: `README.md` (index, conventions, known issues), `zdm/tests/test_tutorial_notebooks.py`
(valid + links always; execution only with ZDM_TEST_NOTEBOOKS=1), and `survey_list_surveys.patch`
(`git apply` it from the repo root or `zdm/`; notebooks 00 and 01 call `survey.list_surveys`).

## Plan (agreed)
Core path 00-03, then tracks: A use the model, B fit the model, C repeaters, D under the hood, E background.
Planned, not written: the advanced numerics track G only (G1 Energetics, G2 Beams, G3 Source evolution, G4 Widths/scattering, G5 Repeaters, G6 DM grid, G7 Profiling). F7 deferred.
(B2 and B3 are on hold: a useful chain probably will not run in notebook time.) The old `docs/nb` notebooks are untouched; revisit them
(repair/delete/incorporate) after the series is reviewed. Source material for E2-E4: Gamma_function, Omegab_H0, Median_DMcosmic.

## Open decisions
* Patches for the two May-2026 regressions (README known issues 1-2) are drafted in `patches/`: review and apply, then the notebooks' workaround text can be dropped.
* Location of the series (`zdm/notebooks/tutorials/` was my choice) and whether it replaces `docs/tutorials.rst` content.
* Review the first batch before the second is written.

## Not verified
* The notebooks were run in a sandbox (Python 3.12, one core), not on your machine.
* The exercises in each notebook have not been run.
* A1's coverage numbers (10 of 14 and 14 of 14) are from 14 FRBs and the default State: a rough check only.
* The pytest module's execution test was exercised on only a couple of notebooks.

## Decisions recorded
* gamma stays a cumulative index everywhere for now (docstring wording only).
* Resolution dependence of likelihoods is by design; a change to how likelihoods are computed is out of scope for now. A single D5 notebook will cover resolution of the grid, beam and widths.

## Notes for the planned D4 (energetics and source evolution)
PR #92 added source-evolution options 2-5 (power-law DTD, globular-cluster rate, mixed GC + SFR, lognormal DTD) with parameters `pl_beta`, `pl_tmin`, `pl_tmax`, `f_GC`, `k_type`, `lognorm_tau`, `lognorm_sigma`.
The review log in `claude_prompts/local_DTD_prompts.md` records open recommendations (lognormal mode mixes Planck18 and zdm cosmologies and is slow; no clip on `f_GC`), so D4 should say so rather than present those modes as settled.

## Findings from the D/E batch (details in the README known issues 10-15)
* Luminosity functions 1 and 3 do not run; importing `loading` changes the energetics spline settings globally; tabulated p(DM_cosmic|z) mean is 2.5-3% low at z=1-2; `halo_method=1` fails under pandas 3; `Wmethod=1` weights sum to 1.8.
* lC and lEmin are degenerate: the prediction is unchanged if lC is shifted by gamma x (change in lEmin) (checked to 6 digits for lEmin 30 to 34).

## Patch set (all apply cleanly together to main 299ad43)
`survey_list_surveys.patch` (needed), `add_states_cases.patch` (needed: states.cases/scats/reps, used by 02 and 03), `fix1_minimise_const_only_bounds.patch`, `fix2_pn_double_counting.patch`.
`states.cases` has seven entries; the earlier notebooks listed only five (missing the two HoffmannRepeaters26 sets). `load_state("JamesSFR22")` prints a stray debug line ("NOMS").

## Track F (hosts), written 2026-12-02
F1 PATH basics, F2 priors from the DM, F3 host models (+ image completeness, pU_method 0 only), F4 combined likelihood p(xopt|xrad), F5 toy MCMC (advanced; assumes the MCMC series B2/B3, not yet written).
Inputs supplied by the user: the Loudas 2.0 .h5 file; the simple-model best-fit vector [k, 6 weights] = [-0.1285, 0, 0, 0.968, 0.5112, 0.2012, 0]; the Loudas best fit fSFR = 3.0 (a plateau value: the likelihood rises very slowly above 3, so 3 was adopted).
F7 (injection and recovery, BridgetMC) deferred: needs a large catalogue and a long run. A4 (host galaxies) replaced by track F.
Patch fix3 (loudas lowest redshift) added. Known issues 16-19 added to the README.
Not checked: whether the Legacy Surveys / Pan-STARRS completeness numbers in papers/pathpriors/pO_g_mr/fit_pogmr.py may appear in a public tutorial (F3 uses only the CRAFT FORS2 file and quotes the paper for the others).

## B2 and B3 (written 2026-12-08)
B2 shows the parameter file, the options of MCMC_wrap.py, one log-posterior call, a profile of a step (the incomplete-gamma spline and width convolution dominate; neither depends on grid size), the speed-up NSpline = 1500 + WNInternalBins = 1000 (a step goes from 4.4 s to 0.6 s with an identical log posterior at 50 x 140), why beam/width bins = 1 is NOT a speed-up and distorts the rate, and a toy mcmc_runner chain. NSpline is deliberately only in B2.
B3 analyses the user's real chain (Bridget simulation, 40 walkers x 2400 steps, 11 parameters): finds stuck walkers from the data (11, 39), shows the shipped burn-in of 200 is too short, autocorrelation times, corner plot with truths, and a posterior-predictive p(z|DM) using the shipped CRAFT_CRACO_900 survey (the fake survey the chain was fitted to is not in the repo). Needs the 20 MB chain file (not in git).
Patch fix4_mcmc_wrap_float_args.patch (float --zmax/--dmmax): applied by the user.
## Advanced numerics track G (planned): G1 energetics numerics (time the spline table, compare NSpline options with the slow mpmath integral, plot every energy function incl. Schechter, power law, broken forms), G2 beams, G3 source evolution, G4 widths/scattering, G5 repeaters, G6 DM grid, G7 profiling. Builds on D5, E2, B2.

## C2 and the F3 extension (2026-12-09)
C2 (repeater fits): reads papers/2026_FitRepetition; six CHIME declination bins (16 repeaters, 476 singles); breaks the log-likelihood into terms (repeaters: number, DM, SNR, pReps; singles: number, DM, SNR; 2D for localised repeaters); scans Rgamma, lRmin, lRmax. Rgamma peaks at the published -2.2 (steep fall towards shallow index), lRmin peaks near -4.23, lRmax is flat above 2. pReps adds only a mild constraint. Assumes the Pn patch. Uses scat="orig" (the paper's CHIME.py uses "updated", several GB). Found: Rgamma = -2.0 exactly divides by zero (known issue 24).
F3 now also fits the Pan-STARRS and Legacy completeness curves (cleared by the user as published) and computes P(U) for FRB 20190611B: FORS2 up to 1.6%, Pan-STARRS 16-18%, Legacy 2-6% under three models. The paper quotes 1.8% / 18% / 52%, so FORS2 and Pan-STARRS agree in size but Legacy does NOT (the script's Legacy data give m50 about 24, deeper than Pan-STARRS at about 21.8). Unresolved: ask the user which Legacy curve the paper used. F3 says so openly.
## State of the user's tutorials branch (checked 2026-12-09, commit 9e740c1)
On it: list_surveys, add_states_cases, fix1, fix2, fix3 (optical.py <=), the Loudas 2.0 file (under zdm/data/Optical/ with a capital O, which is the WRONG directory on case-sensitive systems: the code reads zdm/data/optical/), 26 notebooks in zdm/notebooks/ (identical to the delivered ones except a trailing empty cell in eight), 12 .ipynb_checkpoints files committed.
NOT on it: fix4 (MCMC_wrap float args), any of the test files, the B3 chain / thinned chain.

## B3 rewritten around a small example chain (2026-12-09)
B3 now reads zdm/data/MCMC/example.h5.gz (87 KB): 11 walkers (original numbers [11, 0, 4, 8, 13, 17, 22, 26, 30, 34, 38]; 11 is a stuck one), parameters gamma/sfr_n/alpha, first 1500 of 2400 steps, float32, parameter names and provenance stored as HDF5 attributes. It must be committed (the .gz name avoids the *.h5 gitignore rule).
In this short example burn-in 700 is used; the log posterior settles by step ~474 but the medians of sfr_n and alpha keep rising with burn-in (alpha 0.4 -> 2.3 from burn 200 -> 1000), the chain is ~10-13 tau, ~100 independent samples. Truth is in the 68% interval for all three; sfr_n-alpha correlation 0.97. Posterior predictive p(z|DM) fixes the other six parameters at truth.
The thinning script (make_thinned_chain.py) was a one-off; the user suggested it could become a routine in MCMC_analysis via a patch (not done; offered).

## add_thin_chain.patch (2026-12-09)
Adds to zdm/MCMC_analysis.py: find_stuck_walkers(log_prob, accepted, n_iterations, min_acceptance), open_chain(filename) -> (backend, info) (handles .h5.gz), thin_chain(infile, outfile, parameter_names, keep, ngood, nstuck, max_steps, stride, dtype, compress, note) (writes .h5 or .h5.gz). Test: zdm/tests/test_mcmc_thin_chain.py (6 tests). Applies cleanly to main (299ad43) and to origin/tutorials (4b6b498); regenerates example.h5.gz exactly (same arrays and attributes) from the full chain. Optional: no notebook needs it.

## Track G started (2026-12-09)
Written: G1 (energetics numerics), G6 (cosmic-DM grid numerics), G7 (profiling). Planned: G2 beams, G3 source evolution, G4 widths/scattering, G5 repeaters.
G1 findings: table build is linear in NSpline (0.045 s at 250 -> 2.4 s at 16000); in-range relative error 1e-2 (250), 1.7e-5 (500), 2.3e-7 (1500), 5.6e-9 (4000), 2e-11 (16000), independent of gamma, largest in the exponential tail; silent extrapolation below the range is accurate (<=4e-4 even 1e5 below); evaluation speed ~10 M/s (gamma spline), ~95-160 M/s (power laws), exact mpmath 5e3/s; a likelihood is unchanged to 1e-6 even at 250 points. NameError in vector_cum_broken_schechter when Eb/Ecut < 10^SplineMin (known issue 26).
G6 findings: the E4 mean shortfall is the heavy tail cut off at dmmax (ratio at z~1: 0.941/0.975/0.990/0.997/1.001 for dmmax 3000/7000/14000/28000/56000); default C0 is the table from frb.dm.cosmic (mean 0.998-0.9997); iterate_C0 (orig=True) with Niter=10 is NOT converged at low z (1.039 at z=0.1) and is calibrated to delta<10 (known issue 27); residual +0.6% at z~0.1 independent of cell size unexplained.
G7 findings: default grid build ~7 s, 60 evaluations of the energy spline = ~65% of it; width convolution ~1 s fixed; likelihood ~0.115 s (also energy-function dominated); memory 288 bytes per cell (~200 MB at 500x1400, per survey); time ~0.9 s + 8.9 s per million cells.
User asked (2026-12-09): P(U) depends on the parameter state. Checked: across all 7 published sets Legacy P(U) for FRB 20190611B is 2.0-2.9% (Marnoch), 5.9-7.3% (Loudas f=3): state cannot explain the paper's 52%; the paper is arXiv:2609.04765 (the combined PATH+zDM paper, 'Through a glass, darkly').

## Where the paper's 1.8% / 18% / 52% is (checked 2026-12-09, arXiv:2609.04765, HTML copy)
Section 4.2 ('Probability of redshift given the true host is unseen'), the sentence immediately below Eq. 44 and Figure 6: 'We note that for this particular FRB, the probability P(U) varies greatly between the three cases, being 1.8% for VLT/FORS2 images, 18% for Pan-STARRS (Chambers et al. 2016), and 52% for Dark Energy Spectroscopic Instrument Legacy Imaging Surveys (Dey et al. 2019).' It is in the running text, not in a table. The Figure 6 caption: 'hypothetical images taken with different instruments/surveys, with sensitivity characterised as per C. W. James et al. (2026)' (the PATH-priors paper, arXiv:2606.10538). The paper does not state the host model for those numbers. Not found in any table.
