# Change log — `dmhost_z` branch (hostz paper)

In the code, changes are marked with `# CHANGED (YYYY-MM-DD): ...`. Known problems that
are not fixed yet are marked with `# TODO (review YYYY-MM-DD): ...`.

---

## 2026-12-06 — code review, fixes, cleanup, merge with `main` (with Claude)

### 1. Bug fixes in the hostz scripts (commit `f5cd44e`)

- **log10 vs natural log in the MCMC scripts.** `zdm` likelihoods
  (`iteration.get_log_likelihood`) are **log10**, but emcee expects **ln**. The posteriors
  were too wide by about sqrt(ln 10) ≈ 1.5, because emcee was sampling L^0.434 instead of L.
  The `log_probability` functions now return `lp + np.log(10.) * logL` in:
  - `mc_hostz.py`
  - `mc_hostz_meer_sims_gauss.py` (this also puts the likelihood on the same ln scale
    as the Gaussian prior on mu)
  - `many_grids.py` (MeerTRAP MCMC)

  → Any MCMC chains, corner plots or numbers from these scripts made before this date
  need to be re-run.
- **`plotstuff.py` / `plotstuff_sigma.py`, functions `calc_per` and `howmany`.**
  - They used to sum the log10-likelihood over mu (or sigma) and then use
    `summed - min(summed)` as a linear pdf, which is not a posterior. They now marginalise:
    `p(n_z) ∝ Σ_mu 10**(logL - max logL)`. NaN and -inf values count as 0.
  - `howmany` summed over the wrong axis, so `np.interp` crashed. It now sums over axis 1.
  - `np.trapz` was removed in NumPy 2. The scripts now use `np.trapezoid` when it exists and
    fall back to `np.trapz`.

  → Any n_z percentiles from `calc_per` / `plotslice` made before this date are wrong and
  need to be recomputed.

### 2. Cleanup and documentation (commit `f5cd44e`)

Files: `many_grids.py`, `many_grids_sim_meertrap.py`, `mc_hostz.py`,
`mc_hostz_meer_sims_gauss.py`, `degeneracies.py`, `degeneracies_sig_host.py`, `plotstuff.py`,
`plotstuff_sigma.py`, `run_nz_slice.py`, `run_nz_slice_sigma.py`.

- **Added:** module docstrings (purpose, how to run, input and output files, which script
  reads which output), numpy-style docstrings for every function, and section headers.
- **Behaviour is unchanged.** No parameter values, ranges or grids, file names, survey
  lists, or commented-out toggles were changed. The different ranges in different files are
  test settings and were kept on purpose. This was checked by comparing each file's code
  structure (AST, with docstrings removed) before and after. The only code differences are:
  - unused imports removed (including `from turtle import color`);
  - `if __name__ == "__main__":` guards added around the module-level runs, so the scripts
    can be imported without starting a computation;
  - unreachable `return` after `sys.exit()` removed;
  - dead `OK = s.zlist` / `ds = 4` assignments removed;
  - the stray crash lines `ladfs` / `klasdfa` removed;
  - in `degeneracies*.py`, the global parameters moved to the top of the file (values
    unchanged).

### 3. Known problems flagged but NOT fixed (`TODO (review 2026-12-06)` in the code)

- **`compute_likelihood`** (`many_grids*.py`): masking survey arrays also masks the
  `zlist`/`nozlist` index arrays, but their values are not renumbered, so they can point to
  the wrong FRBs.
- **Mock-survey `sampling()`** (`degeneracies*.py`, `many_grids_sim_meertrap.py`):
  - `GenMCSample` column 3 is s = SNR/SNR_thresh, not SNR, so the SNR cuts and the written
    SNR values are inconsistent. The mocks are biased toward bright, low-z FRBs.
  - The number of FRBs overshoots `nfrbs`.
  - `WIDTH` is written as -1 while the CRAFT survey has `WDATA: 1`.
- **`many_grids_for_meer`:** the Z and WIDTH columns are swapped, and `None` is written in
  the mu column. In `sample_and_mcmc`, `lmean`/`lsigma` look swapped and the results are
  reset on every loop iteration.
- **`get_grid`:** lookups use exact float equality, `np.loadtxt` runs on every likelihood
  call (slow), and it returns `None` instead of -inf when no row matches.
- **`run_nz_slice*.py`:** adds (`+=`) into an existing `<arrayname>.npz`, so re-running a
  configuration adds onto the old results.
- **`plotstuff*.py`:**
  - the `calc_per` n_z axis is `arange(-2.2, 5.2, 0.37)`, but the grid is
    `linspace(-2.2, 5.2, 20)`, so the labels are shifted by about −0.16 at n_z = 1;
  - the `imshow` extent is off by half a cell;
  - the contours labelled "10/50/90%" are percentiles of the log-likelihood values, not
    confidence regions;
  - `plotslice` draws the truth line at n_z = 0 for n_z = 1 simulations.
- **`degeneracies*.py`:** `macquart_plot` drops or duplicates FRB points; `bigplot` loads
  ICS 892/1632 but never uses them.
- **`mc_hostz.py`:** uses only the DSA likelihood (`log1`) although the input file also has
  CRAFT_ICS_1300; the burn-in that is removed is only about 16 steps.

### 4. Merge of `origin/main` into `dmhost_z` (merge commit `cae0d67`)

The branch was 144 commits behind `main`. The merge brings in all of `main`'s changes
(delay-time-distribution and GC source evolution, new energetics, PATH likelihoods, MCMC
rewrite, survey and optical updates, tests, ...). Conflicts were resolved as follows:

| File | Resolution |
|---|---|
| `zdm/grid.py` | **kept `Grid.update()`** (deleted on `main`) with the n_z host-DM mask; took `main`'s `self.ddm` fix in `GenMCFRB` |
| `zdm/figures.py` | kept the branch's `plot_grid` customisations (`myaxes`, `it`, `inbetween`, `bigplot`, `power_host`, ...) **and** added `main`'s `alevels` / `other_alevels` / `legend_loc` |
| `zdm/iteration.py` | took `main`'s PATH and negative-DM penalty handling; kept the branch's clipping of stale `nozlist` indices |
| `zdm/pcosmic.py` | `get_dm_mask` now accepts `(lmean, lsigma)` **or** `(lmean, lsigma, n_z)`; n_z defaults to 0. Without this, `main`'s callers that pass 2 parameters would crash |
| `zdm/misc_functions.py` | took `main` (`width_test` was removed upstream). `initialise_grids` still passes `n_z` |
| `zdm/MCMC.py` | took `main`. This drops the branch's hard-coded DSA debugging hack; the hostz work uses `MCMC_for_slices.py`, which is unchanged |
| `zdm/survey.py` | took `main`'s Galactic-latitude cut |
| `zdm/scripts/run_slice.py` | kept the `zdm.zdm` imports and `MCMC_for_slices`, with `main`'s call signature |
| `papers/MeerTRAP/plot_z_comparison.py` | kept the branch version |

**Fix needed after the merge:** `zdm/survey.py` `init_zs` used
`self.frbs["Z"].values[high_dm] = -1.0`, which fails with pandas ≥ 3 because `.values` is
read-only there. It is now a `.loc` assignment. This code path is reached now because
`main`'s `DSA.ecsv` contains non-localised FRBs. The same bug is on `main`.

**Survey data from `main`** (this changes likelihood values):
- `DSA.ecsv`: 59 FRBs instead of 47, because `main` adds non-localised DSA FRBs. Your local,
  uncommitted removal of FRB 20220319D is kept.
- `MeerTRAPcoherent.ecsv`: 11 real FRBs instead of the 1-entry file the branch had.
- `MeerTRAPincoherent.ecsv`: real FRBs instead of the dummy entry.

**Check that n_z still works after the merge** (lmean 2.18, lsigma 0.42, H0 67, logF −0.49;
log10 L, with the total grid rate in brackets):

| survey | n_z | before merge | after merge |
|---|---|---|---|
| DSA | −1 / 0 / 1 / 3 | −204.77 / −204.02 / −203.97 / −207.22 (47 FRBs) | −194.28 / −193.80 / −193.62 / −193.82 (59 FRBs) |
| CRAFT_ICS_1300 | −1 / 0 / 1 / 3 | −79.99 / −79.95 / −80.06 / −81.43 | −82.92 / −82.76 / −82.71 / −83.69 |
| MeerTRAPcoherent | −1 / 0 / 1 / 3 | −38.08 / −38.60 / −39.16 / −40.39 (1 FRB) | −48.00 / −47.80 / −47.74 / −48.58 (11 FRBs) |

The n_z dependence of the grids is preserved. For example, the ratio of total DSA rate at
n_z = 3 to n_z = −1 is 0.9217 before and 0.9219 after. The likelihood values change because of
`main`'s new survey data and library changes. For CRAFT the best n_z on this coarse 4-point
check moves from 0 to 1.

### 5. Not changed (needs a decision)

- `zdm/MCMC.py` on **`main`** has the same log10-vs-ln problem: `calc_log_posterior` returns
  a log10 sum straight to emcee. `MCMC_for_slices.py` on this branch has it too. Not changed,
  because other people's results depend on it — raise it with the zdm maintainers.
- Local, uncommitted edits were left as they were: the `from zdm.zdm import ...` path
  workarounds in `zdm/parameters.py` and `zdm/data_class.py`, `psnr=True` in
  `MCMC_for_slices.py`, `DSA.ecsv`, `hostz.ipynb`, data files, and
  `papers/MeerTRAP/plot_z_comparison.py`. A backup is in `git stash list` as
  "pre-merge local edits ... 2026-12-06".

### 6. Survey data adopted for the analysis (commit after `29975a3`)

- `zdm/data/Surveys/DSA.ecsv`: `main`'s updated file (with the non-localised DSA FRBs)
  **without FRB 20220319D** (z = 0.0112). This removal is now committed; before, it was
  only a local edit. 59 FRBs. The 47 → 59 comparison in section 4 already excluded
  20220319D in both cases.
- `zdm/data/Surveys/MeerTRAPcoherent.ecsv`: `main`'s version (11 FRBs), already in the
  merge commit `cae0d67`. No change needed.
