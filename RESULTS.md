# Results: predicting HSE06 band gaps of MOFs from PBE

This page reports how well the high-fidelity band-gap predictor I added to
SciLink works on public data. SciLink itself is by Maxim Ziatdinov and the
SciLink team ([original repository](https://github.com/ziatdinovmax/SciLink)). Every number and figure comes from stored benchmark outputs in
[`benchmarks/qmof_fidelity/results/`](benchmarks/qmof_fidelity/results/).
The figures are drawn by [`figures/make_figures.py`](figures/make_figures.py),
which reads those files and refits nothing.

## Three ways to get a high-fidelity estimate

The High-Fidelity Prediction tab offers three evidence paths. The user picks
one, and nothing runs until they ask.

| | Evidence path | What it does | Used when |
|---|---|---|---|
| **1** | **Public paired data** | Learns the PBE → HSE06 correction from 10,810 paired MOFs in QMOF and predicts the target's HSE06 gap with a 90% error bar, or refuses. If the MOF is already in QMOF, it returns the stored value. | The target is a MOF on QMOF's computational protocol. |
| **2** | **Search literature** | Finds up to four comparable published studies and lists their values with method and source. Every record stays unapproved until the user checks it, and literature text is never used for training. | Published values exist, but public paired data does not cover the target. |
| **3** | **Plan reference calculations** | Plans 5–20 reference calculations for the user to run (it never launches them). It then calibrates on the user's results and predicts other structures within the calibrated range, refusing if the calibration doesn't beat a simple baseline. | The target is outside the public data, e.g. a rare-earth MOF at a different level of theory. |

**Sections 1–4 test path 1.** Paths 2 and 3 have no benchmark numbers yet;
section 5 lists what has been checked for them. Section 4 shows where path 1
reaches its limit and path 3 takes over.

## Setup

**Data.** The QMOF database (Rosen et al., *Matter* 2021; *npj Comput. Mater.*
2022). We use the 10,810 MOFs that have both a PBE band gap and an HSE06 band
gap computed on the same PBE-D3(BJ) geometry.

**Model.** A gradient-boosted model learns the *correction* (HSE06 − PBE) from
the following inputs:
- the PBE gap,
- elemental composition,
- unit-cell shape and density,
- the magnetic moment,
- the local coordination of the metal sites.

Each estimate comes with a 90% error bar. The bar's width is set from held-out
errors, separately for magnetic and non-magnetic MOFs and, where data allows,
per metal.

**Refusals.** The tool gives no number when:
- the target is far from the training data in feature space,
- a magnetic target has fewer than 30 magnetic analogs with the same metal, or
- validation is weak.

**Test sets.** Each test holds a set of MOFs out of training and predicts them:

| Test | Held out | Test MOFs |
|---|---|---|
| Random rows | random 20% of MOFs (easiest; for reference) | 2,190 |
| Unseen formulas | 20% of MOFs grouped by reduced formula, so no formula is in both sets | 2,139 |
| No Yb | every Yb-containing MOF | 36 |
| No lanthanides | every MOF containing La–Lu | 1,251 |
| No Zr | every Zr MOF | 8 |
| No magnetic TM | every spin-polarized transition-metal MOF | 1,327 |

The two baselines are the PBE gap used as is, and a linear fit
HSE06 ≈ a·PBE + b trained on the same rows as SciLink.

## 1. Predicted vs. reference HSE06

![Parity plot](figures/fig1_parity.png)

**Shows.** On the unseen-formula test, PBE sits systematically below the
diagonal: mean error 1.54 eV and R² = −1.49 against HSE06. SciLink's estimates
fall on the diagonal, with mean error 0.20 eV and R² = 0.92 on the 2,021 MOFs
it answered. It answered 94.5% of the test set and declined the rest.

**Limitations.** The reference is QMOF's HSE06, which is itself a computed
value, not an experimental band gap. Errors are largest at small gaps: 0.45 eV
for the 67 answered MOFs below 2 eV, against 0.17–0.21 eV above. QMOF has
few such MOFs.

## 2. SciLink vs. a linear PBE→HSE06 fit across held-out tests

![Error across held-out tests](figures/fig2_holdouts.png)

| Test | PBE as is (eV) | Linear fit (eV) | SciLink, all MOFs (eV) | SciLink, answered (eV) | Answered | Inside 90% bar |
|---|---|---|---|---|---|---|
| Random rows | 1.515 | 0.430 | 0.199 | 0.200 | 94.0% | 94.9% |
| Unseen formulas | 1.544 | 0.446 | 0.206 | 0.203 | 94.5% | 94.5% |
| No Yb | 1.411 | 0.423 | 0.128 | 0.132 | 97.2% | 100% |
| No lanthanides | 1.438 | 0.398 | 0.188 | 0.184 | 97.0% | 95.4% |
| No Zr | 1.559 | 0.475 | 0.092 | 0.092 | 100% | 100% |
| No magnetic TM | 2.514 | 1.007 | 0.524 | — | 0% (all refused) | — |

**Shows.** SciLink halves the linear fit's error or better on every test where
it answers. Its error stays about the same when whole chemical families (Yb,
all lanthanides, Zr) are missing from training. When every magnetic
transition-metal MOF is held out, it refuses all 1,327 of them instead of
guessing. Forced to answer, its error there would be 0.52 eV, much worse than
elsewhere, which is why the refusal rule exists.

**Limitations.** The no-Zr test has only 8 MOFs, and the no-Yb test 36, so
their errors are less certain than the large tests'. "All MOFs" uses the
model's estimate even for MOFs SciLink would refuse, so both SciLink columns
are compared on the same rows as the baselines.

## 3. Per-metal error bars

![Per-metal error bars](figures/fig3_per_metal.png)

| Metal | Test MOFs | Inside bar, before | Inside bar, after | Median bar before (± eV) | Median bar after (± eV) |
|---|---|---|---|---|---|
| Cd | 360 | 94.7% | 95.0% | 0.40 | 0.39 |
| Zn | 351 | 92.0% | 91.7% | 0.40 | 0.39 |
| Cu | 336 | 75.3% | 92.0% | 0.40 | 0.66 |
| Ag | 178 | 96.1% | 94.9% | 0.40 | 0.39 |
| Co | 89 | 74.2% | 88.8% | 0.77 | 0.89 |
| Mn | 83 | 92.7% | 96.4% | 0.77 | 0.77 |
| Na | 58 | 96.6% | 100% | 0.40 | 0.39 |
| Hg | 56 | 94.6% | 94.6% | 0.40 | 0.39 |
| K | 54 | 92.5% | 96.3% | 0.40 | 0.39 |
| Pb | 48 | 100% | 97.9% | 0.40 | 0.39 |
| Ca | 43 | 95.3% | 97.7% | 0.40 | 0.39 |
| Li | 39 | 94.7% | 97.4% | 0.40 | 0.39 |
| Ni | 36 | 48.6% | 86.1% | 0.40 | 0.92 |
| Nd | 34 | 93.9% | 97.1% | 0.40 | 0.39 |
| Tb | 33 | 93.9% | 93.9% | 0.40 | 0.39 |
| Gd | 30 | 96.7% | 100% | 0.40 | 0.39 |

**Shows.** A single error bar for all metals was too narrow for Cu, Co and Ni:
fewer than half of the Ni true values fell inside it. Error bars sized per metal
(for metals with at least 30 training MOFs) bring every common metal to 86% or
more, close to the 90% target. They do this by widening the bar only where that
metal's errors are larger, while the other metals' bars stay as narrow as
before.

**Limitations.** "Before" is the previous model version, and "after" also
includes the new metal-coordination features, so the change is not due to the
per-metal bars alone. A MOF with several metals counts under each of them.
Metals with fewer than 30 training MOFs fall back to the shared bar.

## 4. Yb blind test

![Yb blind test](figures/fig4_yb_blind_test.png)

**Shows.** The model was trained with every Yb-containing MOF removed, then asked
to predict all 36 Yb MOFs in QMOF. It answered 35, with a mean error of 0.13 eV,
and every true value fell inside its 90% error bar. PBE alone is off by
1.41 eV on the same MOFs. It refused one, a small phosphorus-containing MOF (C2H6O12P2Yb2) that lay
outside its training domain.

**Limitations.**
- **QMOF's Yb coverage is small:** 36 MOFs in all, so this test is useful but
  not definitive.
- **The 4f electrons are frozen in QMOF's data.** QMOF computes Yb (and the
  other lanthanides from Pr to Lu) with pseudopotentials that keep the 4f
  electrons frozen in the core. The predictor therefore reproduces *that* HSE06
  level of theory.
- **No extrapolation to explicit-4f, +U or spin-orbit calculations.** Its
  answers do not transfer to those settings, and the tool refuses or warns when
  a user requests them.
- **Calibrate for a specific rare-earth target.** Here the recommended path is
  the tool's own calibration with 5–20 of the user's reference calculations.

## 5. Paths 2 and 3: what is checked so far

These paths have no accuracy benchmark yet, so this section lists what has
been checked instead.

**Path 3 (plan reference calculations): safeguards checked by automated tests.**
The tests in [`test_fidelity_campaign.py`](tests/test_fidelity_campaign.py) and
[`test_fidelity_prediction.py`](tests/test_fidelity_prediction.py) run on
synthetic structures and confirm that the tool:
- plans for **one lanthanide at a time**, and refuses a target that contains two;
- calibrates only on **5–20 reviewed pairs from at least 5 independent
  structure groups** computed with the same methods, geometry and electronic state;
- predicts other structures **only inside the calibrated range and the same
  electronic state**, and lists the rest with the reason.

**Path 3: a check against experiment before calibrating.** Each plan for a
lanthanide target includes the published band gap of that lanthanide's oxide
(Ln₂O₃). This tells the user how far HSE06 with explicit 4f electrons is from
experiment for that element. For the two lanthanides closest to this work:

| Oxide | Measured gap (eV) | HSE06, 4f in valence (eV) | HSE06 − measured (eV) |
|---|---|---|---|
| Yb₂O₃ | 4.9–5.05 | 3.24 | −1.73 |
| Eu₂O₃ | 4.4 | 2.5 | −1.90 |

*Source: Gillen, Clark & Robertson, Phys. Rev. B 87, 125116 (2013), Table 2.*

HSE06 places empty 4f states inside the gap for these elements. A calibration
to HSE06 would reproduce that error, so the user should confirm the
high-fidelity method suits the target before running the plan.

**Path 2 (search literature): not benchmarked.** The search runs through the
Edison Scientific literature service and needs an Edison API key. No search
results are recorded for this page. Its tests in
[`test_fidelity_chat_tools.py`](tests/test_fidelity_chat_tools.py) check only
the rules around the search: results are never marked usable for training, the
answer is capped at 900 words, a repeated query is served from the session
cache, and a missing key gives a clear error.

**Known gap.** If the target is itself a QMOF structure, the reference planner
can currently pick that same structure as a calibration slot. Until this is
fixed, remove that slot from the plan by hand.

## Overall limitations

- **Scope.** All results are for MOF band gaps, PBE → HSE06, on QMOF's
  computational protocol. Other properties, functionals or material classes
  would need their own paired data.
- **What the error bars mean.** They are empirical 90% intervals from held-out
  error, not guarantees for a single MOF.
- **Strongly correlated or magnetic systems.** Systems unlike anything in QMOF
  are refused rather than predicted. Such a refusal is the correct output, not a
  failure.
