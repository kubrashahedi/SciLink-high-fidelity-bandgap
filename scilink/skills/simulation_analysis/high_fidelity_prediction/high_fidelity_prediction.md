---
description: On-request, engine-independent workflow for assessing and predicting high-fidelity material properties from lower-fidelity results.
computes: [high_fidelity_property_estimate]
requires: [low_fidelity_result]
---

## Overview

Run only after the user requests a high-fidelity estimate, literature review,
or reference-campaign plan. Do not start searches or model fitting when an
ordinary VASP, QuantumATK, LAMMPS, or other calculation finishes. The workflow
is independent of the calculation engine.

## Planning

First identify the low/high methods, observable and units, structure/geometry
protocol, and material state. Choose exactly one evidence path and load only
its optional module with `context.load_high_fidelity_context_modules`:

1. **Paired public data:** verify paired identity and protocol, then validate a
   delta/multi-fidelity model against a baseline and check target-domain coverage.
2. **Literature evidence:** curate comparable records with source/method
   provenance; do not train on unlike structures, functionals, U, spin, or SOC.
3. **Reference campaign:** prepare a small, informative plan; do not execute
   calculations from this workflow. Choose an engine only for those references.

Load `rare_earth_mof` or `correlated_magnetism` only when target elements or
objective require it. This keeps routine fidelity requests short. Reuse a
successful literature audit for the same normalized query during the session;
QMOF data remain cached by version and are identified by SHA-256.

An exact target structure match is not required; the target need not occur in
the training set. If the public dataset can identify an exact structure and
compatible pair, prefer its stored high-fidelity reference over a model estimate.
Exclude a matched target row from training if its supplied low-level
value/protocol is inconsistent; never leak the target label into its own estimate.

## Implementation

The simulation specialist exposes seven on-request chat tools:
`predict_high_fidelity`, `rank_fidelity_candidates`,
`search_fidelity_literature`, `plan_fidelity_references`,
`propose_lanthanide_references`, `calibrate_high_fidelity`, and
`predict_calibrated_batch`. Its `list_available_software` inventory reports
these separately from runtime engines. They wrap the same backend as the UI;
there is no fidelity flag on `run_simulation`. Discovery performs no search or
fitting. Results are session-cached using input/dataset content hashes; full
reports and candidate CIFs are saved in the session's `fidelity/` directory.
The public tools require confirmed low-level geometry and compatible methods;
the first QMOF download requires `allow_download=true`. Load only the chosen
route and relevant domain modules when a tool is invoked.

The UI's executable model path currently covers QMOF v18 MOF band gaps for
PBE-D3(BJ) to HSE06//PBE-D3(BJ), where HSE06 is a single point on the
PBE-D3(BJ)-relaxed geometry. It groups five-fold validation by reduced
composition, compares with a mean-delta baseline, reports an empirical
90th-percentile out-of-fold residual interval (not calibrated target coverage),
and checks descriptor-space distance. It withholds the numeric estimate when
the model fails the baseline or the target is outside the validation domain.
Ask for the net magnetic moment of the PBE run: the model uses it as a feature,
gives open- and closed-shell targets separate intervals, and withholds an
open-shell estimate when QMOF has fewer than 30 open-shell MOFs containing the
target's metals, because held-out tests show the correction does not transfer
to unseen open-shell chemistry. Exact matching uses strict species-aware periodic structure matching and the
same composition/cell; exact matches with compatible low-level values return the
dataset reference directly. If the target is not present, the model can assess
transfer without requiring an exact match. The optional QMOF analog picker
returns only structures with a PBE label and missing HSE06 label, ranked by
descriptor similarity; these are screening candidates, not active-learning
uncertainty scores. Features omit local bonding and framework topology. QMOF
has 36 Yb-containing pairs; broad MOF validation does not establish Yb-specific
transfer. Do not apply this adapter when the target adds U or SOC.

Literature search and reference-campaign planning are available as explicit UI
paths. Literature search is capped at four primary studies/900 words and is
cached for the session. It asks for machine-readable compatibility/provenance
fields, but every record remains unapproved until the user verifies it. Never
train on literature text. Campaign plans have exactly 5–20 slots and do not
launch calculations. After users run those calculations, calibration accepts
only 5–20 explicitly approved pairs with matching method, observable, units,
geometry, and state signatures; it uses grouped holdout validation and refuses
the estimate if it does not beat the uncorrected baseline. It calibrates a
single residual/mean delta, not a high-dimensional model.

For a rare-earth target with weak coverage, work one lanthanide at a time: the
4f level that sets the gap differs across the series, so one correction for all
rare-earth MOFs is wrong. `propose_lanthanide_references` selects the target,
real QMOF MOFs of that lanthanide with the target's chemistry, isovalent
Ln3+ swaps only when real ones run out (relax them first), and an optional
Ln2O3 anchor whose measured gap checks the high-fidelity method. It picks
representative rather than extreme structures and holds some out. After
calibration, `predict_calibrated_batch` predicts further structures only within
the calibrated range of low-fidelity values and the same state signature.

Load only the selected route module plus rare-earth/correlated guidance when
triggered by the composition or objective. Do not repeat broad searches when a
same-query session result or versioned dataset audit is already available.
If evidence is insufficient, state the gap and next action rather than giving
an unsupported number.

## Validation

Report grouped validation against a baseline, uncertainty construction,
element-specific paired-row counts where relevant, and the target-domain check.
The QMOF residual interval is empirical and is not calibrated target coverage.
