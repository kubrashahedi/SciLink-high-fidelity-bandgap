# High-fidelity prediction workflow

## Purpose

Add an explicit, engine-independent capability for using low-fidelity
simulation results to estimate a requested high-fidelity property. This is a
separate workflow from VASP, QuantumATK, or LAMMPS input generation. It starts
only when the user asks SciLink to estimate a higher-fidelity result (or
chooses the dedicated UI section); ordinary simulation completion must not
trigger it or launch literature searches.

The first motivating use case is transfer of PBE-level MOF electronic
properties toward a higher-level reference, including rare-earth (lanthanide)
frameworks. The design must also work for other materials and fidelity pairs.

## User-facing flow

The dedicated **High-Fidelity Prediction** section takes:

- the low-fidelity result (uploaded output or a result already present in the
  SciLink session),
- the structure or structure reference,
- the observable and units,
- the low- and high-fidelity methods, and
- optional material context that affects transfer (oxidation state, U, spin,
  SOC, phase, or geometry protocol).

SciLink first performs an evidence assessment and explains which of the three
paths applies. It should ask the user only for missing choices that change the
scientific question. The user can review the audit before any dataset download,
model fit, or new calculation is launched.

## Evidence paths

### 1. Suitable public paired dataset

Locate the dataset, verify its version and method definitions, and establish
that each low/high pair describes the same structure. Standardize structures
and metadata, preserve exclusions and provenance, train a delta or
multi-fidelity model, evaluate with group-aware splits, then estimate the target
with uncertainty and an applicability-domain report. An exact target match is
not required. Demonstrated transfer to a relevant held-out chemical domain is
required before presenting the output as useful for the target.

### 2. Relevant literature without a clean paired dataset

Search for material- and property-matched primary studies only after the user
requests the workflow. Extract structure, phase, geometry, method, pseudopotential
or basis, U/projection, spin, SOC, observable definition, source, and value.
Classify records as comparable, analog, or incompatible. Literature values do
not become training labels until their pairing and compatibility are verified.
Return a curation report if the labels cannot support a model.

### 3. Weak target-domain coverage

State which target chemistry or method is missing and propose a small,
information-rich high-fidelity calculation set. Prioritize candidate structures
or states that address uncertainty (for example, local rare-earth coordination,
valence, spin initialization/order, U, or SOC). A selected engine may generate
and run these reference calculations through the existing simulation workflow.
Use resulting pairs to calibrate or adapt a broader model, then report the
limited domain for which the model has evidence.

## Cost and provenance controls

- Do no discovery or literature calls during ordinary engine input generation.
- Run the evidence workflow only after explicit user action.
- Search authoritative dataset records first; broaden searches only to answer
  an identified coverage gap.
- Cache completed audits by source/version, target property, and both fidelity
  definitions. Reuse them only when those inputs match.
- Keep a downloadable audit artifact with source URLs/DOIs, data version,
  retrieval date, filters, structure mapping, protocol compatibility, and
  unresolved questions.
- Preserve low-fidelity outputs; do not rewrite them with predictions.
- Present no numeric high-fidelity estimate until paired-data, validation,
  uncertainty, and target-domain checks pass.

## Implementation boundary

The reusable decision rules live in
`scilink/skills/simulation_analysis/high_fidelity_prediction/`, independent of
engine skills. A dedicated UI component owns intake, evidence review, and
prediction status. Existing engine workflows are invoked only when path 3
requires reference calculations.

Implement in stages: (1) UI intake and auditable source/compatibility review,
(2) adapters for approved paired datasets and structure standardization,
(3) leakage-resistant model evaluation and uncertainty, (4) target-calculation
planning and engine handoff. Each stage must surface what is automated and what
still needs user review.

## Current local implementation status

The simulation specialist now exposes the UI backend through five chat tools:
`predict_high_fidelity`, `rank_fidelity_candidates`,
`search_fidelity_literature`, `plan_fidelity_references`, and
`calibrate_high_fidelity`. `list_available_software` reports their capabilities
even without detected simulation runtimes. Tool registration has no network or
fitting cost. Each specialist session caches results by request content and
dataset/input hashes; compact replies point to complete local artifacts.
The first public-data download requires explicit opt-in. Candidate manifests
are accepted by campaign planning only for the same target structure/methods.
The tools retain workspace path checks and backend comparability/validation gates.

The Simulation Agent has a separate High-Fidelity Prediction tab. The QMOF v18
route supports MOF band gaps for PBE-D3(BJ) to HSE06//PBE-D3(BJ). Download is
on-demand and cached by version. Before fitting, SciLink searches for a strict
periodic structure match; if it finds a compatible paired row and the supplied
PBE value agrees within 0.05 eV, it returns the stored HSE06 result directly.
Matched target rows are excluded from fallback model fitting to prevent label
leakage. Otherwise, the model reports grouped validation, a mean-delta baseline,
an empirical residual interval, descriptor-space distance, dataset hash, and
element coverage. It withholds numeric estimates when validation/domain checks
fail. The model features still omit local coordination and framework topology.

The public-data route can rank QMOF structures with PBE labels and no HSE06
label, then package selected CIFs and a manifest. This is a deterministic
nearest-descriptor analog list, not an active-learning uncertainty score.

The literature route is user-triggered, capped at four primary studies/900
words, cached for the matching query in session, and requests structured
comparability/provenance fields. Results remain unapproved; a CSV curation
template supports manual review. Literature text is never silently converted
into training labels.

The campaign route produces exactly 5–20 engine-independent calculation slots
and submits no jobs. After the user runs references, a CSV path accepts 5–20
explicitly verified, compatible low/high pairs with matching method, units,
geometry, state, and at least five independent groups. It performs a grouped
mean-delta or optional base-model residual calibration and reports a number only
when leave-one-group-out error beats the unchanged baseline. This is small-data
calibration, not full high-dimensional fine-tuning.

For Yb-MOF targets, QMOF v18 has 36 Yb-containing paired rows; broad MOF
validation does not establish Yb-specific U/SOC/spin validity.
