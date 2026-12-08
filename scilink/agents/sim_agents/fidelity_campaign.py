"""Per-lanthanide reference-structure proposals and calibrated batch prediction.

For a rare-earth target that public paired data and literature do not cover,
this module proposes the 5-20 structures to compute at both fidelity levels,
then applies the resulting local calibration to further structures.

Every proposed structure comes from a source that is valid by construction:

1. the user's target;
2. QMOF MOFs that already contain the target lanthanide (CSD-derived);
3. QMOF MOFs of another trivalent lanthanide with that lanthanide swapped for
   the target one (isovalent Ln3+ -> Ln3+; isostructural lanthanide series are
   common). These carry the source geometry and must be relaxed at the
   low-fidelity level before use;
4. optionally, the Ln2O3 crystal the user supplies, whose measured gap is known.

Calibration is per lanthanide: the 4f level that sets the gap differs across
the series, so one correction for all rare-earth MOFs would be wrong.
Nothing here submits or runs a calculation.
"""

from __future__ import annotations

import csv
import io
import math
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .fidelity_prediction import (
    _local_features,
    _structure_features,
    _validate_qmof_file,
    calibrate_local_delta,
)

LANTHANIDES = ("La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
               "Dy", "Ho", "Er", "Tm", "Yb", "Lu")
# Lanthanides with a common divalent or tetravalent state: their QMOF MOFs are
# not used as substitution sources, because the swap might not be isovalent.
MIXED_VALENCE_SOURCES = frozenset({"Ce", "Sm", "Eu", "Yb"})
# Besides the target's own elements and H/C/O, candidates may contain these by
# default. Anything else (halogens, chalcogenides, boranes, counter-ions) makes a
# chemically different correction and is excluded unless the user widens it.
DEFAULT_EXTRA_ELEMENTS = frozenset({"N"})
MIN_CALIBRATION_SLOTS = 5

# Ln2O3 band gaps (eV): measured values and HSE06 with 4f in the valence.
# R. Gillen, S. J. Clark, J. Robertson, Phys. Rev. B 87, 125116 (2013), Table 2;
# measured values are that table's experimental column (its refs. 4 and 34).
LN2O3_REFERENCE_GAPS_EV: dict[str, dict[str, tuple[float, ...] | float]] = {
    "La": {"experiment": (5.5, 5.34), "hse06": 5.1},
    "Ce": {"experiment": (2.4,), "hse06": 3.38},
    "Pr": {"experiment": (3.9, 3.5), "hse06": 3.77},
    "Nd": {"experiment": (4.7, 4.8), "hse06": 4.63},
    "Pm": {"experiment": (), "hse06": 4.8},
    "Sm": {"experiment": (5.0,), "hse06": 3.4},
    "Eu": {"experiment": (4.4,), "hse06": 2.5},
    "Gd": {"experiment": (5.4,), "hse06": 5.26},
    "Tb": {"experiment": (3.8,), "hse06": 4.0},
    "Dy": {"experiment": (4.9,), "hse06": 4.9},
    "Ho": {"experiment": (5.13,), "hse06": 5.08},
    "Er": {"experiment": (5.3, 5.49), "hse06": 5.3},
    "Tm": {"experiment": (5.4, 5.48), "hse06": 4.8},
    "Yb": {"experiment": (4.9, 5.05), "hse06": 3.24},
    "Lu": {"experiment": (5.5, 5.79), "hse06": 5.136},
}
LN2O3_SOURCE = "Gillen, Clark & Robertson, Phys. Rev. B 87, 125116 (2013), Table 2"
# Oxides whose HSE06 gap the same paper attributes to empty 4f states inside the gap.
EMPTY_4F_IN_GAP = frozenset({"Sm", "Eu", "Tm", "Yb"})


@dataclass(frozen=True)
class CandidateStructure:
    candidate_id: str
    source: str  # target | qmof_same_lanthanide | qmof_substituted | anchor
    atoms: Any
    qmof_row: int | None = None
    qmof_pbe_ev: float | None = None
    qmof_hse06_ev: float | None = None
    substituted_from: str | None = None
    needs_relaxation: bool = False
    group: str = ""


@dataclass(frozen=True)
class ProposalSlot:
    candidate: CandidateStructure
    role: str  # validation_target | protocol_anchor | calibration | held_out
    reason: str


@dataclass(frozen=True)
class ReferenceProposal:
    lanthanide: str
    slots: tuple[ProposalSlot, ...]
    pool_size: int
    literature_note: str
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def by_role(self, role: str) -> list[ProposalSlot]:
        return [s for s in self.slots if s.role == role]


def target_lanthanide(atoms: Any) -> str:
    """The single lanthanide in a structure; refuse none or several."""
    present = sorted({s for s in atoms.get_chemical_symbols() if s in LANTHANIDES},
                     key=LANTHANIDES.index)
    if not present:
        raise ValueError("The target contains no lanthanide; this proposal step is per lanthanide.")
    if len(present) > 1:
        raise ValueError(
            f"The target contains several lanthanides ({', '.join(present)}); "
            "propose references for one lanthanide at a time."
        )
    return present[0]


def lanthanide_literature_note(lanthanide: str) -> str:
    ref = LN2O3_REFERENCE_GAPS_EV.get(lanthanide)
    if ref is None:
        return ""
    exp, hse = ref["experiment"], ref["hse06"]
    if not exp:
        return (f"{lanthanide}2O3 has no measured band gap in {LN2O3_SOURCE}; "
                f"HSE06 with 4f in the valence gives {hse} eV.")
    mean_exp = sum(exp) / len(exp)
    shown = "–".join(f"{v:g}" for v in sorted(exp))
    note = (f"{lanthanide}2O3: measured {shown} eV; HSE06 with 4f in the valence "
            f"{hse:g} eV ({hse - mean_exp:+.2f} eV) [{LN2O3_SOURCE}].")
    if abs(hse - mean_exp) > 0.5:
        note += (f" HSE06 is {abs(hse - mean_exp):.2f} eV "
                 f"{'below' if hse < mean_exp else 'above'} the measured gap here")
        if lanthanide in EMPTY_4F_IN_GAP:
            note += ", because it places empty 4f states inside the gap"
        note += (": check the high-fidelity method against the Ln2O3 anchor "
                 "before calibrating.")
    return note


def _selection_features(atoms: Any) -> list[float]:
    """Structure-only descriptors (no gaps, no spin) for diversity selection."""
    base, _, _ = _structure_features(atoms.numbers, atoms.cell.array, 0.0)
    return base[1:] + _local_features(atoms)


def build_lanthanide_candidate_pool(
    target: Any,
    dataset_path: str | Path,
    *,
    lanthanide: str | None = None,
    max_atoms: int = 150,
    include_substituted: bool = True,
    extra_elements: Any = DEFAULT_EXTRA_ELEMENTS,
) -> list[CandidateStructure]:
    """QMOF structures relevant to ``lanthanide`` (default: the target's).

    Kept: synthesized (QMOF's flag; hypothetical structures are dropped),
    periodic, at most ``max_atoms`` atoms, closed-shell in QMOF, one
    lanthanide, and no element outside the target's elements, H/C/O and
    ``extra_elements``. Substituted copies of isostructural series are
    de-duplicated.
    """
    import h5py
    import numpy as np
    from ase import Atoms
    from ase.data import atomic_numbers, chemical_symbols

    lanthanide = lanthanide or target_lanthanide(target)
    if lanthanide not in LANTHANIDES:
        raise ValueError(f"{lanthanide} is not a lanthanide.")
    path = Path(dataset_path)
    _validate_qmof_file(path)
    allowed_elements = (set(target.get_chemical_symbols()) | {"H", "C", "O", lanthanide}
                        | {str(e) for e in extra_elements})
    ln_z = atomic_numbers[lanthanide]

    with h5py.File(path, "r") as h5:
        pbe = np.asarray(h5["band_gap"][:], dtype=float)
        hse = np.asarray(h5["properties/band_gap_hse06"][:], dtype=float)
        magmom = np.asarray(h5["properties/net_magmom"][:], dtype=float)
        counts = np.asarray(h5["num_atoms"][:], dtype=int)
        ptr = np.asarray(h5["ptr"][:], dtype=int)
        z_all, x_all = h5["z"][:], h5["x"][:]
        lattice = h5["lattice"][:]
        periodic = np.asarray(h5["pbc"][:], dtype=bool)
        synthesized = (np.asarray(h5["properties/synthesized"][:], dtype=float)
                       if "properties/synthesized" in h5 else np.ones(len(pbe)))

    real, substituted = [], {}
    for row in np.flatnonzero(np.isfinite(pbe) & periodic.all(axis=1) & (counts <= max_atoms)):
        if synthesized[row] != 1 or (np.isfinite(magmom[row]) and abs(magmom[row]) > 0.05):
            continue
        start, stop = int(ptr[row]), int(ptr[row]) + int(counts[row])
        numbers = np.asarray(z_all[start:stop], dtype=int)
        symbols = {chemical_symbols[k] for k in set(numbers.tolist())}
        lns = symbols & set(LANTHANIDES)
        if len(lns) != 1:
            continue
        source_ln = next(iter(lns))
        if symbols - {source_ln} - allowed_elements:
            continue
        hse_value = float(hse[row]) if np.isfinite(hse[row]) else None
        if source_ln == lanthanide:
            atoms = Atoms(numbers=numbers, scaled_positions=x_all[start:stop],
                          cell=lattice[row], pbc=True)
            real.append(CandidateStructure(
                candidate_id=f"qmof{int(row):05d}_{atoms.get_chemical_formula()}",
                source="qmof_same_lanthanide", atoms=atoms, qmof_row=int(row),
                qmof_pbe_ev=float(pbe[row]), qmof_hse06_ev=hse_value,
            ))
        elif include_substituted and source_ln not in MIXED_VALENCE_SOURCES:
            swapped = np.where(numbers == atomic_numbers[source_ln], ln_z, numbers)
            atoms = Atoms(numbers=swapped, scaled_positions=x_all[start:stop],
                          cell=lattice[row], pbc=True)
            cand = CandidateStructure(
                candidate_id=f"qmof{int(row):05d}_{source_ln}to{lanthanide}_{atoms.get_chemical_formula()}",
                source="qmof_substituted", atoms=atoms, qmof_row=int(row),
                qmof_pbe_ev=float(pbe[row]), qmof_hse06_ev=hse_value,
                substituted_from=source_ln, needs_relaxation=True,
            )
            # Isostructural series collapse to one structure after the swap:
            # keep the source closest to the target lanthanide.
            key = (atoms.get_chemical_formula(), round(atoms.get_volume() / len(atoms), 1))
            kept = substituted.get(key)
            distance = abs(atomic_numbers[source_ln] - ln_z)
            if kept is None or distance < abs(atomic_numbers[kept.substituted_from] - ln_z):
                substituted[key] = cand
    real_keys = {(c.atoms.get_chemical_formula(), round(c.atoms.get_volume() / len(c.atoms), 1))
                 for c in real}
    pool = real + [c for k, c in substituted.items() if k not in real_keys]
    return [_with_group(c) for c in pool]


def _with_group(cand: CandidateStructure) -> CandidateStructure:
    from dataclasses import replace

    from .fidelity_prediction import _composition_features

    _, group, _ = _composition_features(cand.atoms.numbers)
    return replace(cand, group=group)


def select_reference_structures(
    target: Any,
    pool: list[CandidateStructure],
    *,
    budget: int = 15,
    n_held_out: int = 3,
    anchor: Any | None = None,
    target_id: str = "target",
) -> ReferenceProposal:
    """Pick a representative, near-target calibration set plus held-out checks.

    Slots: the target (validation, never fitted), the optional Ln2O3 anchor
    (protocol check against experiment, never fitted), then calibration
    structures that best cover the candidates around the target (weighted
    k-medoids in structure-descriptor space), using real QMOF structures before
    substituted ones. Representative, not extreme: pure diversity sampling picks
    chemical outliers. The ``n_held_out`` most redundant picks are withheld
    from calibration to test it. One structure per composition group.
    """
    import numpy as np

    lanthanide = target_lanthanide(target)
    if not 5 <= budget <= 20:
        raise ValueError("The reference budget must be between 5 and 20 calculations.")
    if n_held_out < 1:
        raise ValueError("Hold out at least one structure to test the calibration.")
    fixed = [ProposalSlot(
        CandidateStructure(target_id, "target", target),
        "validation_target",
        "The system to predict; computed at both levels to check the calibration on it, never fitted.",
    )]
    warnings: list[str] = []
    if anchor is not None:
        anchor_symbols = set(anchor.get_chemical_symbols())
        if anchor_symbols != {lanthanide, "O"}:
            raise ValueError(f"The anchor must be {lanthanide}2O3 (found {anchor.get_chemical_formula()}).")
        fixed.append(ProposalSlot(
            CandidateStructure(f"{lanthanide}2O3_anchor", "anchor", anchor),
            "protocol_anchor",
            "Measured gap known: checks the high-fidelity method itself; never fitted.",
        ))
    n_free = budget - len(fixed)
    if n_free - n_held_out < MIN_CALIBRATION_SLOTS:
        raise ValueError(
            f"A budget of {budget} leaves {n_free - n_held_out} calibration structures; "
            f"calibration needs at least {MIN_CALIBRATION_SLOTS}. Raise the budget or hold out fewer."
        )

    # One candidate per composition group, real before substituted.
    seen, unique = set(), []
    for cand in sorted(pool, key=lambda c: c.source != "qmof_same_lanthanide"):
        if cand.group and cand.group not in seen:
            seen.add(cand.group)
            unique.append(cand)
    if len(unique) < n_free:
        warnings.append(
            f"Only {len(unique)} distinct {lanthanide} structures were found for {n_free} "
            "slots; the proposal is smaller instead of padded with unrelated materials."
        )
    if len(unique) - n_held_out < MIN_CALIBRATION_SLOTS:
        raise ValueError(
            f"Only {len(unique)} distinct {lanthanide} candidate structures were found; "
            f"at least {MIN_CALIBRATION_SLOTS + n_held_out} are needed. "
            "Allow substituted structures, raise the atom limit, or add structures of your own."
        )

    feats = np.asarray([_selection_features(target)] + [_selection_features(c.atoms) for c in unique])
    scale = feats.std(axis=0)
    scale[scale == 0] = 1.0
    feats = (feats - feats.mean(axis=0)) / scale
    chosen = _representative_picks(
        feats[0], feats[1:], min(n_free, len(unique)),
        real_first=np.array([c.source == "qmof_same_lanthanide" for c in unique]),
    )

    picked = feats[[1 + i for i in chosen]]
    pairwise = np.linalg.norm(picked[:, None, :] - picked[None, :, :], axis=2)
    np.fill_diagonal(pairwise, np.inf)
    redundancy = pairwise.min(axis=1)
    redundancy[0] = np.inf  # the best representative always calibrates
    held = set(np.argsort(redundancy)[:n_held_out].tolist())

    slots = list(fixed)
    for rank, i in enumerate(chosen):
        cand = unique[i]
        if rank in held:
            role, reason = "held_out", "Typical of the calibration set; withheld to test the fitted correction."
        elif rank == 0:
            role, reason = "calibration", "Best single representative of the structures around the target."
        else:
            role, reason = "calibration", "Represents the part of the candidate space the set did not yet cover."
        if cand.needs_relaxation:
            reason += f" {cand.substituted_from}->{lanthanide} swap: relax at the low-fidelity level first."
        slots.append(ProposalSlot(cand, role, reason))
    if any(s.candidate.needs_relaxation for s in slots):
        warnings.append(
            "Substituted structures keep the source lanthanide's geometry; relax each at the "
            "low-fidelity level before computing either fidelity on it."
        )
    return ReferenceProposal(
        lanthanide=lanthanide, slots=tuple(slots), pool_size=len(pool),
        literature_note=lanthanide_literature_note(lanthanide), warnings=tuple(warnings),
    )


def _representative_picks(target_feat, feats, k: int, real_first) -> list[int]:
    """Greedy weighted facility location: each pick most reduces the weighted
    distance from every candidate (weighted towards the target) to its nearest
    pick or the target. Real candidates are picked while any remain."""
    import numpy as np

    to_target = np.linalg.norm(feats - target_feat, axis=1)
    weight = 1.0 / (1.0 + to_target / max(float(np.median(to_target)), 1e-9))
    pairwise = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=2)
    current = to_target.copy()
    chosen: list[int] = []
    available = np.ones(len(feats), dtype=bool)
    for _ in range(k):
        pool = available & real_first if (available & real_first).any() else available
        gain = (weight[None, :] * np.clip(current[None, :] - pairwise, 0, None)).sum(axis=1)
        gain[~pool] = -1.0
        pick = int(np.argmax(gain))
        chosen.append(pick)
        available[pick] = False
        current = np.minimum(current, pairwise[pick])
    return chosen


PAIRED_RESULT_FIELDS = (
    "structure_id", "structure_group", "role", "low_method", "high_method", "observable",
    "units", "geometry_protocol", "state_signature", "value_low", "value_high",
    "base_high_prediction", "compatibility", "same_geometry", "user_verified",
    "include_in_training", "source_doi_or_url",
)


def write_reference_proposal(
    proposal: ReferenceProposal,
    out_dir: str | Path,
    *,
    low_method: str,
    high_method: str,
    observable: str = "band gap",
    units: str = "eV",
    geometry_protocol: str = "same low-fidelity-relaxed geometry at both levels",
    state_signature: str = "",
) -> dict[str, Path]:
    """Write POSCARs, a manifest and a paired-results template for the proposal."""
    from ase.io import write

    out = Path(out_dir)
    (out / "structures").mkdir(parents=True, exist_ok=True)
    state = state_signature or f"{proposal.lanthanide}3+ with explicit 4f (record U, spin order, SOC)"
    manifest, template = [], []
    for slot in proposal.slots:
        cand = slot.candidate
        poscar = out / "structures" / f"{cand.candidate_id}.vasp"
        write(poscar, cand.atoms, format="vasp", direct=True, sort=False)
        manifest.append({
            "structure_id": cand.candidate_id, "role": slot.role, "source": cand.source,
            "formula": cand.atoms.get_chemical_formula(), "atoms": len(cand.atoms),
            "qmof_row": "" if cand.qmof_row is None else cand.qmof_row,
            "substituted_from": cand.substituted_from or "",
            "relax_first": "yes" if cand.needs_relaxation else "no",
            "qmof_pbe_eV_f_in_core": "" if cand.qmof_pbe_ev is None else f"{cand.qmof_pbe_ev:.4f}",
            "qmof_hse06_eV_f_in_core": "" if cand.qmof_hse06_ev is None else f"{cand.qmof_hse06_ev:.4f}",
            "poscar": f"structures/{poscar.name}", "reason": slot.reason,
        })
        template.append({
            "structure_id": cand.candidate_id, "structure_group": cand.group or cand.candidate_id,
            "role": slot.role, "low_method": low_method, "high_method": high_method,
            "observable": observable, "units": units, "geometry_protocol": geometry_protocol,
            "state_signature": state, "value_low": "", "value_high": "", "base_high_prediction": "",
            "compatibility": "compatible", "same_geometry": "true", "user_verified": "false",
            "include_in_training": "true" if slot.role == "calibration" else "false",
            "source_doi_or_url": "this campaign",
        })
    paths = {"manifest": out / "manifest.csv", "template": out / "paired_results_template.csv",
             "readme": out / "README.md"}
    for key, rows, fields in (("manifest", manifest, list(manifest[0])),
                              ("template", template, list(PAIRED_RESULT_FIELDS))):
        with paths[key].open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    counts = {r: len(proposal.by_role(r)) for r in ("validation_target", "protocol_anchor", "calibration", "held_out")}
    paths["readme"].write_text(
        f"# {proposal.lanthanide} reference-structure proposal\n\n"
        f"{len(proposal.slots)} structures from a pool of {proposal.pool_size}: "
        f"{counts['calibration']} calibration, {counts['held_out']} held out, "
        f"{counts['validation_target']} target, {counts['protocol_anchor']} Ln2O3 anchor.\n\n"
        f"Low level: {low_method}. High level: {high_method}. State: {state}.\n\n"
        + (f"Literature: {proposal.literature_note}\n\n" if proposal.literature_note else "")
        + "".join(f"- {w}\n" for w in proposal.warnings)
        + "\nSteps: relax any `relax_first = yes` structure at the low level; compute every\n"
        "structure at both levels on the same geometry; fill value_low/value_high in\n"
        "paired_results_template.csv, review each row and set user_verified to true;\n"
        "calibrate on the calibration rows only, then check the held-out rows and the\n"
        "target before predicting other structures. Nothing here runs a calculation.\n",
        encoding="utf-8",
    )
    return paths


def proposal_zip_bytes(proposal: ReferenceProposal, **write_kwargs) -> bytes:
    """The written proposal as one zip, for a download button."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / f"{proposal.lanthanide}_reference_proposal"
        write_reference_proposal(proposal, root, **write_kwargs)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root.parent))
        return buffer.getvalue()


@dataclass(frozen=True)
class BatchPrediction:
    structure_id: str
    value_low: float | None
    status: str  # predicted | outside_calibrated_range | state_mismatch | not_calibrated | invalid
    estimate: float | None
    interval90: tuple[float, float] | None
    note: str = ""


def _clean(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def predict_batch_with_local_calibration(
    records: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    *,
    low_method: str,
    high_method: str,
    observable: str,
    units: str,
    geometry_protocol: str,
    state_signature: str,
    extrapolation_margin: float = 0.25,
) -> tuple[Any, list[BatchPrediction]]:
    """Calibrate once on reviewed pairs, then predict many structures.

    A target gets a number only when the calibration passed grouped
    validation, its state signature (if given) matches, and its low-fidelity
    value lies within the calibrated range widened by ``extrapolation_margin``
    (in the observable's units). Otherwise it is listed with the reason.
    """
    if not targets:
        raise ValueError("Provide at least one structure to predict.")
    training = [r for r in records if _clean(r.get("include_in_training")) in {"true", "yes", "1"}]
    lows = [float(r["value_low"]) for r in training]
    uses_base = bool(training) and all(str(r.get("base_high_prediction", "")).strip() for r in training)
    first = targets[0]
    calibration = calibrate_local_delta(
        training, float(first["value_low"]), low_method=low_method, high_method=high_method,
        observable=observable, units=units, geometry_protocol=geometry_protocol,
        state_signature=state_signature,
        target_base_high_prediction=float(first["base_high_prediction"]) if uses_base else None,
    )
    radius = None
    if calibration.interval90 is not None:
        radius = (calibration.interval90[1] - calibration.interval90[0]) / 2
    lo, hi = min(lows) - extrapolation_margin, max(lows) + extrapolation_margin
    results = []
    for row in targets:
        sid = str(row.get("structure_id", "")).strip() or "unnamed"
        try:
            low = float(row["value_low"])
            if not math.isfinite(low):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            results.append(BatchPrediction(sid, None, "invalid", None, None, "value_low is missing or not a number"))
            continue
        if calibration.status != "supported":
            results.append(BatchPrediction(sid, low, "not_calibrated", None, None,
                                           "the calibration did not beat its baseline"))
            continue
        given_state = row.get("state_signature")
        if given_state and _clean(given_state) != _clean(state_signature):
            results.append(BatchPrediction(sid, low, "state_mismatch", None, None,
                                           "different U/spin/SOC/valence state from the calibration"))
            continue
        if not lo <= low <= hi:
            results.append(BatchPrediction(
                sid, low, "outside_calibrated_range", None, None,
                f"low-fidelity value outside the calibrated {min(lows):.3g}–{max(lows):.3g} {units} "
                f"(± {extrapolation_margin:g})"))
            continue
        if uses_base:
            try:
                base = float(row["base_high_prediction"])
            except (KeyError, TypeError, ValueError):
                results.append(BatchPrediction(sid, low, "invalid", None, None,
                                               "base_high_prediction is required for residual calibration"))
                continue
        else:
            base = low
        estimate = base + calibration.mean_delta
        results.append(BatchPrediction(sid, low, "predicted", estimate,
                                       (estimate - radius, estimate + radius)))
    return calibration, results
