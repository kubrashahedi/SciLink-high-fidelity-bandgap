"""Engine-independent paired-data fidelity correction for supported workflows.

The first adapter is QMOF v18 for PBE-D3(BJ) -> HSE06//PBE-D3(BJ) MOF band
gaps. It deliberately refuses to present a numeric estimate when grouped
validation or target-domain checks do not support one.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

QMOF_VERSION = "18"
QMOF_URL = (
    "https://huggingface.co/datasets/materials-toolkits/qmof/resolve/main/"
    "all.hdf5?download=true"
)
QMOF_ROWS = 20_372
QMOF_PAIRED_ROWS = 10_810
MAX_ATOMIC_NUMBER = 94  # QMOF v18 contains elements through Pu.
RARE_EARTH_Z = frozenset(range(57, 72))
# Metals that can carry the spin in an open-shell MOF.
SPIN_METAL_Z = frozenset(
    set(range(21, 31)) | set(range(39, 49)) | set(range(72, 81))
    | set(RARE_EARTH_Z) | set(range(89, 95))
)
# |net magnetic moment| (mu_B per cell) above which a PBE result is open-shell.
OPEN_SHELL_MAGMOM_MU_B = 0.05
# Open-shell training MOFs that must contain one of the target's metals before
# an open-shell target gets a number. Held-out QMOF benchmarks show that with no
# open-shell analogs, errors double and 90% coverage falls below 50%.
MIN_OPEN_SHELL_ANALOGS = 30
# A metal gets its own 90% error bar once this many training MOFs contain it.
# Held-out QMOF tests: with one open/closed-shell bar, Ni MOFs had 49% coverage
# and Co/Cu ~75%; per-metal bars lift the worst common metal to ~89%.
MIN_ROWS_PER_METAL_RADIUS = 30
# Bump when the training features change; invalidates the on-disk feature cache.
FEATURE_VERSION = 2
# Elements treated as ligand atoms (not metal sites) by the coordination features.
_LIGAND_Z = frozenset({1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53})
# Lanthanides that QMOF computes with VASP "_3" PAW potentials (4f in core),
# per the Materials Project MOF methodology pseudopotential table.
QMOF_F_IN_CORE_LANTHANIDES = frozenset(
    {"Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"}
)


@dataclass(frozen=True)
class FidelityPrediction:
    status: str
    estimate_ev: float | None
    interval90_ev: tuple[float, float] | None
    grouped_cv_mae_ev: float | None
    mean_delta_baseline_mae_ev: float | None
    grouped_cv_r2: float | None
    rare_earth_pair_count: int
    element_pair_counts: dict[str, int]
    element_cv_mae_ev: dict[str, float]
    target_elements: tuple[str, ...]
    target_has_rare_earth: bool
    target_neighbor_distance: float | None
    training_neighbor_distance_p95: float | None
    dataset_path: str
    dataset_sha256: str
    warnings: tuple[str, ...]
    dataset_source: str = "materials-toolkits/qmof, version 18"
    reference_row_indices: tuple[int, ...] = ()
    target_net_magmom: float | None = None
    target_open_shell: bool | None = None
    open_shell_analog_counts: dict[str, int] | None = None
    interval_basis: str = "all training rows"
    # Blind test: QMOF's stored HSE06 for a hidden target, shown only for comparison.
    blind_reference_ev: float | None = None
    blind_excluded_rows: int = 0


def qmof_cache_path(cache_root: str | Path | None = None) -> Path:
    root = Path(cache_root) if cache_root else Path.home() / ".cache" / "scilink"
    return root / "datasets" / "qmof" / f"v{QMOF_VERSION}" / "all.hdf5"


def ensure_qmof_dataset(
    cache_root: str | Path | None = None,
    progress: Any = None,
) -> Path:
    """Return a verified local QMOF v18 HDF5 file, downloading on demand."""
    path = qmof_cache_path(cache_root)
    if path.exists():
        _validate_qmof_file(path)
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix="all.", suffix=".download", dir=str(path.parent)
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        request = urllib.request.Request(
            QMOF_URL, headers={"User-Agent": "SciLink/0.1 fidelity-data-adapter"}
        )
        with urllib.request.urlopen(request, timeout=60) as response, temp_path.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            received = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                received += len(chunk)
                if progress:
                    progress(received, total)
        _validate_qmof_file(temp_path)
        temp_path.replace(path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return path


def _validate_qmof_file(path: Path) -> None:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("QMOF prediction needs h5py; install SciLink's simulation extra.") from exc
    try:
        with h5py.File(path, "r") as h5:
            rows = len(h5["band_gap"]) if "band_gap" in h5 else 0
            if rows != QMOF_ROWS:
                raise ValueError(
                    f"Expected QMOF v18 with {QMOF_ROWS} rows; found {rows}."
                )
            required = {
                "z", "x", "ptr", "num_atoms", "lattice", "pbc", "band_gap",
                "properties/band_gap_hse06", "properties/net_magmom",
            }
            missing = {name for name in required if name not in h5}
            if missing:
                raise ValueError(f"QMOF file is missing datasets: {sorted(missing)}")
            import numpy as np
            paired = int((
                np.isfinite(h5["band_gap"][:])
                & np.isfinite(h5["properties/band_gap_hse06"][:])
            ).sum())
            if paired != QMOF_PAIRED_ROWS:
                raise ValueError(
                    f"Expected {QMOF_PAIRED_ROWS} PBE/HSE06 pairs; found {paired}."
                )
    except OSError as exc:
        raise ValueError(f"Could not read QMOF HDF5 file: {exc}") from exc


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_reference_campaign_plan(
    material_context: str,
    low_method: str,
    high_method: str,
    observable: str,
    units: str,
    geometry_protocol: str,
    low_fidelity_value: str = "",
    reference_budget: int = 8,
    specialist_modules: tuple[str, ...] = (),
    literature_evidence: str = "",
    specialist_guidance: dict[str, str] | None = None,
    candidate_structures: tuple[str, ...] = (),
) -> str:
    """Create a reviewable, engine-neutral campaign plan without running jobs."""
    budget = max(5, min(20, int(reference_budget)))
    rare_earth = "rare_earth_mof" in specialist_modules
    correlated = "correlated_magnetism" in specialist_modules
    state_sensitive = rare_earth or correlated
    slots = [
        ("Target baseline", "Target structure", "High-fidelity reference on the same geometry as the low-fidelity result"),
        ("Cutoff/mesh convergence", "Target structure", "Vary one numerical control at a time; choose settings from the selected engine's documentation"),
        ("k-point convergence", "Target structure", "Check the requested observable against denser sampling using the selected engine's documented settings"),
    ]
    if state_sensitive and budget >= 6:
        slots.extend([
            ("Electronic-state sensitivity", "Target and closest justified analog", "Compare literature-supported valence/spin initializations; do not assume the ground state"),
            ("Correlation/SOC sensitivity", "Target structure", "Compare only literature-supported U/projector and SOC choices; leave values unresolved until sourced"),
        ])
    elif state_sensitive:
        slots.append((
            "Electronic-state sensitivity",
            "Target structure",
            "Use one literature-supported state comparison; expand only if the budget permits",
        ))
    candidate_index = 0
    if not state_sensitive:
        analog = (
            candidate_structures[0]
            if candidate_structures else "Closest justified material/framework analog"
        )
        candidate_index = int(bool(candidate_structures))
        slots.append((
            "Target-domain analog",
            analog,
            "Run a verified same-chemistry candidate on the same low/high geometry protocol",
        ))
    # Every budgeted row is explicit. Extra references are only assigned to
    # real structures after a candidate pool has been screened; never invent
    # a material identifier or pretend a placeholder has been ranked.
    held_out = (
        "Held-out transfer check",
        "Distinct framework/composition group selected from the screened pool",
        "Keep out of calibration and use only to assess transfer",
    )
    while len(slots) < budget - 1:
        if candidate_index < len(candidate_structures):
            candidate = candidate_structures[candidate_index]
            candidate_index += 1
            slots.append((
                "Public-data expansion reference",
                candidate,
                "Run the missing high-fidelity level and retain the paired low/high protocol metadata",
            ))
        else:
            replicate = len(slots) - (5 if state_sensitive else 4)
            slots.append((
                f"Target-domain calibration candidate {replicate + 1}",
                "Next eligible structure from the user or ranked public candidate pool",
                "Add a distinct grouped pair to test whether target-specific residuals are stable",
            ))
    slots.append(held_out)

    rows = [
        "| Slot | Purpose | Candidate | Controlled comparison |",
        "|---:|---|---|---|",
    ]
    for index, (purpose, candidate, comparison) in enumerate(slots, start=1):
        rows.append(f"| {index} | {purpose} | {candidate} | {comparison} |")

    if rare_earth:
        state_note = (
            "\nFor this rare-earth target, attach literature citations before assigning "
            "valence, U/projector, spin, magnetic order, or SOC. Keep each choice as "
            "a separately labeled fidelity condition; do not combine unlike labels."
        )
    elif correlated:
        state_note = (
            "\nFor this correlated/magnetic target, identify the relevant spin/order, "
            "U/projector, and SOC comparisons from matched literature. Do not infer "
            "a ground state or numeric U from a generic template."
        )
    else:
        state_note = ""
    modules = ", ".join(specialist_modules) or "core campaign guidance"
    guidance_text = "\n\n".join(
        f"### {name.replace('_', ' ').title()}\n\n{text.strip()}"
        for name, text in (specialist_guidance or {}).items()
    ) or "No conditional specialist module was needed for this target."
    return f"""# High-fidelity reference campaign plan

## Request

- Material/structure: {material_context}
- Low-fidelity method: {low_method}
- Target method: {high_method}
- Observable: {observable} ({units})
- Geometry protocol: {geometry_protocol}
- Existing low-fidelity result: {low_fidelity_value or 'not supplied'} {units}
- Reference budget: {budget} calculations
- Ranked public candidates supplied: {len(candidate_structures)}
- Conditional guidance loaded: {modules}

## Literature evidence supplied by the user

{literature_evidence.strip() or "No literature results supplied. Keep all sensitive settings unresolved until sourced."}

## Conditional specialist guidance

{guidance_text}

## Proposed sequence

{chr(10).join(rows)}

Run references only after selecting the engine and checking its supported
settings. This plan does not execute calculations or fill in unverified U,
spin, SOC, basis, cutoff, or k-point values.{state_note}

## Candidate selection and pairing

The plan contains exactly {budget} calculation slots. Candidate structures are
not fabricated: select them from the ranked QMOF analog archive or a user
provided structure pool, then record their actual identifiers below. If the
pool cannot supply enough chemically relevant structures, reduce the budget
instead of filling it with arbitrary materials.

## Pairing and record schema

Keep a distinct row for every structure/method/state combination. Minimum CSV
columns:

`pair_id, structure_id, structure_sha256, geometry_protocol, low_method,
high_method, observable, units, value_low, value_high, functional_low,
functional_high, basis_or_pseudopotential, cutoff_or_mesh, kpoints, U_definition,
U_value, spin_initialization, magnetic_order, SOC, source_doi_or_url,
converged, notes`

Train/calibrate only on compatible pairs. Reserve a grouped held-out set and
report baseline error, validation error, uncertainty method, and applicability
domain before using the model for another target.
"""


def _cell_features(cell: Any) -> list[float]:
    import numpy as np

    vectors = np.asarray(cell, dtype=float).reshape(3, 3)
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(lengths)) or (lengths <= 0).any():
        raise ValueError("Structure cell must have three finite, nonzero lattice vectors.")
    sorted_lengths = sorted(lengths / lengths.mean())
    cosines = []
    for left, right in ((1, 2), (0, 2), (0, 1)):
        cosine = float(vectors[left] @ vectors[right] / (lengths[left] * lengths[right]))
        cosines.append(max(-1.0, min(1.0, cosine)))
    volume = abs(float(np.linalg.det(vectors)))
    return [
        math.log1p(volume / 1.0),  # replaced by per-atom volume by caller
        *[float(value) for value in sorted_lengths],
        *cosines,
    ]


def _composition_features(z_values: Any) -> tuple[list[float], str, bool]:
    import numpy as np

    z = np.asarray(z_values, dtype=int)
    if z.ndim != 1 or z.size == 0 or np.any(z < 1) or np.any(z > MAX_ATOMIC_NUMBER):
        raise ValueError(f"Structure must contain atoms with atomic numbers 1–{MAX_ATOMIC_NUMBER}.")
    counts = np.bincount(z, minlength=MAX_ATOMIC_NUMBER + 1)[1:MAX_ATOMIC_NUMBER + 1]
    fractions = counts / z.size
    nonzero = np.flatnonzero(counts)
    divisor = math.gcd(*(int(counts[i]) for i in nonzero)) if len(nonzero) else 1
    group = ";".join(f"{i + 1}:{int(counts[i]) // divisor}" for i in nonzero)
    has_rare_earth = bool(set(z.tolist()) & RARE_EARTH_Z)
    return fractions.tolist(), group, has_rare_earth


def _structure_features(z_values: Any, lattice: Any, pbe_gap_ev: float) -> tuple[list[float], str, bool]:
    import numpy as np

    composition, group, has_rare_earth = _composition_features(z_values)
    n_atoms = int(len(z_values))
    if not np.isfinite(pbe_gap_ev):
        raise ValueError("The low-fidelity band gap must be a finite number in eV.")
    cell_data = np.asarray(lattice, dtype=float).reshape(3, 3)
    volume_per_atom = abs(float(np.linalg.det(cell_data))) / n_atoms
    if not np.isfinite(volume_per_atom) or volume_per_atom <= 0:
        raise ValueError("The uploaded structure must have a valid periodic unit cell.")
    cell = _cell_features(cell_data)
    cell[0] = math.log1p(volume_per_atom)
    features = [float(pbe_gap_ev), math.log1p(n_atoms), *cell, *composition]
    return features, group, has_rare_earth


def _find_exact_qmof_matches(structure: Any, path: Path) -> list[dict[str, float | int]]:
    """Find strict same-cell QMOF structure matches before fitting a model.

    Composition and atom count are used as cheap prefilters; pymatgen's
    StructureMatcher handles atom permutations, origin shifts, and equivalent
    lattice bases. Supercell and volume rescaling matches are deliberately off
    because this path is for reusing the same computed geometry/protocol.
    """
    try:
        import h5py
        import numpy as np
        from ase.data import chemical_symbols
        from pymatgen.analysis.structure_matcher import StructureMatcher
        from pymatgen.core import Structure
    except ImportError as exc:
        raise RuntimeError(
            "Exact QMOF identity checks need pymatgen; install SciLink's core dependencies."
        ) from exc

    target_numbers = np.asarray(structure.numbers, dtype=int)
    target_counts = np.bincount(target_numbers, minlength=MAX_ATOMIC_NUMBER + 1)
    target_species = [chemical_symbols[int(z)] for z in target_numbers]
    target = Structure(
        structure.cell.array,
        target_species,
        structure.get_scaled_positions(wrap=True),
        coords_are_cartesian=False,
        to_unit_cell=True,
    )
    matcher = StructureMatcher(
        ltol=0.005,
        stol=0.05,
        angle_tol=0.5,
        primitive_cell=False,
        scale=False,
        attempt_supercell=False,
    )

    matches: list[dict[str, float | int]] = []
    with h5py.File(path, "r") as h5:
        pbe = h5["band_gap"]
        hse = h5["properties/band_gap_hse06"]
        counts = h5["num_atoms"]
        ptr = h5["ptr"]
        z_data = h5["z"]
        x_data = h5["x"]
        lattices = h5["lattice"]
        pbc = h5["pbc"]
        for row in range(len(pbe)):
            atom_count = int(counts[row])
            if atom_count != len(target_numbers) or not np.asarray(pbc[row], dtype=bool).all():
                continue
            start = int(ptr[row])
            numbers = np.asarray(z_data[start:start + atom_count], dtype=int)
            row_counts = np.bincount(numbers, minlength=MAX_ATOMIC_NUMBER + 1)
            if not np.array_equal(row_counts, target_counts):
                continue
            reference = Structure(
                lattices[row],
                [chemical_symbols[int(z)] for z in numbers],
                np.asarray(x_data[start:start + atom_count], dtype=float),
                coords_are_cartesian=False,
                to_unit_cell=True,
            )
            if matcher.fit(target, reference):
                matches.append({
                    "row": row,
                    "pbe_ev": float(pbe[row]),
                    "hse_ev": float(hse[row]),
                })
    return matches


def _dataset_training_arrays(path: Path):
    import h5py
    import numpy as np
    from ase.data import chemical_symbols

    with h5py.File(path, "r") as h5:
        pbe = np.asarray(h5["band_gap"][:], dtype=float)
        hse = np.asarray(h5["properties/band_gap_hse06"][:], dtype=float)
        atoms_count = np.asarray(h5["num_atoms"][:], dtype=int)
        ptr = np.asarray(h5["ptr"][:], dtype=int)
        z = h5["z"]
        lattice = h5["lattice"]
        periodic = np.asarray(h5["pbc"][:], dtype=bool)

        mask = np.isfinite(pbe) & np.isfinite(hse)
        indices = np.flatnonzero(mask)
        rows, groups, selected = [], [], []
        rare_earth_count = 0
        element_pair_counts: dict[str, int] = {}
        for i in indices:
            start = int(ptr[i])
            symbols = np.asarray(z[start:start + int(atoms_count[i])], dtype=int)
            if not periodic[i].all():
                continue
            feat, group, has_re = _structure_features(
                symbols, lattice[i], float(pbe[i])
            )
            rows.append(feat)
            groups.append(group)
            selected.append(int(i))
            rare_earth_count += int(has_re)
            for atomic_number in set(symbols.tolist()):
                symbol = chemical_symbols[int(atomic_number)]
                element_pair_counts[symbol] = element_pair_counts.get(symbol, 0) + 1
        selected_array = np.asarray(selected, dtype=int)
        return (
            np.asarray(rows, dtype=float),
            np.asarray(hse[selected_array] - pbe[selected_array], dtype=float),
            np.asarray(groups, dtype=str),
            rare_earth_count,
            element_pair_counts,
            selected_array,
        )


def _dataset_pair_coverage(path: Path) -> tuple[int, dict[str, int]]:
    """Collect small exact-reference report counts without computing features."""
    import h5py
    import numpy as np
    from ase.data import chemical_symbols

    rare_earth_count = 0
    element_pair_counts: dict[str, int] = {}
    with h5py.File(path, "r") as h5:
        pbe = np.asarray(h5["band_gap"][:], dtype=float)
        hse = np.asarray(h5["properties/band_gap_hse06"][:], dtype=float)
        atoms_count = np.asarray(h5["num_atoms"][:], dtype=int)
        ptr = np.asarray(h5["ptr"][:], dtype=int)
        periodic = np.asarray(h5["pbc"][:], dtype=bool)
        z_data = h5["z"]
        for row in np.flatnonzero(np.isfinite(pbe) & np.isfinite(hse)):
            if not periodic[row].all():
                continue
            start = int(ptr[row])
            symbols = np.unique(z_data[start:start + int(atoms_count[row])])
            rare_earth_count += int(bool(set(symbols.tolist()) & RARE_EARTH_Z))
            for atomic_number in symbols:
                symbol = chemical_symbols[int(atomic_number)]
                element_pair_counts[symbol] = element_pair_counts.get(symbol, 0) + 1
    return rare_earth_count, element_pair_counts


def _spin_features(net_magmom: float | None) -> list[float]:
    """|net moment| and an open-shell flag. Unknown spin is encoded as closed-shell."""
    if net_magmom is None:
        return [0.0, 0.0]
    moment = float(net_magmom)
    if not math.isfinite(moment):
        raise ValueError("The net magnetic moment must be a finite number in mu_B.")
    moment = abs(moment)
    return [moment, float(moment > OPEN_SHELL_MAGMOM_MU_B)]


def _local_features(atoms: Any) -> list[float]:
    """Metal-site coordination: mean/min coordination number, mean M-O and M-N
    distance, and the share of N among metal neighbours (zeros without metals).

    Held-out QMOF tests: these lower grouped-split MAE from 0.215 to 0.206 eV.
    """
    import numpy as np
    from ase.data import covalent_radii
    from ase.neighborlist import NeighborList

    numbers = atoms.numbers
    metals = [i for i, z in enumerate(numbers) if int(z) not in _LIGAND_Z]
    if not metals:
        return [0.0] * 5
    neighbor_list = NeighborList(
        [covalent_radii[int(z)] * 1.15 for z in numbers], self_interaction=False, bothways=True
    )
    neighbor_list.update(atoms)
    coordination, d_o, d_n, n_share = [], [], [], []
    for i in metals:
        idx, offsets = neighbor_list.get_neighbors(i)
        coordination.append(float(len(idx)))
        if len(idx) == 0:
            continue
        dist = np.linalg.norm(
            atoms.positions[idx] + offsets @ atoms.cell - atoms.positions[i], axis=1
        )
        z = numbers[idx]
        if (z == 8).any():
            d_o.append(float(dist[z == 8].mean()))
        if (z == 7).any():
            d_n.append(float(dist[z == 7].mean()))
        n_share.append(float((z == 7).mean()))
    return [
        float(np.mean(coordination)), float(np.min(coordination)),
        float(np.mean(d_o)) if d_o else 0.0, float(np.mean(d_n)) if d_n else 0.0,
        float(np.mean(n_share)) if n_share else 0.0,
    ]


@dataclass(frozen=True)
class QmofTrainingData:
    """Featurized QMOF pairs. ``row_index`` maps each row back to its HDF5 row."""

    x: Any
    delta: Any
    groups: Any
    open_shell: Any
    elements: tuple[frozenset[str], ...]
    row_index: Any
    pbe: Any
    hse: Any


@dataclass(frozen=True)
class QmofDeltaModel:
    """A fitted PBE -> HSE06 correction plus its validation diagnostics."""

    model: Any
    scaler: Any
    neighbors: Any
    training_neighbor_distance_p95: float
    grouped_cv_mae_ev: float
    mean_delta_baseline_mae_ev: float
    grouped_cv_r2: float
    radius_all_ev: float
    radius_open_ev: float | None
    radius_closed_ev: float | None
    element_cv_mae_ev: dict[str, float]
    element_pair_counts: dict[str, int]
    open_shell_metal_counts: dict[str, int]
    open_shell_pair_count: int
    rare_earth_pair_count: int
    n_pairs: int
    metal_radius_ev: dict[str, float]


def _feature_cache_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}.features-v{FEATURE_VERSION}.npz")


def load_qmof_training_data(path: str | Path, use_cache: bool = True) -> QmofTrainingData:
    """Featurize every usable QMOF pair.

    Coordination features take ~40 s for the full dataset, so the result is
    cached next to the dataset, keyed by its SHA-256 and FEATURE_VERSION. A
    cache that cannot be read or written is ignored, never an error.
    """
    import h5py
    import numpy as np
    from ase import Atoms
    from ase.data import chemical_symbols

    path = Path(path)
    cache = _feature_cache_path(path)
    digest = file_sha256(path) if use_cache else ""
    if use_cache and cache.exists():
        try:
            stored = np.load(cache, allow_pickle=False)
            if str(stored["sha256"]) == digest:
                return QmofTrainingData(
                    x=stored["x"], delta=stored["delta"], groups=stored["groups"],
                    open_shell=stored["open_shell"],
                    elements=tuple(frozenset(e.split("|")) for e in stored["elements"]),
                    row_index=stored["row_index"], pbe=stored["pbe"], hse=stored["hse"],
                )
        except Exception:
            pass

    with h5py.File(path, "r") as h5:
        pbe = np.asarray(h5["band_gap"][:], dtype=float)
        hse = np.asarray(h5["properties/band_gap_hse06"][:], dtype=float)
        magmom = np.asarray(h5["properties/net_magmom"][:], dtype=float)
        atoms_count = np.asarray(h5["num_atoms"][:], dtype=int)
        ptr = np.asarray(h5["ptr"][:], dtype=int)
        z = h5["z"][:]
        fractional = h5["x"][:]
        lattice = h5["lattice"][:]
        periodic = np.asarray(h5["pbc"][:], dtype=bool)

    selected = [
        int(i) for i in np.flatnonzero(np.isfinite(pbe) & np.isfinite(hse))
        if periodic[i].all()
    ]
    rows, groups, open_shell, elements = [], [], [], []
    for i in selected:
        start = int(ptr[i])
        stop = start + int(atoms_count[i])
        numbers = np.asarray(z[start:stop], dtype=int)
        feat, group, _ = _structure_features(numbers, lattice[i], float(pbe[i]))
        moment = float(magmom[i]) if np.isfinite(magmom[i]) else 0.0
        spin = _spin_features(moment)
        atoms = Atoms(numbers=numbers, scaled_positions=fractional[start:stop],
                      cell=lattice[i], pbc=True)
        rows.append(feat + spin + _local_features(atoms))
        groups.append(group)
        open_shell.append(bool(spin[1]))
        elements.append(frozenset(chemical_symbols[int(k)] for k in set(numbers.tolist())))
    index = np.asarray(selected, dtype=int)
    data = QmofTrainingData(
        x=np.asarray(rows, dtype=float),
        delta=hse[index] - pbe[index],
        groups=np.asarray(groups, dtype=str),
        open_shell=np.asarray(open_shell, dtype=bool),
        elements=tuple(elements),
        row_index=index,
        pbe=pbe[index],
        hse=hse[index],
    )
    if use_cache:
        try:
            with open(cache, "wb") as handle:
                np.savez(
                    handle, sha256=np.asarray(digest), x=data.x, delta=data.delta,
                    groups=data.groups, open_shell=data.open_shell,
                    elements=np.asarray(["|".join(sorted(e)) for e in data.elements]),
                    row_index=data.row_index, pbe=data.pbe, hse=data.hse,
                )
        except OSError:
            pass
    return data


def _hgb_model():
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        max_iter=180, max_leaf_nodes=25, l2_regularization=1.0,
        learning_rate=0.08, random_state=27,
    )


def fit_qmof_delta_model(data: QmofTrainingData, train_mask: Any = None) -> QmofDeltaModel:
    """Validate and fit the delta model on ``train_mask`` rows (all rows if None).

    ``train_mask`` lets a benchmark hold out rows; the UI always trains on all rows.
    """
    import numpy as np
    from ase.data import chemical_symbols
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    mask = (np.ones(len(data.delta), dtype=bool) if train_mask is None
            else np.asarray(train_mask, dtype=bool))
    x, delta, groups = data.x[mask], data.delta[mask], data.groups[mask]
    open_shell = data.open_shell[mask]
    elements = [e for e, keep in zip(data.elements, mask) if keep]
    n_pairs = int(mask.sum())
    if n_pairs < 100:
        raise ValueError(f"Only {n_pairs} usable QMOF pairs remain after identity checks; refusing to fit.")
    if len(np.unique(groups)) < 5:
        raise ValueError("At least five composition groups are required for validation.")

    splitter = GroupKFold(n_splits=5)
    oof = cross_val_predict(_hgb_model(), x, delta, cv=splitter, groups=groups)
    baseline = np.empty_like(delta)
    for train_idx, test_idx in splitter.split(x, delta, groups):
        baseline[test_idx] = float(np.mean(delta[train_idx]))
    residual = np.abs(delta - oof)

    def radius(rows):
        if int(rows.sum()) < MIN_OPEN_SHELL_ANALOGS:
            return None
        return float(np.quantile(residual[rows], 0.90, method="higher"))

    element_cv_mae = {}
    element_offset = 9
    for atomic_number in RARE_EARTH_Z:
        rows = x[:, element_offset + atomic_number - 1] > 0
        if int(rows.sum()) >= 5:
            element_cv_mae[chemical_symbols[atomic_number]] = float(
                mean_absolute_error(delta[rows], oof[rows])
            )

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    neighbors = NearestNeighbors(n_neighbors=min(6, len(x_scaled))).fit(x_scaled)
    train_distances, _ = neighbors.kneighbors(x_scaled)
    # Drop the self-match; compare a target's local density with training rows.
    train_p95 = float(np.quantile(train_distances[:, 1:].mean(axis=1), 0.95))

    rare_earth_symbols = {chemical_symbols[z] for z in RARE_EARTH_Z}
    spin_metal_symbols = {chemical_symbols[z] for z in SPIN_METAL_Z}
    element_pair_counts: dict[str, int] = {}
    open_shell_metal_counts: dict[str, int] = {}
    for row_elements, is_open in zip(elements, open_shell):
        for symbol in row_elements:
            element_pair_counts[symbol] = element_pair_counts.get(symbol, 0) + 1
            if is_open and symbol in spin_metal_symbols:
                open_shell_metal_counts[symbol] = open_shell_metal_counts.get(symbol, 0) + 1

    metal_radius = {}
    for symbol in spin_metal_symbols:
        rows = np.fromiter((symbol in e for e in elements), dtype=bool, count=len(elements))
        if int(rows.sum()) >= MIN_ROWS_PER_METAL_RADIUS:
            metal_radius[symbol] = float(np.quantile(residual[rows], 0.90, method="higher"))

    return QmofDeltaModel(
        model=_hgb_model().fit(x, delta),
        scaler=scaler,
        neighbors=neighbors,
        training_neighbor_distance_p95=train_p95,
        grouped_cv_mae_ev=float(mean_absolute_error(delta, oof)),
        mean_delta_baseline_mae_ev=float(mean_absolute_error(delta, baseline)),
        grouped_cv_r2=float(r2_score(delta, oof)),
        radius_all_ev=float(np.quantile(residual, 0.90, method="higher")),
        radius_open_ev=radius(open_shell),
        radius_closed_ev=radius(~open_shell),
        element_cv_mae_ev=element_cv_mae,
        element_pair_counts=element_pair_counts,
        open_shell_metal_counts=open_shell_metal_counts,
        open_shell_pair_count=int(open_shell.sum()),
        rare_earth_pair_count=sum(bool(e & rare_earth_symbols) for e in elements),
        n_pairs=n_pairs,
        metal_radius_ev=metal_radius,
    )


def assess_qmof_target(
    fitted: QmofDeltaModel,
    structure: Any,
    pbe_band_gap_ev: float,
    net_magmom: float | None = None,
    *,
    dataset_path: str | Path = "",
    dataset_sha256: str = "",
    extra_warnings: tuple[str, ...] = (),
) -> FidelityPrediction:
    """Apply a fitted model to one target and decide whether to report a number."""
    import numpy as np
    from ase.data import chemical_symbols

    base_features, _, target_has_re = _structure_features(
        structure.numbers, structure.cell.array, float(pbe_band_gap_ev)
    )
    spin = _spin_features(net_magmom)
    features = np.asarray(
        base_features + spin + _local_features(structure), dtype=float
    ).reshape(1, -1)
    target_open = None if net_magmom is None else bool(spin[1])
    target_elements = tuple(sorted({chemical_symbols[int(z)] for z in structure.numbers}))

    target_distances, _ = fitted.neighbors.kneighbors(fitted.scaler.transform(features))
    target_distance = float(target_distances.mean())
    estimate = float(pbe_band_gap_ev + fitted.model.predict(features)[0])

    warnings: list[str] = list(extra_warnings)
    status = "supported"
    if fitted.grouped_cv_mae_ev >= fitted.mean_delta_baseline_mae_ev:
        status = "weak_validation"
        warnings.append(
            "The model did not beat a mean-delta baseline in grouped validation; "
            "no numeric estimate is reported."
        )

    # Uncertainty: open- and closed-shell MOFs get their own residual radius.
    radii = [r for r in (fitted.radius_all_ev, fitted.radius_open_ev,
                         fitted.radius_closed_ev) if r is not None]
    if target_open is None:
        error_radius = max(radii)
        interval_basis = "spin state not given: widest open-/closed-shell radius"
        warnings.append(
            "No net magnetic moment was given, so the model assumed a closed-shell "
            "result and widened the interval to cover open-shell error. Enter the "
            "moment from the PBE run (0 for a closed-shell result)."
        )
    elif target_open:
        error_radius = fitted.radius_open_ev or fitted.radius_all_ev
        interval_basis = "open-shell training residuals"
    else:
        error_radius = fitted.radius_closed_ev or fitted.radius_all_ev
        interval_basis = "closed-shell training residuals"
    # A metal whose MOFs are harder to predict widens the bar for its targets.
    metal_radii = {m: fitted.metal_radius_ev[m] for m in target_elements
                   if m in fitted.metal_radius_ev}
    if metal_radii and max(metal_radii.values()) > error_radius:
        widest = max(metal_radii, key=metal_radii.get)
        error_radius = metal_radii[widest]
        interval_basis += f", widened to the {widest}-MOF residuals"


    analog_counts: dict[str, int] | None = None
    if target_open:
        metals = [s for s in target_elements if chemical_symbols.index(s) in SPIN_METAL_Z]
        analog_counts = {m: fitted.open_shell_metal_counts.get(m, 0) for m in metals}
        best = max(analog_counts.values()) if analog_counts else fitted.open_shell_pair_count
        if best < MIN_OPEN_SHELL_ANALOGS:
            status = "insufficient_open_shell_analogs"
            shown = ", ".join(f"{m}: {n}" for m, n in analog_counts.items()) or "none"
            warnings.append(
                "The PBE result is open-shell, but QMOF has fewer than "
                f"{MIN_OPEN_SHELL_ANALOGS} open-shell MOFs containing any of the "
                f"target's metals ({shown}). Held-out tests show the PBE→HSE06 "
                "correction does not transfer to open-shell chemistry it has not "
                "seen; no numeric estimate is reported."
            )
        else:
            warnings.append(
                "Open-shell target: held-out QMOF tests show larger errors for "
                "open-shell transition-metal MOFs, so the interval uses open-shell "
                "residuals."
            )

    if target_distance > fitted.training_neighbor_distance_p95:
        status = "out_of_domain"
        warnings.append(
            "The target's feature-space distance exceeds the 95th percentile "
            "of training-set local distances; no numeric estimate is reported."
        )
    if target_has_re and fitted.rare_earth_pair_count < 50:
        warnings.append(
            f"QMOF v18 has only {fitted.rare_earth_pair_count} rare-earth-containing "
            "paired rows; the grouped score is MOF-wide, not a rare-earth-specific "
            "validation."
        )
    if target_has_re:
        warnings.append(
            "The QMOF analogs do not validate a target-specific Hubbard U, SOC, "
            "oxidation state, or magnetic ground state."
        )

    target_rare_earths = set(target_elements) & {
        chemical_symbols[z] for z in RARE_EARTH_Z
    }
    for element in sorted(target_rare_earths):
        count = fitted.element_pair_counts.get(element, 0)
        if count < 50:
            warnings.append(
                f"QMOF v18 has only {count} paired structures containing {element}; "
                "the MOF-wide validation score is not element-specific validation."
            )
        if element in QMOF_F_IN_CORE_LANTHANIDES:
            warnings.append(
                f"QMOF computes {element} with the VASP {element}_3 PAW potential, "
                "which keeps the 4f electrons in the core. The estimate corresponds "
                "to that f-in-core treatment, not to a calculation with explicit 4f "
                "electrons, +U, or SOC."
                + (" A nonzero moment suggests your PBE run treats 4f explicitly, "
                   "which does not match QMOF." if target_open else "")
            )

    reportable = status == "supported"
    return FidelityPrediction(
        status=status,
        estimate_ev=estimate if reportable else None,
        interval90_ev=(estimate - error_radius, estimate + error_radius) if reportable else None,
        grouped_cv_mae_ev=fitted.grouped_cv_mae_ev,
        mean_delta_baseline_mae_ev=fitted.mean_delta_baseline_mae_ev,
        grouped_cv_r2=fitted.grouped_cv_r2,
        rare_earth_pair_count=fitted.rare_earth_pair_count,
        element_pair_counts=fitted.element_pair_counts,
        element_cv_mae_ev=fitted.element_cv_mae_ev,
        target_elements=target_elements,
        target_has_rare_earth=target_has_re,
        target_neighbor_distance=target_distance,
        training_neighbor_distance_p95=fitted.training_neighbor_distance_p95,
        dataset_path=str(dataset_path),
        dataset_sha256=dataset_sha256,
        warnings=tuple(warnings),
        target_net_magmom=None if net_magmom is None else float(net_magmom),
        target_open_shell=target_open,
        open_shell_analog_counts=analog_counts,
        interval_basis=interval_basis,
    )


def predict_qmof_hse_band_gap(
    structure: Any,
    pbe_band_gap_ev: float,
    dataset_path: str | Path,
    net_magmom: float | None = None,
    blind_test: bool = False,
) -> FidelityPrediction:
    """Return an exact QMOF reference, or fit the delta model and assess the target.

    ``net_magmom`` is the total magnetic moment (mu_B per cell) of the target's
    PBE run; pass 0 for a closed-shell result and None if it is unknown.

    ``blind_test`` hides the target from the model: an exact QMOF match is not
    returned, and the matched rows plus every QMOF MOF with the same reduced
    composition are left out of training (as in the grouped benchmark), so no
    near-twin can carry the answer. The stored HSE06 is attached afterwards as
    ``blind_reference_ev`` for comparison.
    """
    import numpy as np
    from ase.data import chemical_symbols

    path = Path(dataset_path)
    _validate_qmof_file(path)
    atoms = structure
    target_pbe = float(pbe_band_gap_ev)
    _, _, target_has_re = _structure_features(
        atoms.numbers, atoms.cell.array, target_pbe
    )
    target_elements = tuple(sorted({chemical_symbols[int(z)] for z in atoms.numbers}))
    warnings: list[str] = []

    exact_matches = _find_exact_qmof_matches(atoms, path)
    exact_rows = {int(match["row"]) for match in exact_matches}
    direct_matches = [
        match for match in exact_matches
        if math.isfinite(float(match["pbe_ev"]))
        and math.isfinite(float(match["hse_ev"]))
        and abs(float(match["pbe_ev"]) - target_pbe) <= 0.05
    ]
    if direct_matches and not blind_test:
        direct_values = [float(match["hse_ev"]) for match in direct_matches]
        if max(direct_values) - min(direct_values) <= 0.02:
            rows = tuple(sorted(int(match["row"]) for match in direct_matches))
            rare_count, element_pair_counts = _dataset_pair_coverage(path)
            return FidelityPrediction(
                status="exact_reference",
                estimate_ev=float(np.median(direct_values)),
                interval90_ev=None,
                grouped_cv_mae_ev=None,
                mean_delta_baseline_mae_ev=None,
                grouped_cv_r2=None,
                rare_earth_pair_count=rare_count,
                element_pair_counts=element_pair_counts,
                element_cv_mae_ev={},
                target_elements=target_elements,
                target_has_rare_earth=target_has_re,
                target_neighbor_distance=None,
                training_neighbor_distance_p95=None,
                dataset_path=str(path),
                dataset_sha256=file_sha256(path),
                warnings=(
                    "The uploaded structure matched a QMOF v18 structure and the "
                    "provided PBE gap agrees within 0.05 eV. This is the dataset's "
                    "paired HSE06 reference, not a model prediction or uncertainty interval.",
                ),
                reference_row_indices=rows,
            )
        warnings.append(
            "Multiple exact QMOF structure rows have inconsistent HSE06 labels; "
            "SciLink will not choose one as a direct reference."
        )
    elif blind_test:
        pass
    elif exact_rows and any(
        math.isfinite(float(match["pbe_ev"]))
        and math.isfinite(float(match["hse_ev"]))
        for match in exact_matches
    ):
        warnings.append(
            "The structure matches QMOF, but its paired PBE gap does not agree "
            "with the supplied value within 0.05 eV. Matched rows are excluded "
            "from model fitting to prevent target leakage."
        )
    elif exact_rows:
        warnings.append(
            "The structure matches QMOF, but no paired HSE06 value is available. "
            "Matched rows are excluded from model fitting to prevent target leakage."
        )
    data = load_qmof_training_data(path)
    # Rows that are the target itself are excluded to prevent label leakage.
    train_mask = ~np.isin(data.row_index, np.asarray(sorted(exact_rows), dtype=int))
    blind_reference = None
    if blind_test:
        _, group, _ = _composition_features(atoms.numbers)
        train_mask &= data.groups != group
        paired = [float(m["hse_ev"]) for m in exact_matches if math.isfinite(float(m["hse_ev"]))]
        if paired:
            blind_reference = float(np.median(paired))
            warnings.append(
                f"Blind test: {int((~train_mask).sum())} QMOF MOF(s) — this one and any "
                "with the same composition — were hidden from training. QMOF's stored "
                "HSE06 is shown only for comparison."
            )
        else:
            warnings.append(
                "Blind test: no paired HSE06 for this structure in QMOF, so there is "
                "nothing to compare against; MOFs with the same composition were still hidden."
            )
    fitted = fit_qmof_delta_model(data, train_mask=train_mask)
    result = assess_qmof_target(
        fitted, atoms, target_pbe, net_magmom,
        dataset_path=path, dataset_sha256=file_sha256(path),
        extra_warnings=tuple(warnings),
    )
    if blind_test:
        from dataclasses import replace

        result = replace(result, blind_reference_ev=blind_reference,
                         blind_excluded_rows=int((~train_mask).sum()))
    return result


def rank_unpaired_qmof_candidates(
    target_structure: Any,
    target_pbe_band_gap_ev: float,
    dataset_path: str | Path,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Rank QMOF structures with PBE labels but no HSE06 label for follow-up.

    Candidates are nearest descriptor-space analogs to the target, with exact
    rare-earth species required when the target contains a lanthanide. This is
    a deterministic screening list, not an active-learning uncertainty score;
    atomic coordinates/topology are not represented by the current descriptors.
    """
    import numpy as np
    from ase import Atoms
    from ase.data import chemical_symbols
    from sklearn.preprocessing import StandardScaler

    if not 1 <= int(limit) <= 20:
        raise ValueError("Candidate count must be between 1 and 20.")
    path = Path(dataset_path)
    _validate_qmof_file(path)
    target_numbers = set(int(z) for z in target_structure.numbers)
    target_re = target_numbers & RARE_EARTH_Z
    target_features, _, _ = _structure_features(
        target_structure.numbers,
        target_structure.cell.array,
        float(target_pbe_band_gap_ev),
    )
    training_x, _, _, _, _, _ = _dataset_training_arrays(path)
    scaler = StandardScaler().fit(training_x)
    target_scaled = scaler.transform(np.asarray(target_features).reshape(1, -1))[0]

    import h5py

    candidates = []
    with h5py.File(path, "r") as h5:
        low = h5["band_gap"]
        high = h5["properties/band_gap_hse06"]
        atom_counts = h5["num_atoms"]
        ptr = h5["ptr"]
        z_data = h5["z"]
        x_data = h5["x"]
        lattices = h5["lattice"]
        pbc = h5["pbc"]
        for row in range(len(low)):
            if not np.isfinite(low[row]) or np.isfinite(high[row]) or not np.asarray(pbc[row]).all():
                continue
            count = int(atom_counts[row])
            start = int(ptr[row])
            numbers = np.asarray(z_data[start:start + count], dtype=int)
            row_elements = set(numbers.tolist())
            if target_re and not target_re.issubset(row_elements):
                continue
            features, _, _ = _structure_features(numbers, lattices[row], float(low[row]))
            candidate_scaled = scaler.transform(np.asarray(features).reshape(1, -1))[0]
            distance = float(np.linalg.norm(candidate_scaled - target_scaled))
            atoms = Atoms(
                numbers=numbers,
                scaled_positions=np.asarray(x_data[start:start + count], dtype=float),
                cell=np.asarray(lattices[row], dtype=float),
                pbc=True,
            )
            candidates.append({
                "row_index": int(row),
                "formula": atoms.get_chemical_formula(),
                "pbe_band_gap_ev": float(low[row]),
                "target_descriptor_distance": distance,
                "atoms": atoms,
            })
    candidates.sort(key=lambda item: (item["target_descriptor_distance"], item["row_index"]))
    return candidates[:int(limit)]


@dataclass(frozen=True)
class LocalDeltaCalibration:
    status: str
    estimate: float | None
    interval90: tuple[float, float] | None
    n_pairs: int
    n_groups: int
    grouped_cv_mae: float
    low_only_baseline_mae: float
    baseline_description: str
    mean_delta: float
    calibration_basis: str
    warnings: tuple[str, ...] = ()


def calibrate_local_delta(
    records: list[dict[str, Any]],
    target_low_value: float,
    *,
    low_method: str,
    high_method: str,
    observable: str,
    units: str,
    geometry_protocol: str,
    state_signature: str,
    target_base_high_prediction: float | None = None,
) -> LocalDeltaCalibration:
    """Calibrate a target-domain constant delta from reviewed paired references.

    This intentionally is not high-dimensional fine-tuning: with 5–20 target
    calculations, fit one grouped target-domain offset and compare it to the
    zero-correction baseline by leave-one-group-out validation.
    """
    import numpy as np

    def clean(value: Any) -> str:
        return " ".join(str(value or "").strip().casefold().split())

    expected = {
        "low_method": low_method,
        "high_method": high_method,
        "observable": observable,
        "units": units,
        "geometry_protocol": geometry_protocol,
        "state_signature": state_signature,
    }
    for key, value in expected.items():
        if not clean(value):
            raise ValueError(f"{key.replace('_', ' ')} must be specified for calibration.")
    if not 5 <= len(records) <= 20:
        raise ValueError("Calibration requires 5–20 reviewed paired records.")

    structure_ids: set[str] = set()
    groups: dict[str, list[float]] = {}
    base_values: list[float | None] = []
    for index, record in enumerate(records, start=1):
        if clean(record.get("include_in_training")) not in {"true", "yes", "1"}:
            raise ValueError(f"Record {index} is not explicitly approved for training.")
        if clean(record.get("user_verified")) not in {"true", "yes", "1"}:
            raise ValueError(f"Record {index} is not marked as user verified.")
        if clean(record.get("compatibility")) != "compatible":
            raise ValueError(f"Record {index} is not marked method/structure compatible.")
        if clean(record.get("same_geometry")) not in {"true", "yes", "1"}:
            raise ValueError(f"Record {index} does not confirm the same low/high geometry.")
        for key, value in expected.items():
            if clean(record.get(key)) != clean(value):
                raise ValueError(
                    f"Record {index} has incompatible {key.replace('_', ' ')}; "
                    "unlike protocols or material states cannot be combined."
                )
        structure_id = str(record.get("structure_id", "")).strip()
        group = str(record.get("structure_group", "")).strip() or structure_id
        if not structure_id or not group:
            raise ValueError(f"Record {index} needs structure_id and structure_group.")
        if structure_id in structure_ids:
            raise ValueError(f"Duplicate structure_id {structure_id!r}; use one row per structure.")
        structure_ids.add(structure_id)
        try:
            low = float(record["value_low"])
            high = float(record["value_high"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Record {index} needs numeric value_low and value_high.") from exc
        if not math.isfinite(low) or not math.isfinite(high):
            raise ValueError(f"Record {index} has a non-finite paired value.")
        base_raw = str(record.get("base_high_prediction", "")).strip()
        if base_raw:
            try:
                base_value = float(base_raw)
            except ValueError as exc:
                raise ValueError(f"Record {index} has an invalid base_high_prediction.") from exc
            if not math.isfinite(base_value):
                raise ValueError(f"Record {index} has a non-finite base_high_prediction.")
            base_values.append(base_value)
            residual = high - base_value
        else:
            base_values.append(None)
            residual = high - low
        groups.setdefault(group, []).append(residual)

    if len(groups) < 5:
        raise ValueError("At least five independent structure groups are required for calibration.")
    if not math.isfinite(float(target_low_value)):
        raise ValueError("The target low-fidelity value must be finite.")
    has_base = [value is not None for value in base_values]
    if any(has_base) and not all(has_base):
        raise ValueError("Provide base_high_prediction for every row or for none of them.")
    if all(has_base) and target_base_high_prediction is None:
        raise ValueError("The target's base high-fidelity prediction is required for model calibration.")
    if not any(has_base) and target_base_high_prediction is not None:
        raise ValueError("Reference rows need base_high_prediction to calibrate a target base prediction.")
    if target_base_high_prediction is not None and not math.isfinite(float(target_base_high_prediction)):
        raise ValueError("The target base high-fidelity prediction must be finite.")

    group_deltas = np.asarray([np.mean(values) for values in groups.values()], dtype=float)
    errors: list[float] = []
    low_only_errors: list[float] = []
    for held_out_index, held_out_delta in enumerate(group_deltas):
        training = np.delete(group_deltas, held_out_index)
        estimate_delta = float(np.mean(training))
        errors.append(abs(float(held_out_delta) - estimate_delta))
        low_only_errors.append(abs(float(held_out_delta)))
    cv_mae = float(np.mean(errors))
    baseline_mae = float(np.mean(low_only_errors))
    mean_delta = float(np.mean(group_deltas))
    status = "supported" if cv_mae < baseline_mae else "weak_validation"
    calibration_basis = (
        "public/model residual correction"
        if all(has_base) else "target-domain low-to-high mean delta"
    )
    baseline_description = (
        "uncorrected public/model prediction"
        if all(has_base) else "low-only zero-delta estimate"
    )
    target_base = (
        float(target_base_high_prediction)
        if all(has_base) else float(target_low_value)
    )
    estimate = target_base + mean_delta if status == "supported" else None
    interval = None
    warnings = []
    if status == "supported":
        radius = float(np.quantile(errors, 0.90, method="higher"))
        interval = (estimate - radius, estimate + radius)
        warnings.append(
            f"This is a {calibration_basis}, not a retrained high-dimensional "
            "structure-property model. Its interval uses grouped holdout errors "
            "and is empirical, not guaranteed coverage."
        )
        if len(groups) < 9:
            # A 90% split-conformal bound needs ceil(0.9 * (n + 1)) <= n, i.e. n >= 9.
            warnings.append(
                f"Only {len(groups)} independent groups: the interval is the largest "
                "held-out error and is likely too narrow. A 90% interval needs at least "
                "9 groups; add references before relying on it."
            )
    else:
        warnings.append(
            "Grouped calibration did not beat the low-only baseline; no numeric "
            "high-fidelity estimate is reported. Add more representative paired references."
        )
    return LocalDeltaCalibration(
        status=status,
        estimate=estimate,
        interval90=interval,
        n_pairs=len(records),
        n_groups=len(groups),
        grouped_cv_mae=cv_mae,
        low_only_baseline_mae=baseline_mae,
        baseline_description=baseline_description,
        mean_delta=mean_delta,
        calibration_basis=calibration_basis,
        warnings=tuple(warnings),
    )
