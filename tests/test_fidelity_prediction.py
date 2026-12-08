import h5py
import numpy as np
import pytest
from ase import Atoms

from scilink.agents.sim_agents.fidelity_prediction import (
    FidelityPrediction,
    build_reference_campaign_plan,
    QMOF_ROWS,
    _composition_features,
    _structure_features,
    _validate_qmof_file,
)
from scilink.ui.components.fidelity_prediction import _prediction_report
from scilink.skills.simulation_analysis.high_fidelity_prediction.context import (
    load_high_fidelity_context_modules,
)


def test_composition_features_reduce_formula_and_mark_lanthanide():
    fractions, group, has_rare_earth = _composition_features([70, 70, 8, 8, 8])

    assert group == "8:3;70:2"
    assert fractions[7] == pytest.approx(3 / 5)
    assert fractions[69] == pytest.approx(2 / 5)
    assert has_rare_earth


def test_structure_features_include_band_gap_composition_and_cell():
    atoms = Atoms("Si2", scaled_positions=[[0, 0, 0], [0.25, 0.25, 0.25]],
                  cell=[5.4, 5.4, 5.4], pbc=True)

    features, group, has_rare_earth = _structure_features(
        atoms.numbers, atoms.cell.array, 0.7
    )

    assert len(features) == 103
    assert features[0] == pytest.approx(0.7)
    assert group == "14:1"
    assert not has_rare_earth


def test_qmof_validator_rejects_wrong_dataset_row_count(tmp_path):
    path = tmp_path / "wrong.hdf5"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("z", data=np.array([], dtype=int))
        h5.create_dataset("ptr", data=np.array([0, 0]))
        h5.create_dataset("num_atoms", data=np.array([0, 0]))
        h5.create_dataset("lattice", data=np.zeros((2, 3, 3)))
        h5.create_dataset("pbc", data=np.ones((2, 3), dtype=bool))
        h5.create_dataset("band_gap", data=np.array([0.0, np.nan]))
        h5.create_dataset("properties/band_gap_hse06", data=np.array([0.0, np.nan]))

    with pytest.raises(ValueError, match=f"Expected QMOF v18 with {QMOF_ROWS} rows"):
        _validate_qmof_file(path)


def test_withheld_prediction_report_is_renderable(monkeypatch):
    import scilink.ui.components.fidelity_prediction as ui

    monkeypatch.setattr(ui.st, "session_state", {})
    result = FidelityPrediction(
        status="out_of_domain",
        estimate_ev=None,
        interval90_ev=None,
        grouped_cv_mae_ev=0.2,
        mean_delta_baseline_mae_ev=0.4,
        grouped_cv_r2=0.7,
        rare_earth_pair_count=1251,
        element_pair_counts={"Yb": 36},
        element_cv_mae_ev={"Yb": 0.3},
        target_elements=("O", "Yb"),
        target_has_rare_earth=True,
        target_neighbor_distance=10.0,
        training_neighbor_distance_p95=6.0,
        dataset_path="cached.hdf5",
        dataset_sha256="abc123",
        warnings=("Target is out of domain",),
    )

    report = _prediction_report(result)

    assert "withheld after validation checks" in report
    assert "not reported" in report


def test_qmof_exact_pair_is_returned_directly_before_model_fit(tmp_path, monkeypatch):
    import scilink.agents.sim_agents.fidelity_prediction as model

    atoms = Atoms("Si2", scaled_positions=[[0, 0, 0], [0.25, 0.25, 0.25]],
                  cell=[5.4, 5.4, 5.4], pbc=True)
    path = tmp_path / "qmof.hdf5"
    path.write_bytes(b"cached QMOF fixture")
    monkeypatch.setattr(model, "_validate_qmof_file", lambda _: None)
    monkeypatch.setattr(
        model,
        "_find_exact_qmof_matches",
        lambda *_: [{"row": 17, "pbe_ev": 0.71, "hse_ev": 1.24}],
    )
    monkeypatch.setattr(
        model, "_dataset_pair_coverage", lambda _: (0, {"Si": 110}),
    )
    monkeypatch.setattr(
        model, "_dataset_training_arrays",
        lambda _: pytest.fail("Exact paired references should bypass model feature extraction."),
    )

    result = model.predict_qmof_hse_band_gap(atoms, 0.72, path)

    assert result.status == "exact_reference"
    assert result.estimate_ev == pytest.approx(1.24)
    assert result.interval90_ev is None
    assert result.grouped_cv_mae_ev is None
    assert result.reference_row_indices == (17,)


def test_unpaired_qmof_candidates_are_ranked_and_same_rare_earth_is_required(
    tmp_path, monkeypatch
):
    import scilink.agents.sim_agents.fidelity_prediction as model

    path = tmp_path / "qmof.hdf5"
    atoms = Atoms("YbO2", scaled_positions=[[0, 0, 0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]],
                  cell=[5.4, 5.4, 5.4], pbc=True)
    monkeypatch.setattr(model, "_validate_qmof_file", lambda _: None)
    training = np.vstack([
        model._structure_features([70, 8, 8], atoms.cell.array, 0.8)[0],
        model._structure_features([70, 8, 8], atoms.cell.array, 1.0)[0],
    ])
    monkeypatch.setattr(
        model, "_dataset_training_arrays",
        lambda _: (training, np.zeros(2), np.array(["a", "b"]), 2, {"Yb": 2}, np.array([0, 1])),
    )
    with h5py.File(path, "w") as h5:
        h5.create_dataset("band_gap", data=np.array([0.85, 0.9, 0.95]))
        h5.create_dataset("properties/band_gap_hse06", data=np.array([np.nan, np.nan, 1.1]))
        h5.create_dataset("num_atoms", data=np.array([3, 3, 3]))
        h5.create_dataset("ptr", data=np.array([0, 3, 6]))
        h5.create_dataset("z", data=np.array([70, 8, 8, 70, 8, 8, 39, 8, 8]))
        h5.create_dataset("x", data=np.tile(np.array([[0, 0, 0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]]), (3, 1)))
        h5.create_dataset("lattice", data=np.tile(atoms.cell.array, (3, 1, 1)))
        h5.create_dataset("pbc", data=np.ones((3, 3), dtype=bool))

    candidates = model.rank_unpaired_qmof_candidates(atoms, 0.9, path, limit=5)

    assert len(candidates) == 2
    assert all("Yb" in candidate["formula"] for candidate in candidates)
    assert all(candidate["row_index"] in {0, 1} for candidate in candidates)
    assert candidates[0]["target_descriptor_distance"] <= candidates[1]["target_descriptor_distance"]


def test_local_delta_calibration_requires_reviewed_compatible_groups():
    from scilink.agents.sim_agents.fidelity_prediction import calibrate_local_delta

    records = []
    for index, delta in enumerate([1.00, 1.02, 0.98, 1.01, 0.99]):
        records.append({
            "structure_id": f"ref-{index}",
            "structure_group": f"framework-{index}",
            "low_method": "PBE+U",
            "high_method": "HSE06+SOC",
            "observable": "band gap",
            "units": "eV",
            "geometry_protocol": "same relaxed geometry",
            "state_signature": "Yb(II); U=6 eV; FM; SOC",
            "value_low": "0.5",
            "value_high": str(0.5 + delta),
            "compatibility": "compatible",
            "same_geometry": "true",
            "user_verified": "true",
            "include_in_training": "true",
        })

    result = calibrate_local_delta(
        records, 0.7,
        low_method="PBE+U", high_method="HSE06+SOC",
        observable="band gap", units="eV",
        geometry_protocol="same relaxed geometry",
        state_signature="Yb(II); U=6 eV; FM; SOC",
    )

    assert result.status == "supported"
    assert result.estimate == pytest.approx(1.7)
    assert result.n_pairs == result.n_groups == 5
    assert result.grouped_cv_mae < result.low_only_baseline_mae

    records[0]["compatibility"] = "incompatible"
    with pytest.raises(ValueError, match="not marked method/structure compatible"):
        calibrate_local_delta(
            records, 0.7,
            low_method="PBE+U", high_method="HSE06+SOC",
            observable="band gap", units="eV",
            geometry_protocol="same relaxed geometry",
            state_signature="Yb(II); U=6 eV; FM; SOC",
        )


def test_local_calibration_can_correct_public_model_residuals():
    from scilink.agents.sim_agents.fidelity_prediction import calibrate_local_delta

    records = []
    for index, residual in enumerate([0.10, 0.11, 0.09, 0.10, 0.12]):
        records.append({
            "structure_id": f"ref-{index}", "structure_group": f"framework-{index}",
            "low_method": "PBE-D3(BJ)", "high_method": "HSE06",
            "observable": "band gap", "units": "eV",
            "geometry_protocol": "same relaxed geometry", "state_signature": "none",
            "value_low": "0.6", "value_high": str(1.5 + residual),
            "base_high_prediction": "1.5", "compatibility": "compatible",
            "same_geometry": "true", "user_verified": "true",
            "include_in_training": "true",
        })

    result = calibrate_local_delta(
        records, 0.7,
        low_method="PBE-D3(BJ)", high_method="HSE06",
        observable="band gap", units="eV",
        geometry_protocol="same relaxed geometry", state_signature="none",
        target_base_high_prediction=1.6,
    )

    assert result.status == "supported"
    assert result.calibration_basis == "public/model residual correction"
    assert result.estimate == pytest.approx(1.704)
    assert result.baseline_description == "uncorrected public/model prediction"


def test_skill_context_loads_only_selected_route_and_relevant_material_module():
    routine = load_high_fidelity_context_modules(
        "literature", context_text="silicon bulk band gap"
    )
    rare_earth = load_high_fidelity_context_modules(
        "reference_campaign", context_text="Yb-containing MOF"
    )
    hubbard_u = load_high_fidelity_context_modules(
        "literature", context_text="PBE+U correction for oxide"
    )
    magnetic = load_high_fidelity_context_modules(
        "reference_campaign", structure_elements={"Ni", "O"}
    )

    assert set(routine) == {"literature_curation"}
    assert set(rare_earth) == {"reference_campaign", "rare_earth_mof"}
    assert set(hubbard_u) == {"literature_curation", "correlated_magnetism"}
    assert set(magnetic) == {"reference_campaign", "correlated_magnetism"}


def test_rare_earth_campaign_plan_marks_sensitive_settings_for_literature():
    plan = build_reference_campaign_plan(
        material_context="Yb-containing MOF",
        low_method="PBE+U",
        high_method="HSE06+SOC",
        observable="band gap",
        units="eV",
        geometry_protocol="same relaxed geometry",
        reference_budget=7,
        specialist_modules=("reference_campaign", "rare_earth_mof"),
        literature_evidence="Paper DOI: 10.1234/example; Yb spin state not determined.",
        specialist_guidance={"rare_earth_mof": "Do not guess a Hubbard U."},
    )

    assert plan.count("| ") >= 9
    assert "leave values unresolved until sourced" in plan
    assert "U_definition" in plan
    assert "does not execute calculations" in plan
    assert "Paper DOI: 10.1234/example" in plan
    assert "Do not guess a Hubbard U." in plan


@pytest.mark.parametrize("budget", [5, 6, 8, 20])
def test_reference_campaign_plan_contains_exact_requested_budget(budget):
    plan = build_reference_campaign_plan(
        material_context="Yb-containing MOF",
        low_method="PBE+U", high_method="HSE06+SOC",
        observable="band gap", units="eV", geometry_protocol="same geometry",
        reference_budget=budget,
        specialist_modules=("reference_campaign", "rare_earth_mof"),
    )

    rows = [line for line in plan.splitlines() if line.startswith("| ")]
    assert len(rows) - 1 == budget
    assert "candidate structures are not fabricated" in " ".join(plan.lower().split())


def test_reference_campaign_plan_uses_ranked_public_candidates():
    plan = build_reference_campaign_plan(
        material_context="MOF analog transfer set",
        low_method="PBE-D3(BJ)", high_method="HSE06//PBE-D3(BJ)",
        observable="band gap", units="eV", geometry_protocol="same geometry",
        reference_budget=7,
        candidate_structures=(
            "QMOF row 12: Yb2O4C8 (PBE gap 0.7 eV)",
            "QMOF row 34: Yb2O4C10 (PBE gap 0.9 eV)",
        ),
    )

    assert "Ranked public candidates supplied: 2" in plan
    assert "QMOF row 12: Yb2O4C8" in plan
    assert "QMOF row 34: Yb2O4C10" in plan


def test_campaign_qmof_candidate_gate_is_narrow_and_lazy():
    from scilink.ui.components.fidelity_prediction import _campaign_qmof_low_gap

    supported = _campaign_qmof_low_gap(
        object(), "PBE-D3(BJ)", "HSE06//PBE-D3(BJ)", "band gap", "eV", "0.8"
    )
    unsupported_method = _campaign_qmof_low_gap(
        object(), "PBE+U", "HSE06+SOC", "band gap", "eV", "0.8"
    )
    unsupported_observable = _campaign_qmof_low_gap(
        object(), "PBE-D3(BJ)", "HSE06//PBE-D3(BJ)", "formation energy", "eV", "0.8"
    )

    assert supported == pytest.approx(0.8)
    assert unsupported_method is None
    assert unsupported_observable is None


def test_literature_search_query_requires_fidelity_pair_and_stays_bounded(monkeypatch):
    from scilink.agents.lit_agents.literature_agent import IncarLiteratureAgent

    agent = object.__new__(IncarLiteratureAgent)
    captured = {}
    monkeypatch.setattr(
        agent,
        "_run_literature_query",
        lambda query: captured.setdefault("query", query) or {"status": "success"},
    )
    result = agent.search_high_fidelity_pairs(
        "Yb-MOF", "PBE+U", "HSE06+SOC", "band gap", "eV",
        "same target geometry", "rare-earth specialist guidance",
    )

    assert result == captured["query"]
    assert "directly paired" in captured["query"]
    assert "at most 900 words" in captured["query"]
    assert "rare-earth specialist guidance" in captured["query"]
    assert "Return JSON only" in captured["query"]
    assert '"training_eligible":false' in captured["query"]


from scilink.agents.sim_agents.fidelity_prediction import (
    MIN_OPEN_SHELL_ANALOGS,
    QmofTrainingData,
    _local_features,
    _spin_features,
    assess_qmof_target,
    fit_qmof_delta_model,
)


def test_spin_features_encode_moment_and_open_shell_flag():
    assert _spin_features(None) == [0.0, 0.0]
    assert _spin_features(0.0) == [0.0, 0.0]
    assert _spin_features(-0.01) == [0.01, 0.0]
    assert _spin_features(-2.0) == [2.0, 1.0]
    with pytest.raises(ValueError, match="finite"):
        _spin_features(float("nan"))


def _mof(metal: str, n_metal: int, n_linker: int, a: float) -> Atoms:
    symbols = [metal] * n_metal + ["C"] * (2 * n_linker) + ["O"] * n_linker + ["H"] * n_linker
    rng = np.random.default_rng(len(symbols) + int(a * 10))
    return Atoms(symbols, scaled_positions=rng.random((len(symbols), 3)),
                 cell=[a, a * 1.1, a * 0.9], pbc=True)


@pytest.fixture(scope="module")
def synthetic_fit():
    """Zn closed-shell, Cu mixed spin, Co open-shell only below the analog threshold."""
    from ase.data import chemical_symbols

    rng = np.random.default_rng(0)
    rows, delta, groups, open_shell, elements, structures = [], [], [], [], [], []
    plan = ([("Zn", 0.0)] * 160 + [("Cu", 0.0)] * 120
            + [("Cu", 1.0)] * (MIN_OPEN_SHELL_ANALOGS + 30)
            + [("Co", 3.0)] * (MIN_OPEN_SHELL_ANALOGS - 10))
    for k, (metal, moment) in enumerate(plan):
        atoms = _mof(metal, 1 + k % 3, 2 + k % 11, 9.0 + (k % 7))
        pbe = 1.0 + (k % 13) * 0.2
        feat, group, _ = _structure_features(atoms.numbers, atoms.cell.array, pbe)
        spin = _spin_features(moment)
        rows.append(feat + spin + _local_features(atoms))
        groups.append(group)
        open_shell.append(bool(spin[1]))
        elements.append(frozenset(chemical_symbols[z] for z in set(atoms.numbers)))
        delta.append(1.2 + 0.4 * spin[1] + 0.05 * rng.standard_normal())
        structures.append((atoms, pbe, moment))
    data = QmofTrainingData(
        x=np.asarray(rows), delta=np.asarray(delta), groups=np.asarray(groups),
        open_shell=np.asarray(open_shell), elements=tuple(elements),
        row_index=np.arange(len(rows)), pbe=np.zeros(len(rows)), hse=np.zeros(len(rows)),
    )
    return fit_qmof_delta_model(data), structures


def test_open_and_closed_shell_targets_get_separate_intervals(synthetic_fit):
    fitted, structures = synthetic_fit
    closed_atoms, closed_pbe, _ = structures[0]
    cu_open = next(s for s in structures if s[2] == 1.0)

    closed = assess_qmof_target(fitted, closed_atoms, closed_pbe, 0.0)
    opened = assess_qmof_target(fitted, cu_open[0], cu_open[1], cu_open[2])

    assert fitted.radius_open_ev is not None and fitted.radius_closed_ev is not None
    assert closed.interval_basis.startswith("closed-shell training residuals")
    assert opened.interval_basis.startswith("open-shell training residuals")
    assert opened.target_open_shell is True
    assert opened.open_shell_analog_counts["Cu"] >= MIN_OPEN_SHELL_ANALOGS


def test_open_shell_target_without_same_metal_analogs_is_withheld(synthetic_fit):
    fitted, structures = synthetic_fit
    co_atoms, co_pbe, co_moment = next(s for s in structures if s[2] == 3.0)

    result = assess_qmof_target(fitted, co_atoms, co_pbe, co_moment)

    assert result.status == "insufficient_open_shell_analogs"
    assert result.estimate_ev is None
    assert result.open_shell_analog_counts == {"Co": MIN_OPEN_SHELL_ANALOGS - 10}
    assert any("fewer than" in w for w in result.warnings)


def test_unknown_spin_uses_widest_interval_and_warns(synthetic_fit):
    fitted, structures = synthetic_fit
    atoms, pbe, _ = structures[0]

    result = assess_qmof_target(fitted, atoms, pbe, None)

    if result.interval90_ev is not None:
        half_width = (result.interval90_ev[1] - result.interval90_ev[0]) / 2
        target_metals = {s for s in atoms.get_chemical_symbols()} & set(fitted.metal_radius_ev)
        assert half_width == pytest.approx(max(
            [fitted.radius_open_ev, fitted.radius_closed_ev, fitted.radius_all_ev]
            + [fitted.metal_radius_ev[m] for m in target_metals]
        ))
    assert result.target_open_shell is None
    assert any("No net magnetic moment" in w for w in result.warnings)


def test_f_in_core_lanthanide_target_carries_qmof_potential_warning(synthetic_fit):
    fitted, _ = synthetic_fit
    atoms = _mof("Yb", 2, 6, 11.0)

    result = assess_qmof_target(fitted, atoms, 3.0, 0.0)

    assert any("Yb_3 PAW potential" in w for w in result.warnings)


def test_local_features_describe_metal_coordination():
    atoms = Atoms("ZnO4", positions=[[0, 0, 0], [1.95, 0, 0], [-1.95, 0, 0], [0, 1.95, 0], [0, -1.95, 0]],
                  cell=[12, 12, 12], pbc=True)

    cn_mean, cn_min, d_o, d_n, n_share = _local_features(atoms)

    assert cn_mean == cn_min == 4
    assert d_o == pytest.approx(1.95)
    assert d_n == 0 and n_share == 0
    assert _local_features(Atoms("C2", positions=[[0, 0, 0], [1.4, 0, 0]], cell=[9, 9, 9], pbc=True)) == [0.0] * 5


def test_metal_with_larger_errors_widens_its_targets_interval(synthetic_fit):
    fitted, structures = synthetic_fit
    zn_atoms, zn_pbe, _ = structures[0]

    result = assess_qmof_target(fitted, zn_atoms, zn_pbe, 0.0)

    assert set(fitted.metal_radius_ev) >= {"Zn", "Cu"}
    assert "Co" not in fitted.metal_radius_ev  # fewer than 30 training rows
    half_width = (result.interval90_ev[1] - result.interval90_ev[0]) / 2
    assert half_width == pytest.approx(max(fitted.radius_closed_ev, fitted.metal_radius_ev["Zn"]))


def test_blind_test_hides_the_match_and_its_composition_group(synthetic_fit, monkeypatch):
    import scilink.agents.sim_agents.fidelity_prediction as model

    _, structures = synthetic_fit
    atoms, pbe, moment = structures[0]
    rows, groups, open_shell, elements = [], [], [], []
    from ase.data import chemical_symbols
    for a, gap, m in structures:
        feat, group, _ = _structure_features(a.numbers, a.cell.array, gap)
        spin = _spin_features(m)
        rows.append(feat + spin + _local_features(a)); groups.append(group)
        open_shell.append(bool(spin[1])); elements.append(frozenset(chemical_symbols[z] for z in set(a.numbers)))
    n = len(rows)
    gaps = np.array([gap for _, gap, _ in structures])
    delta = 0.8 + 0.4 * gaps + 0.02 * np.random.default_rng(5).standard_normal(n)
    data = QmofTrainingData(x=np.asarray(rows), delta=delta, groups=np.asarray(groups),
                            open_shell=np.asarray(open_shell), elements=tuple(elements),
                            row_index=np.arange(n), pbe=np.zeros(n), hse=np.zeros(n))
    seen = {}
    real_fit = model.fit_qmof_delta_model

    def spy(d, train_mask=None):
        seen["mask"] = np.asarray(train_mask)
        return real_fit(d, train_mask=train_mask)

    monkeypatch.setattr(model, "_validate_qmof_file", lambda _: None)
    monkeypatch.setattr(model, "file_sha256", lambda _: "sha")
    monkeypatch.setattr(model, "load_qmof_training_data", lambda _: data)
    monkeypatch.setattr(model, "_dataset_pair_coverage", lambda _: (0, {}))
    monkeypatch.setattr(model, "fit_qmof_delta_model", spy)
    monkeypatch.setattr(model, "_find_exact_qmof_matches",
                        lambda *_: [{"row": 0, "pbe_ev": pbe, "hse_ev": pbe + 1.3}])

    lookup = model.predict_qmof_hse_band_gap(atoms, pbe, "q.h5", moment)
    blind = model.predict_qmof_hse_band_gap(atoms, pbe, "q.h5", moment, blind_test=True)

    assert lookup.status == "exact_reference"
    assert blind.status != "exact_reference" and blind.estimate_ev is not None
    assert blind.blind_reference_ev == pytest.approx(pbe + 1.3)
    same_group = data.groups == data.groups[0]
    assert not seen["mask"][same_group].any() and seen["mask"][~same_group].all()
    assert blind.blind_excluded_rows == int(same_group.sum())
