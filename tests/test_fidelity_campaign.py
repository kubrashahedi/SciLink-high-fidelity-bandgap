"""Per-lanthanide reference proposals and calibrated batch prediction."""
import csv

import h5py
import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from scilink.agents.sim_agents import fidelity_campaign as fc


def _mof(ln: str, extra: tuple = (), n_linker: int = 4, a: float = 10.0) -> Atoms:
    symbols = [ln, ln] + ["C"] * (2 * n_linker) + ["O"] * (2 * n_linker) + ["H"] * n_linker + list(extra)
    rng = np.random.default_rng(len(symbols) * 7 + int(a * 10) + n_linker)
    return Atoms(symbols, scaled_positions=rng.random((len(symbols), 3)),
                 cell=[a, a * 1.05, a * 0.95], pbc=True)


def _write_h5(path, rows, synthesized=None):
    """rows: (atoms, pbe, hse, magmom)"""
    numbers = np.concatenate([a.numbers for a, *_ in rows])
    frac = np.concatenate([a.get_scaled_positions() for a, *_ in rows])
    counts = np.array([len(a) for a, *_ in rows])
    with h5py.File(path, "w") as h5:
        h5.create_dataset("band_gap", data=np.array([r[1] for r in rows], float))
        h5.create_dataset("properties/band_gap_hse06", data=np.array([r[2] for r in rows], float))
        h5.create_dataset("properties/net_magmom", data=np.array([r[3] for r in rows], float))
        h5.create_dataset("num_atoms", data=counts)
        h5.create_dataset("ptr", data=np.concatenate([[0], np.cumsum(counts)[:-1]]))
        h5.create_dataset("z", data=numbers)
        h5.create_dataset("x", data=frac)
        h5.create_dataset("lattice", data=np.array([a.cell.array for a, *_ in rows]))
        h5.create_dataset("pbc", data=np.ones((len(rows), 3), bool))
        if synthesized is not None:
            h5.create_dataset("properties/synthesized", data=np.asarray(synthesized, float))


@pytest.fixture
def qmof(tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "_validate_qmof_file", lambda _: None)
    rows = []
    for k in range(8):  # real Yb MOFs with distinct linkers (distinct groups)
        rows.append((_mof("Yb", n_linker=3 + k, a=9 + k), 2.0 + 0.2 * k, 3.4 + 0.2 * k, 0.0))
    rows += [
        (_mof("Er", n_linker=20, a=14), 2.5, 3.9, 0.0),    # 8: substitution source
        (_mof("Tm", n_linker=20, a=14), 2.5, 3.9, 0.0),    # 9: same after swap; Tm is closer to Yb
        (_mof("Eu", n_linker=21, a=14), 2.5, 3.9, 0.0),    # 10: mixed-valence source, excluded
        (_mof("Yb", ("Br",), n_linker=22), 2.5, 3.9, 0.0),    # 11: element outside target chemistry
        (_mof("Yb", n_linker=23), 2.5, 3.9, 1.0),          # 12: open-shell in QMOF
        (_mof("Yb", n_linker=24), 2.5, float("nan"), 0.0),  # 13: PBE only, still a real candidate
    ]
    path = tmp_path / "qmof.hdf5"
    _write_h5(path, rows)
    return path


def test_target_lanthanide_requires_exactly_one():
    assert fc.target_lanthanide(_mof("Yb")) == "Yb"
    with pytest.raises(ValueError, match="no lanthanide"):
        fc.target_lanthanide(Atoms("ZnO", positions=[[0, 0, 0], [2, 0, 0]], cell=[5, 5, 5], pbc=True))
    two = _mof("Yb") + Atoms("Er", positions=[[1, 1, 1]])
    with pytest.raises(ValueError, match="one lanthanide at a time"):
        fc.target_lanthanide(two)


def test_literature_note_flags_large_hse06_errors_and_names_4f_only_where_published():
    yb = fc.lanthanide_literature_note("Yb")
    assert "4.9–5.05 eV" in yb and "3.24 eV" in yb and "1.73 eV below" in yb
    assert "empty 4f states inside the gap" in yb
    lu = fc.lanthanide_literature_note("Lu")  # 4f14: large error, but not a 4f-in-gap case
    assert "below the measured gap" in lu and "4f states" not in lu
    assert "check the high-fidelity method" not in fc.lanthanide_literature_note("Gd")
    assert "no measured band gap" in fc.lanthanide_literature_note("Pm")


def test_pool_keeps_valid_sources_and_drops_unsafe_ones(qmof):
    pool = fc.build_lanthanide_candidate_pool(_mof("Yb", n_linker=6), qmof)
    rows = {c.qmof_row: c for c in pool}

    assert {0, 1, 2, 3, 4, 5, 6, 7, 13} <= set(rows)
    assert rows[13].qmof_hse06_ev is None and rows[13].source == "qmof_same_lanthanide"
    substituted = [c for c in pool if c.source == "qmof_substituted"]
    assert len(substituted) == 1 and substituted[0].substituted_from == "Tm"
    assert substituted[0].needs_relaxation
    assert set(substituted[0].atoms.get_chemical_symbols()) == {"Yb", "C", "O", "H"}
    assert not {10, 11, 12} & set(rows)

    widened = fc.build_lanthanide_candidate_pool(_mof("Yb", n_linker=6), qmof, extra_elements={"N", "Br"})
    assert 11 in {c.qmof_row for c in widened}


def test_selection_roles_budget_and_real_first(qmof):
    target = _mof("Yb", n_linker=6, a=11)
    pool = fc.build_lanthanide_candidate_pool(target, qmof)
    proposal = fc.select_reference_structures(target, pool, budget=9, n_held_out=2)

    roles = [s.role for s in proposal.slots]
    assert roles.count("validation_target") == 1
    assert roles.count("held_out") == 2 and roles.count("calibration") == 6
    picked = [s.candidate for s in proposal.slots if s.role in ("calibration", "held_out")]
    assert all(c.source == "qmof_same_lanthanide" for c in picked)  # 9 real groups suffice
    assert len({c.group for c in picked}) == len(picked)
    with pytest.raises(ValueError, match="at least 5"):
        fc.select_reference_structures(target, pool, budget=7, n_held_out=3)


def test_anchor_must_be_the_lanthanide_oxide(qmof):
    target = _mof("Yb", n_linker=6)
    pool = fc.build_lanthanide_candidate_pool(target, qmof)
    oxide = Atoms("Yb2O3", scaled_positions=np.random.default_rng(1).random((5, 3)), cell=[6, 6, 6], pbc=True)
    proposal = fc.select_reference_structures(target, pool, budget=10, n_held_out=2, anchor=oxide)
    assert proposal.by_role("protocol_anchor")[0].candidate.candidate_id == "Yb2O3_anchor"
    with pytest.raises(ValueError, match="must be Yb2O3"):
        fc.select_reference_structures(target, pool, budget=10, n_held_out=2, anchor=_mof("Yb"))


def test_written_proposal_has_poscars_and_training_flags(qmof, tmp_path):
    target = _mof("Yb", n_linker=6)
    proposal = fc.select_reference_structures(
        target, fc.build_lanthanide_candidate_pool(target, qmof), budget=9, n_held_out=2)
    paths = fc.write_reference_proposal(proposal, tmp_path / "out", low_method="PBE+U+SOC",
                                        high_method="HSE06+SOC", state_signature="Yb3+ 4f13")
    rows = list(csv.DictReader(paths["template"].open()))
    assert len(rows) == len(proposal.slots)
    assert {r["role"] for r in rows if r["include_in_training"] == "true"} == {"calibration"}
    for row in csv.DictReader(paths["manifest"].open()):
        atoms = read(tmp_path / "out" / row["poscar"], format="vasp")
        assert len(atoms) == int(row["atoms"])
    assert fc.proposal_zip_bytes(proposal, low_method="a", high_method="b")[:2] == b"PK"


META = dict(low_method="PBE+U+SOC", high_method="HSE06+SOC", observable="band gap", units="eV",
            geometry_protocol="same geometry", state_signature="Yb3+ 4f13")


def _pairs(lows, delta=1.2):
    rng = np.random.default_rng(3)
    return [dict(structure_id=f"s{i}", structure_group=f"g{i}", **META, value_low=str(low),
                 value_high=str(low + delta + 0.03 * rng.standard_normal()), base_high_prediction="",
                 compatibility="compatible", same_geometry="true", user_verified="true",
                 include_in_training="true") for i, low in enumerate(lows)]


def test_batch_prediction_applies_calibration_only_in_range_and_state():
    records = _pairs([2.0, 2.3, 2.6, 2.9, 3.2, 3.5])
    records.append(dict(records[0], structure_id="held", include_in_training="false"))
    targets = [dict(structure_id="a", value_low="2.8"),
               dict(structure_id="far", value_low="5.0"),
               dict(structure_id="other_state", value_low="2.5", state_signature="Yb2+ 4f14"),
               dict(structure_id="bad", value_low="n/a")]

    calibration, results = fc.predict_batch_with_local_calibration(records, targets, **META)

    by = {r.structure_id: r for r in results}
    assert calibration.status == "supported"
    assert by["a"].status == "predicted"
    assert by["a"].estimate == pytest.approx(2.8 + calibration.mean_delta)
    assert by["a"].interval90[0] < by["a"].estimate < by["a"].interval90[1]
    assert by["far"].status == "outside_calibrated_range"
    assert by["other_state"].status == "state_mismatch"
    assert by["bad"].status == "invalid"


class _Upload:
    def __init__(self, name, data):
        self.name, self._data = name, data

    def getvalue(self):
        return self._data


class _FakeStreamlit:
    """Records what the UI renders; every button is pressed."""

    def __init__(self):
        from contextlib import nullcontext
        self._null = nullcontext
        self.session_state, self.shown, self.downloads, self.errors = {}, [], [], []

    def columns(self, n):
        return [self._null() for _ in range(n if isinstance(n, int) else len(n))]

    def spinner(self, *_):
        return self._null()

    def number_input(self, label, value=None, **_):
        return value

    def text_input(self, label, value="", **_):
        return value

    def checkbox(self, label, value=False, **_):
        return value

    def file_uploader(self, *_, **__):
        return None

    def button(self, *_, **__):
        return True

    def dataframe(self, rows, **_):
        self.shown.append(rows)

    def download_button(self, label, data=None, **_):
        self.downloads.append((label, data))

    def error(self, message):
        self.errors.append(message)

    def __getattr__(self, name):  # divider, subheader, caption, info, warning, write, markdown
        return lambda *a, **k: None


def test_ui_proposal_step_renders_table_and_zip(qmof, tmp_path, monkeypatch):
    import scilink.ui.components.fidelity_prediction as ui
    from scilink.agents.sim_agents import fidelity_prediction as fp
    from ase.io import write

    fake = _FakeStreamlit()
    monkeypatch.setattr(ui, "st", fake)
    monkeypatch.setattr(fp, "ensure_qmof_dataset", lambda *a, **k: qmof)
    cif = tmp_path / "my_target.cif"
    write(cif, _mof("Yb", n_linker=6, a=11), format="cif")

    ui._render_lanthanide_proposal(
        _Upload("my_target.cif", cif.read_bytes()), low_method="PBE+U+SOC", high_method="HSE06+SOC",
        observable="band gap", units="eV", geometry="same geometry", state_signature="Yb3+ 4f13", budget=9)

    assert not fake.errors, fake.errors
    table = fake.shown[-1]
    assert table[0]["structure"] == "my_target" and table[0]["role"] == "validation_target"
    assert sum(r["role"] == "held_out" for r in table) == 3
    assert fake.downloads[-1][1][:2] == b"PK"


def test_ui_batch_step_reports_predictions(monkeypatch):
    import scilink.ui.components.fidelity_prediction as ui

    fake = _FakeStreamlit()
    monkeypatch.setattr(ui, "st", fake)
    monkeypatch.setattr(fake, "file_uploader", lambda *a, **k: _Upload(
        "t.csv", b"structure_id,value_low\na,2.8\nfar,5.0\n"))
    import io
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(_pairs([1])[0]))
    writer.writeheader()
    writer.writerows(_pairs([2.0, 2.3, 2.6, 2.9, 3.2, 3.5]))

    ui._render_batch_prediction(_Upload("pairs.csv", buf.getvalue().encode()), **META)

    assert not fake.errors, fake.errors
    rows = fake.shown[-1]
    assert [r["status"] for r in rows] == ["predicted", "outside_calibrated_range"]


def test_calibration_warns_that_few_groups_cannot_support_a_90_percent_interval():
    from scilink.agents.sim_agents.fidelity_prediction import calibrate_local_delta

    few = calibrate_local_delta(_pairs([2.0, 2.3, 2.6, 2.9, 3.2, 3.5]), 2.8, **META)
    many = calibrate_local_delta(_pairs([2.0 + 0.15 * k for k in range(10)]), 2.8, **META)

    assert any("needs at least 9 groups" in w for w in few.warnings)
    assert not any("needs at least 9 groups" in w for w in many.warnings)


def test_ui_proposal_step_explains_a_two_lanthanide_refusal(tmp_path, monkeypatch):
    import scilink.ui.components.fidelity_prediction as ui
    from ase.io import write

    fake = _FakeStreamlit()
    warnings = []
    monkeypatch.setattr(ui, "st", fake)
    monkeypatch.setattr(fake, "warning", warnings.append, raising=False)
    mixed = _mof("Yb", n_linker=6)
    mixed.numbers[0] = 68  # one Yb -> Er
    cif = tmp_path / "mixed.cif"
    write(cif, mixed, format="cif")

    ui._render_lanthanide_proposal(
        _Upload("mixed.cif", cif.read_bytes()), low_method="a", high_method="b",
        observable="band gap", units="eV", geometry="g", state_signature="s", budget=9)

    assert warnings and "one lanthanide at a time" in warnings[0]
    assert not fake.shown


def test_pool_drops_hypothetical_structures(tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "_validate_qmof_file", lambda _: None)
    rows = [(_mof("Yb", n_linker=3 + k, a=9 + k), 2.0, 3.4, 0.0) for k in range(3)]
    path = tmp_path / "q.h5"
    _write_h5(path, rows, synthesized=[1, 0, 1])

    pool = fc.build_lanthanide_candidate_pool(_mof("Yb", n_linker=6), path)

    assert sorted(c.qmof_row for c in pool) == [0, 2]
