"""Chat registration, cost boundaries and scientific guards without live APIs."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from ase import Atoms
from ase.io import write

from scilink.agents.sim_agents import fidelity_prediction as fp
from scilink.agents.sim_agents.fidelity_tools import FidelityChatWorkflow, fidelity_capabilities
from scilink.agents.sim_agents.simulation_orchestrator_tools import SimulationOrchestratorTools
from scilink.utils.path_fence import PathFence, bound


@pytest.fixture
def tools(tmp_path):
    orch = SimpleNamespace(base_dir=tmp_path, path_fence=None, futurehouse_api_key=None)
    return SimulationOrchestratorTools(orch)


def test_tools_registered_and_inventory_exposes_fidelity_without_runtime_or_llm(tools, monkeypatch):
    from scilink.utils.available_software import AvailableSoftware

    class Software:
        def list_available(self, domain=None):
            return []

        def domains(self):
            return []

    monkeypatch.setattr(AvailableSoftware, "auto", lambda: Software())
    expected = set(fidelity_capabilities()["tools"])
    assert expected <= tools.functions_map.keys()
    schemas = {item["function"]["name"]: item["function"] for item in tools.openai_schemas}
    assert expected <= schemas.keys()
    inventory = json.loads(tools.execute_tool("list_available_software"))
    assert set(inventory["high_fidelity_prediction"]["tools"]) == expected
    assert inventory["installed_by_domain"] == {}
    assert schemas["predict_high_fidelity"]["parameters"]["properties"]["allow_download"]["type"] == "boolean"


@pytest.fixture
def structure(tmp_path):
    path = tmp_path / "target.cif"
    write(path, Atoms("Si2", scaled_positions=[[0, 0, 0], [.25, .25, .25]], cell=[5.4] * 3, pbc=True))
    return path


def public_args(structure, **changes):
    return dict(structure_path=str(structure), low_value=.7, low_method="PBE-D3(BJ)",
                high_method="HSE06//PBE-D3(BJ)", geometry_confirmed=True, **changes)


def test_incompatible_public_request_never_downloads_or_fits(tools, structure, monkeypatch):
    monkeypatch.setattr(fp, "ensure_qmof_dataset", lambda **_: pytest.fail("No dataset work for incompatible protocols"))
    result = json.loads(tools.execute_tool("predict_high_fidelity", **public_args(structure, uses_u=True)))
    assert result["status"] == "error"
    assert "Unsupported public method pair" in result["message"]


def test_public_prediction_reuses_result_and_invalidates_after_structure_changes(tools, structure, tmp_path, monkeypatch):
    dataset = tmp_path / "qmof.hdf5"
    dataset.write_bytes(b"test dataset")
    calls = []

    @dataclass
    class Result:
        status: str = "supported"
        estimate_ev: float = 1.2

    def predict(*args):
        calls.append(args)
        return Result()

    monkeypatch.setattr(fp, "predict_qmof_hse_band_gap", predict)
    args = public_args(structure, database_path=str(dataset))
    first = json.loads(tools.execute_tool("predict_high_fidelity", **args))
    repeated = json.loads(tools.execute_tool("predict_high_fidelity", **args))
    assert first["cached"] is False and repeated["cached"] is True
    assert len(calls) == 1 and Path(first["report_path"]).exists()
    structure.write_text(structure.read_text() + "\n# changed geometry input\n")
    assert json.loads(tools.execute_tool("predict_high_fidelity", **args))["cached"] is False
    assert len(calls) == 2


def test_missing_dataset_requires_explicit_download(tools, structure, tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "qmof_cache_path", lambda *_: tmp_path / "missing.hdf5")
    monkeypatch.setattr(fp, "ensure_qmof_dataset", lambda **_: pytest.fail("Unapproved download"))
    result = json.loads(tools.execute_tool("predict_high_fidelity", **public_args(structure)))
    assert result["status"] == "error"
    assert "allow_download=true" in result["message"]


def test_plan_loads_rare_earth_guidance_and_saves_compact_artifact(tools):
    args = dict(material_context="Yb-containing MOF", low_method="PBE+U",
                high_method="HSE06+SOC", observable="band gap", units="eV",
                geometry_protocol="same geometry", reference_budget=8)
    result = json.loads(tools.execute_tool("plan_fidelity_references", **args))
    assert result["status"] == "ok"
    assert "rare_earth_mof" in result["guidance_modules"]
    report = Path(result["report_path"]).read_text()
    assert "U_definition" in report
    assert len([line for line in report.splitlines() if line.startswith("| ")]) - 1 == 8
    assert json.loads(tools.execute_tool("plan_fidelity_references", **args))["cached"] is True


def test_candidate_manifest_flows_into_plan_only_for_matching_target_and_methods(tools, structure, tmp_path, monkeypatch):
    dataset = tmp_path / "qmof.hdf5"
    dataset.write_bytes(b"test dataset")
    atoms = Atoms("Si2", scaled_positions=[[0, 0, 0], [.25, .25, .25]], cell=[5.4] * 3, pbc=True)
    monkeypatch.setattr(fp, "rank_unpaired_qmof_candidates", lambda *args, **kwargs: [{
        "row_index": 17, "formula": "Si2", "pbe_band_gap_ev": .75,
        "target_descriptor_distance": .2, "atoms": atoms,
    }])
    ranked = json.loads(tools.execute_tool("rank_fidelity_candidates", **public_args(structure, database_path=str(dataset))))
    assert Path(ranked["candidates"][0]["structure_path"]).is_file()
    args = dict(material_context="MOF transfer assessment", low_method="PBE-D3(BJ)",
                high_method="HSE06//PBE-D3(BJ)", observable="band gap", units="eV",
                geometry_protocol="same geometry", structure_path=str(structure),
                candidate_pool=ranked["manifest_path"])
    planned = json.loads(tools.execute_tool("plan_fidelity_references", **args))
    assert planned["ranked_candidate_count"] == 1
    assert "QMOF row 17" in Path(planned["report_path"]).read_text()
    args["low_method"] = "PBE+U"
    refused = json.loads(tools.execute_tool("plan_fidelity_references", **args))
    assert refused["status"] == "error" and "must match" in refused["message"]


def test_literature_query_is_cached_and_missing_key_is_retryable(tools, monkeypatch):
    from scilink.agents.lit_agents import literature_agent

    monkeypatch.delenv("FUTUREHOUSE_API_KEY", raising=False)
    monkeypatch.delenv("EDISON_PLATFORM_API_KEY", raising=False)
    args = dict(material_context="Yb-MOF", low_method="PBE+U", high_method="HSE06+SOC",
                observable="band gap", units="eV", geometry_protocol="same geometry")
    assert json.loads(tools.execute_tool("search_fidelity_literature", **args))["status"] == "error"
    calls = []

    class Literature:
        def __init__(self, **kwargs):
            assert kwargs["api_key"] == "dummy-secret-not-in-result"

        def search_high_fidelity_pairs(self, **kwargs):
            calls.append(kwargs)
            return {"status": "success", "response": "Verified source details " * 400}

    monkeypatch.setattr(literature_agent, "IncarLiteratureAgent", Literature)
    tools.orch.futurehouse_api_key = "dummy-secret-not-in-result"
    result = tools.execute_tool("search_fidelity_literature", **args)
    data = json.loads(result)
    assert "dummy-secret" not in result
    assert data["training_eligible"] is False and len(data["response"].split()) <= 900
    assert data["truncated"] is True
    assert json.loads(tools.execute_tool("search_fidelity_literature", **args))["cached"] is True
    assert len(calls) == 1


def test_calibration_reads_reviewed_pairs_and_rejects_unapproved_rows(tools, tmp_path):
    args = dict(target_low_value=.7, low_method="PBE", high_method="HSE06", observable="band gap",
                units="eV", geometry_protocol="same geometry", state_signature="none")
    rows = []
    for i in range(5):
        rows.append({**{k: v for k, v in args.items() if k != "target_low_value"},
                     "structure_id": f"s{i}", "structure_group": f"g{i}",
                     "value_low": .5, "value_high": 1.5 + .01 * i,
                     "compatibility": "compatible", "same_geometry": True,
                     "user_verified": True, "include_in_training": True})
    path = tmp_path / "pairs.csv"

    def save():
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    save()
    result = json.loads(tools.execute_tool("calibrate_high_fidelity", file_path=str(path), **args))
    assert result["status"] == "supported" and result["estimate"] == pytest.approx(1.72)
    rows[0]["user_verified"] = False
    save()
    rejected = json.loads(tools.execute_tool("calibrate_high_fidelity", file_path=str(path), **args))
    assert rejected["status"] == "error" and "user verified" in rejected["message"]


def test_workspace_fence_covers_inputs_and_artifacts(tools, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tools.orch.base_dir = workspace
    tools.orch.path_fence = PathFence([workspace])
    result = json.loads(tools.execute_tool("calibrate_high_fidelity", file_path=str(tmp_path / "outside.csv")))
    assert result["status"] == "error" and "outside this workspace" in result["message"]
    workflow = FidelityChatWorkflow(tools.orch)
    with bound(tools.orch.path_fence), pytest.raises(PermissionError):
        workflow._artifact("../../..", "escaped.json")


def test_public_prediction_forwards_net_magmom_and_keys_cache_on_it(tools, structure, tmp_path, monkeypatch):
    dataset = tmp_path / "qmof.hdf5"
    dataset.write_bytes(b"test dataset")
    calls = []

    @dataclass
    class Result:
        status: str = "supported"
        estimate_ev: float = 1.2

    def predict(*args):
        calls.append(args)
        return Result()

    monkeypatch.setattr(fp, "predict_qmof_hse_band_gap", predict)
    closed = json.loads(tools.execute_tool(
        "predict_high_fidelity", **public_args(structure, database_path=str(dataset), net_magmom=0.0)))
    opened = json.loads(tools.execute_tool(
        "predict_high_fidelity", **public_args(structure, database_path=str(dataset), net_magmom=2.0)))
    assert closed["cached"] is False and opened["cached"] is False
    assert [args[3] for args in calls] == [0.0, 2.0]


def test_lanthanide_proposal_and_batch_tools_write_files(tools, tmp_path, monkeypatch):
    import test_fidelity_campaign as tc
    from scilink.agents.sim_agents import fidelity_campaign as fc

    monkeypatch.setattr(fc, "_validate_qmof_file", lambda _: None)
    rows = [(tc._mof("Yb", n_linker=3 + k, a=9 + k), 2.0 + 0.2 * k, 3.4 + 0.2 * k, 0.0) for k in range(9)]
    dataset = tmp_path / "qmof.hdf5"
    tc._write_h5(dataset, rows)
    target = tmp_path / "yb_target.cif"
    write(str(target), tc._mof("Yb", n_linker=6, a=11), format="cif")

    proposal = json.loads(tools.execute_tool(
        "propose_lanthanide_references", structure_path=str(target), low_method="PBE+U+SOC",
        high_method="HSE06+SOC", reference_budget=9, n_held_out=2, database_path=str(dataset)))
    assert proposal["status"] == "ok" and proposal["lanthanide"] == "Yb"
    assert [s["role"] for s in proposal["slots"]].count("held_out") == 2
    assert Path(proposal["results_template_path"]).exists()
    assert len(list(Path(proposal["proposal_dir"], "structures").glob("*.vasp"))) == len(proposal["slots"])

    pairs = tmp_path / "pairs.csv"
    with pairs.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tc._pairs([1])[0]))
        writer.writeheader()
        writer.writerows(tc._pairs([2.0, 2.3, 2.6, 2.9, 3.2, 3.5]))
    targets = tmp_path / "targets.csv"
    targets.write_text("structure_id,value_low\nnew_mof,2.7\n")
    batch = json.loads(tools.execute_tool(
        "predict_calibrated_batch", file_path=str(pairs), targets_path=str(targets), **tc.META))
    assert batch["predictions"][0]["status"] == "predicted"
