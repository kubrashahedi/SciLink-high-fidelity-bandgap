"""On-request chat adapters for the same fidelity functions used by Streamlit.

Registration and capability discovery perform no retrieval or model fitting.
Results are cached within this specialist session; full artifacts stay on disk.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from ...utils import path_fence

LOW_METHOD = "PBE-D3(BJ)"
HIGH_METHOD = "HSE06//PBE-D3(BJ)"


def fidelity_capabilities() -> dict:
    return {
        "ui": "Simulations → High-Fidelity Prediction",
        "tools": ["predict_high_fidelity", "rank_fidelity_candidates",
                  "search_fidelity_literature", "plan_fidelity_references",
                  "propose_lanthanide_references", "calibrate_high_fidelity",
                  "predict_calibrated_batch"],
        "public_adapter": {"dataset": "QMOF v18", "observable": "band gap",
                           "units": "eV", "low_method": LOW_METHOD,
                           "high_method": HIGH_METHOD, "supports_added_U_or_SOC": False},
        "literature": "On request; at most 4 primary studies/900 words; session cached; user verifies pairs.",
        "reference_proposal": "Per lanthanide: target + real QMOF MOFs of that lanthanide (+ isovalent swaps if needed) + optional Ln2O3 anchor; POSCARs, no job submission.",
        "calibration": "5–20 reviewed compatible pairs, >=5 independent groups; grouped validation; empirical uncertainty; batch prediction within the calibrated range.",
        "execution": "Prediction, evidence curation and reference planning; no simulation runtime or HPC required; no job submission.",
    }


class FidelityChatWorkflow:
    def __init__(self, orch):
        self.orch = orch
        self.cache = {}

    def _path(self, value: str) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path(self.orch.base_dir) / path
        return path_fence.held(path.resolve())

    def _artifact(self, key: str, name: str) -> Path:
        path = self._path(str(Path(self.orch.base_dir).resolve() / "fidelity" / key / name))
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _key(self, action: str, **values) -> str:
        return hashlib.sha256(json.dumps({"action": action, **values}, sort_keys=True).encode()).hexdigest()[:24]

    def _result(self, key: str, produce) -> str:
        reused = key in self.cache
        if not reused:
            value = produce()
            # Failed remote queries must remain retryable.
            if value.get("status") != "error":
                self.cache[key] = value
        else:
            value = self.cache[key]
        return json.dumps({**value, "cached": reused}, allow_nan=False)

    def _structure(self, value):
        from ase.io import read

        path = self._path(value)
        formats = {".cif": "cif", ".xyz": "xyz", ".extxyz": "extxyz",
                   ".poscar": "vasp", ".contcar": "vasp", ".vasp": "vasp"}
        fmt = formats.get(path.suffix.lower())
        if path.name.upper() in {"POSCAR", "CONTCAR"}:
            fmt = "vasp"
        atoms = read(str(path), format=fmt)
        if not len(atoms) or not all(atoms.pbc) or not math.isfinite(atoms.get_volume()) or atoms.get_volume() <= 0:
            raise ValueError("A nonempty 3D periodic structure with a valid unit cell is required.")
        return path, atoms

    def _dataset(self, database_path, allow_download):
        from .fidelity_prediction import qmof_cache_path, ensure_qmof_dataset

        if database_path:
            return self._path(database_path)
        fence = path_fence.current()
        cache_root = None
        if fence and not fence.allows(qmof_cache_path()):
            cache_root = self._path(str(Path(self.orch.base_dir).resolve() / "fidelity_cache"))
        path = qmof_cache_path(cache_root)
        if not path.exists() and not allow_download:
            raise ValueError("QMOF is not cached. Ask whether to download it, then use allow_download=true, or supply database_path.")
        return path_fence.held(ensure_qmof_dataset(cache_root=cache_root))

    def _public_request(self, structure_path, low_value, low_method, high_method,
                        geometry_confirmed, uses_u, uses_soc):
        if low_method != LOW_METHOD or high_method != HIGH_METHOD or uses_u or uses_soc:
            raise ValueError("Unsupported public method pair or added U/SOC. Use literature curation or a reference campaign; do not reuse QMOF labels.")
        if geometry_confirmed is not True:
            raise ValueError("Confirm the uploaded geometry is the PBE-D3(BJ)-relaxed geometry used for the low-level gap.")
        if not math.isfinite(float(low_value)) or float(low_value) < 0:
            raise ValueError("The low-level band gap must be finite and nonnegative in eV.")
        return self._structure(structure_path)

    def public(self, structure_path, low_value, low_method, high_method,
               geometry_confirmed, uses_u=False, uses_soc=False,
               database_path=None, allow_download=False, net_magmom=None, blind_test=False, *,
               candidates=False, limit=8):
        from . import fidelity_prediction as fp

        path, atoms = self._public_request(structure_path, low_value, low_method, high_method,
                                           geometry_confirmed, uses_u, uses_soc)
        if net_magmom is not None and not math.isfinite(float(net_magmom)):
            raise ValueError("The net magnetic moment must be a finite number in mu_B.")
        if candidates and not 5 <= limit <= 20:
            raise ValueError("Candidate limit must be between 5 and 20.")
        dataset = self._dataset(database_path, allow_download)
        dataset_hash = fp.file_sha256(dataset)
        key = self._key("candidates" if candidates else "predict", structure=fp.file_sha256(path),
                        low_value=float(low_value), dataset=dataset_hash, limit=limit if candidates else None,
                        net_magmom=None if candidates or net_magmom is None else float(net_magmom),
                        blind_test=bool(blind_test) and not candidates)

        def produce():
            if not candidates:
                moment = None if net_magmom is None else float(net_magmom)
                result = asdict(fp.predict_qmof_hse_band_gap(atoms, float(low_value), dataset, moment,
                                                             bool(blind_test)))
                report = self._artifact(key, "prediction.json")
                report.write_text(json.dumps(result, indent=2, allow_nan=False))
                return {**result, "report_path": str(report)}
            from ase.io import write

            rows = []
            for item in fp.rank_unpaired_qmof_candidates(atoms, float(low_value), dataset, limit=limit):
                cif = self._artifact(key, f"qmof_row_{item['row_index']}.cif")
                write(str(cif), item["atoms"], format="cif")
                rows.append({k: v for k, v in item.items() if k != "atoms"})
                rows[-1]["structure_path"] = str(cif)
            manifest = {"status": "ok", "low_method": low_method, "high_method": high_method,
                        "target_sha256": fp.file_sha256(path), "dataset_sha256": dataset_hash,
                        "candidates": rows, "note": "Descriptor analogs, not active-learning optima; same lanthanide required. Review local coordination/topology before running."}
            report = self._artifact(key, "candidates.json")
            report.write_text(json.dumps(manifest, indent=2))
            return {**manifest, "manifest_path": str(report)}
        return self._result(key, produce)

    def literature(self, material_context, low_method, high_method, observable, units,
                   geometry_protocol, state_signature="none specified", low_value=""):
        from ...skills.simulation_analysis.high_fidelity_prediction.context import load_high_fidelity_context_modules

        if not all(str(v).strip() for v in (material_context, low_method, high_method, observable, units, geometry_protocol)):
            raise ValueError("Specify material, low/high methods, observable, units and geometry protocol before searching.")
        request = dict(material_context=material_context, low_method=low_method, high_method=high_method,
                       observable=observable, units=units, geometry_protocol=geometry_protocol,
                       state_signature=state_signature, low_value=low_value)
        key = self._key("literature", **{k: " ".join(str(v).split()) for k, v in request.items()})

        def produce():
            from ...auth import edison_api_key
            api_key = getattr(self.orch, "futurehouse_api_key", None) or edison_api_key()
            if not api_key:
                return {"status": "error", "message": "Configure the FutureHouse/Edison API key to search; no request was made."}
            from ..lit_agents.literature_agent import IncarLiteratureAgent

            modules = load_high_fidelity_context_modules("literature", context_text=f"{material_context}\n{state_signature}")
            try:
                result = IncarLiteratureAgent(api_key=api_key, max_wait_time=300).search_high_fidelity_pairs(
                    material_context=material_context, low_method=low_method, high_method=high_method,
                    observable=observable, units=units, geometry_protocol=geometry_protocol,
                    specialist_context=state_signature + "\n" + "\n".join(modules.values()),
                    low_fidelity_value=str(low_value))
            except Exception:
                return {"status": "error", "message": "Literature service failed; retry or inspect the service configuration. No training was performed."}
            if result.get("status") != "success":
                return {"status": "error", "message": "Literature search did not complete. Retry later; no training was performed."}
            response = str(result.get("response", ""))
            report = self._artifact(key, "literature_evidence.txt")
            report.write_text(response)
            words = response.split()
            return {"status": "ok", "response": " ".join(words[:900]),
                    "report_path": str(report), "truncated": len(words) > 900,
                    "training_eligible": False, "guidance_modules": list(modules),
                    "note": "Verify sources, paired geometry, U/spin/SOC and methods before approving any training records."}
        return self._result(key, produce)

    def plan(self, material_context, low_method, high_method, observable, units,
             geometry_protocol, state_signature="none specified", low_value="",
             reference_budget=8, structure_path=None, literature_file=None, candidate_pool=None):
        from . import fidelity_prediction as fp
        from ...skills.simulation_analysis.high_fidelity_prediction.context import load_high_fidelity_context_modules

        if not all(str(v).strip() for v in (material_context, low_method, high_method, observable, units, geometry_protocol)):
            raise ValueError("Specify material, low/high methods, observable, units and geometry protocol before planning.")
        if not 5 <= reference_budget <= 20:
            raise ValueError("Reference budget must be between 5 and 20.")
        elements, digest = set(), ""
        if structure_path:
            path, atoms = self._structure(structure_path)
            elements = set(atoms.get_chemical_symbols())
            digest = fp.file_sha256(path)
        evidence = self._path(literature_file).read_text() if literature_file else ""
        evidence = " ".join(evidence.split()[:900])
        candidates = ()
        if candidate_pool:
            manifest = json.loads(self._path(candidate_pool).read_text())
            if not digest or manifest.get("target_sha256") != digest or manifest.get("low_method") != low_method or manifest.get("high_method") != high_method:
                raise ValueError("Candidate manifest must match the current target structure and method pair.")
            candidates = tuple(f"QMOF row {r['row_index']}: {r['formula']} ({r['structure_path']})" for r in manifest["candidates"][:20])
        modules = load_high_fidelity_context_modules("reference_campaign",
            context_text=f"{material_context}\n{high_method}\n{state_signature}", structure_elements=elements)
        key = self._key("plan", material=material_context, low=low_method, high=high_method,
                        observable=observable, units=units, geometry=geometry_protocol, state=state_signature,
                        low_value=low_value, budget=reference_budget, structure=digest, evidence=evidence, candidates=candidates)

        def produce():
            text = fp.build_reference_campaign_plan(
                material_context=f"{material_context}\nElectronic/material state: {state_signature}",
                low_method=low_method, high_method=high_method, observable=observable, units=units,
                geometry_protocol=geometry_protocol, low_fidelity_value=str(low_value),
                reference_budget=reference_budget, specialist_modules=tuple(modules),
                literature_evidence=evidence, specialist_guidance=modules, candidate_structures=candidates)
            report = self._artifact(key, "reference_campaign.md")
            report.write_text(text)
            return {"status": "ok", "report_path": str(report), "reference_budget": reference_budget,
                    "guidance_modules": list(modules), "ranked_candidate_count": len(candidates),
                    "summary": "Engine-independent plan saved; no calculations submitted. Review unresolved settings and obtain compatible paired results before calibration."}
        return self._result(key, produce)

    def calibrate(self, file_path, target_low_value, low_method, high_method,
                  observable, units, geometry_protocol, state_signature,
                  target_base_high_prediction=None):
        from . import fidelity_prediction as fp

        path = self._path(file_path)
        request = dict(target_low_value=target_low_value, low_method=low_method, high_method=high_method,
                       observable=observable, units=units, geometry_protocol=geometry_protocol,
                       state_signature=state_signature, target_base_high_prediction=target_base_high_prediction)
        key = self._key("calibrate", data=fp.file_sha256(path), **request)

        def produce():
            with path.open(encoding="utf-8-sig", newline="") as stream:
                records = [r for r in csv.DictReader(stream)
                           if str(r.get("include_in_training", "")).strip().lower()
                           not in {"false", "no", "0"}]
            result = asdict(fp.calibrate_local_delta(records, **request))
            report = self._artifact(key, "calibration.json")
            report.write_text(json.dumps(result, indent=2, allow_nan=False))
            return {**result, "report_path": str(report), "units": units}
        return self._result(key, produce)

    def propose(self, structure_path, low_method, high_method, observable="band gap", units="eV",
                 geometry_protocol="same low-fidelity-relaxed geometry at both levels",
                 state_signature="", reference_budget=15, n_held_out=3, max_atoms=150,
                 include_substituted=True, extra_elements="N", anchor_path=None,
                 database_path=None, allow_download=False):
        from . import fidelity_campaign as fc
        from . import fidelity_prediction as fp

        path, atoms = self._structure(structure_path)
        anchor = self._structure(anchor_path)[1] if anchor_path else None
        dataset = self._dataset(database_path, allow_download)
        extras = sorted({e.strip() for e in str(extra_elements).split(",") if e.strip()})
        request = dict(budget=reference_budget, held_out=n_held_out, max_atoms=max_atoms,
                       substituted=include_substituted, extras=extras, low=low_method, high=high_method,
                       observable=observable, units=units, geometry=geometry_protocol, state=state_signature)
        key = self._key("propose", structure=fp.file_sha256(path),
                        anchor=fp.file_sha256(self._path(anchor_path)) if anchor_path else None,
                        dataset=fp.file_sha256(dataset), **request)

        def produce():
            pool = fc.build_lanthanide_candidate_pool(
                atoms, dataset, max_atoms=max_atoms, include_substituted=include_substituted,
                extra_elements=extras)
            proposal = fc.select_reference_structures(
                atoms, pool, budget=reference_budget, n_held_out=n_held_out, anchor=anchor,
                target_id=path.stem or "target")
            out = self._artifact(key, f"{proposal.lanthanide}_reference_proposal")
            paths = fc.write_reference_proposal(
                proposal, out, low_method=low_method, high_method=high_method, observable=observable,
                units=units, geometry_protocol=geometry_protocol, state_signature=state_signature)
            return {"status": "ok", "lanthanide": proposal.lanthanide, "pool_size": proposal.pool_size,
                    "slots": [{"structure_id": s.candidate.candidate_id, "role": s.role,
                               "source": s.candidate.source, "atoms": len(s.candidate.atoms),
                               "relax_first": s.candidate.needs_relaxation} for s in proposal.slots],
                    "literature_note": proposal.literature_note, "warnings": list(proposal.warnings),
                    "proposal_dir": str(out), "manifest_path": str(paths["manifest"]),
                    "results_template_path": str(paths["template"]),
                    "note": "POSCARs only; nothing was run. Relax relax_first structures at the low level, compute both levels on the same geometry, review the template rows, then calibrate."}
        return self._result(key, produce)


    def predict_batch(self, file_path, targets_path, low_method, high_method, observable, units,
                       geometry_protocol, state_signature, extrapolation_margin=0.25):
        from . import fidelity_campaign as fc
        from . import fidelity_prediction as fp

        pairs, targets = self._path(file_path), self._path(targets_path)
        request = dict(low_method=low_method, high_method=high_method, observable=observable,
                       units=units, geometry_protocol=geometry_protocol, state_signature=state_signature)
        key = self._key("batch", pairs=fp.file_sha256(pairs), targets=fp.file_sha256(targets),
                        margin=extrapolation_margin, **request)

        def produce():
            with pairs.open(encoding="utf-8-sig", newline="") as stream:
                records = list(csv.DictReader(stream))
            with targets.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            calibration, results = fc.predict_batch_with_local_calibration(
                records, rows, extrapolation_margin=extrapolation_margin, **request)
            report = self._artifact(key, "batch_predictions.json")
            payload = {"status": "ok", "calibration": asdict(calibration),
                       "predictions": [asdict(r) for r in results], "units": units}
            report.write_text(json.dumps(payload, indent=2, allow_nan=False))
            return {**payload, "report_path": str(report)}
        return self._result(key, produce)


def register_fidelity_tools(registry):
    """Small discoverable tool surface; domain modules load only on invocation."""
    workflow = FidelityChatWorkflow(registry.orch)
    text = lambda description: {"type": "string", "description": description}
    methods = {"low_method": text("Exact low-level method, including U/SOC if applicable."),
               "high_method": text("Exact target method and geometry protocol.")}
    context = {"material_context": text("Material, phase and target structure."), **methods,
               "observable": text("Property to estimate."), "units": text("Property units."),
               "geometry_protocol": text("How low/high geometries are paired."),
               "state_signature": text("U/projector, valence, spin/order and SOC, or explicitly none."),
               "low_value": text("Existing low-level value, if supplied.")}
    public = {"structure_path": text("Path to periodic low-level geometry (CIF/POSCAR/extxyz)."),
              "low_value": {"type": "number", "minimum": 0, "description": "Completed PBE-D3(BJ) band gap in eV."},
              "low_method": {"type": "string", "enum": [LOW_METHOD]},
              "high_method": {"type": "string", "enum": [HIGH_METHOD]},
              "geometry_confirmed": {"type": "boolean", "description": "User confirms this is the PBE-D3(BJ)-relaxed low-gap geometry."},
              "uses_u": {"type": "boolean"}, "uses_soc": {"type": "boolean"},
              "net_magmom": {"type": "number", "description": "Net magnetic moment (mu_B per cell) of the same PBE run; 0 if closed-shell. Ask the user for it: open-shell results get a wider interval or are withheld. Omit only if unknown."},
              "blind_test": {"type": "boolean", "description": "Demonstration: hide this QMOF MOF and its composition group from training, predict, and report QMOF's stored HSE06 for comparison."},
              "database_path": text("Optional existing QMOF HDF5 path."),
              "allow_download": {"type": "boolean", "description": "Allow first QMOF download after user requests it; default false."}}
    required_public = ["structure_path", "low_value", "low_method", "high_method", "geometry_confirmed"]
    register = registry._register_tool
    register(workflow.public, "predict_high_fidelity",
             "On request: predict high-fidelity MOF band gap from a low-fidelity result using QMOF pairs. Checks exact references, grouped validation and uncertainty/domain gates; session cached. Does not run DFT. Added U/SOC unsupported.",
             public, required_public)

    def rank(**kwargs):
        return workflow.public(**kwargs, candidates=True)
    register(rank, "rank_fidelity_candidates",
             "On request: rank 5–20 QMOF analogs with PBE but missing HSE06; save CIFs and candidate manifest for reference planning. Descriptor ranking only; session cached.",
             {**public, "limit": {"type": "integer", "minimum": 5, "maximum": 20}}, required_public)
    required_context = ["material_context", "low_method", "high_method", "observable", "units", "geometry_protocol"]
    register(workflow.literature, "search_fidelity_literature",
             "On request: bounded FutureHouse/Edison evidence search for comparable low/high pairs (<=4 primary studies, <=900 words); cached per session. User must verify comparability before training.",
             context, required_context)
    register(workflow.plan, "plan_fidelity_references",
             "On request when public coverage is weak: save a 5–20 reference calculation plan; conditional rare-earth/magnetism guidance. No job submission. Optional matched candidate manifest and reviewed literature file.",
             {**context, "reference_budget": {"type": "integer", "minimum": 5, "maximum": 20},
              "structure_path": text("Optional target geometry."), "literature_file": text("Optional reviewed evidence file."),
              "candidate_pool": text("Optional candidates.json from rank_fidelity_candidates for this target/method pair.")}, required_context)
    register(workflow.propose, "propose_lanthanide_references",
             "On request when a rare-earth target has no public/literature coverage: select 5–20 structures for a per-lanthanide calibration (target, real QMOF MOFs of that lanthanide, isovalent swaps only if needed, optional Ln2O3 anchor) and write POSCARs + results template. No job submission.",
             {"structure_path": text("Target geometry containing exactly one lanthanide."), **methods,
              "observable": context["observable"], "units": context["units"],
              "geometry_protocol": context["geometry_protocol"], "state_signature": context["state_signature"],
              "reference_budget": {"type": "integer", "minimum": 5, "maximum": 20},
              "n_held_out": {"type": "integer", "minimum": 1, "maximum": 5},
              "max_atoms": {"type": "integer", "minimum": 20, "maximum": 400},
              "include_substituted": {"type": "boolean"},
              "extra_elements": text("Comma-separated elements allowed besides the target's and H/C/O (default N)."),
              "anchor_path": text("Optional Ln2O3 crystal structure of the same lanthanide."),
              "database_path": public["database_path"], "allow_download": public["allow_download"]},
             ["structure_path", "low_method", "high_method"])
    register(workflow.predict_batch, "predict_calibrated_batch",
             "On request after calibration: apply a validated local calibration to many structures computed only at the low level. Refuses structures outside the calibrated range or with a different state signature.",
             {"file_path": text("Reviewed paired-reference CSV, as for calibrate_high_fidelity."),
              "targets_path": text("CSV of structures to predict: structure_id, value_low; optional state_signature, base_high_prediction."),
              **methods, "observable": context["observable"], "units": context["units"],
              "geometry_protocol": context["geometry_protocol"], "state_signature": context["state_signature"],
              "extrapolation_margin": {"type": "number", "minimum": 0}},
             ["file_path", "targets_path", "low_method", "high_method", "observable", "units",
              "geometry_protocol", "state_signature"])
    register(workflow.calibrate, "calibrate_high_fidelity",
             "On request: calibrate low-to-high mean delta or public-model residual using a CSV of 5–20 reviewed compatible pairs across >=5 groups. Requires explicit approval columns; withholds estimates if grouped validation fails. Returns empirical uncertainty; session cached.",
             {"file_path": text("Reviewed paired-reference CSV: structure_id, structure_group, low_method, high_method, observable, units, geometry_protocol, state_signature, value_low, value_high, compatibility, same_geometry, user_verified, include_in_training; optional base_high_prediction."),
              **methods, "observable": context["observable"], "units": context["units"],
              "geometry_protocol": context["geometry_protocol"], "state_signature": context["state_signature"],
              "target_low_value": {"type": "number"}, "target_base_high_prediction": {"type": "number"}},
             ["file_path", "target_low_value", "low_method", "high_method", "observable", "units", "geometry_protocol", "state_signature"])
