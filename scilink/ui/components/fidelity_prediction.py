"""On-demand, engine-independent high-fidelity prediction section."""

from __future__ import annotations

import io
import hashlib
import math
import csv
import zipfile
from pathlib import Path
import threading

import streamlit as st


_SUPPORTED_TARGET = "HSE06//PBE-D3(BJ)"


def render_fidelity_prediction_tab() -> None:
    st.subheader("🧠 High-Fidelity Prediction")
    st.caption(
        "Estimate a higher-level property from a low-fidelity result using "
        "paired reference data. This workflow is separate from engine input generation."
    )
    st.info(
        "Choose an evidence path. Public-data fitting, literature search, and "
        "campaign planning run only after you explicitly request them."
    )
    evidence_path = st.radio(
        "Evidence path",
        [
            "Public paired data",
            "Search literature",
            "Plan reference calculations",
        ],
        horizontal=True,
        key="fidelity_evidence_path",
    )
    if evidence_path == "Search literature":
        _render_literature_path()
        return
    if evidence_path == "Plan reference calculations":
        _render_reference_campaign_path()
        return

    st.caption(
        "The first automatic public-data adapter supports MOF band gaps with "
        "PBE-D3(BJ) → HSE06//PBE-D3(BJ), using QMOF v18."
    )

    structure_file = st.file_uploader(
        "Upload the low-fidelity geometry",
        type=["cif", "vasp", "poscar", "contcar", "xyz", "extxyz"],
        key="fidelity_structure_upload",
        help="Use the same periodic geometry used for the low-fidelity property. "
             "A POSCAR or CIF is recommended.",
    )
    method_col1, method_col2 = st.columns(2)
    with method_col1:
        st.text_input(
            "Low-fidelity method", value="PBE-D3(BJ)", disabled=True,
            key="fidelity_low_method",
        )
    with method_col2:
        target_method = st.selectbox(
            "Requested high-fidelity method",
            [_SUPPORTED_TARGET, "Other method pair"],
            key="fidelity_target_method",
        )

    c1, c2 = st.columns(2)
    with c1:
        low_gap = st.number_input(
            "Low-fidelity band gap (eV)", min_value=0.0, value=None,
            step=0.05, format="%.4f", key="fidelity_low_gap",
            help="Enter the band gap reported by your completed PBE-D3(BJ) run. "
                 "Zero is valid for a metallic result.",
        )
    with c2:
        st.markdown("**Observable**")
        st.write("Electronic band gap (eV)")
    net_magmom = st.number_input(
        "Net magnetic moment of the PBE run (μB per cell)", value=None,
        step=0.5, format="%.3f", key="fidelity_net_magmom",
        help="Total magnetization from the same PBE-D3(BJ) run (VASP: OSZICAR "
             "'mag=' or OUTCAR 'number of electron ... magnetization'). Enter 0 "
             "for a closed-shell or non-spin-polarized result. Leave empty if "
             "unknown; the interval is then widened to cover open-shell error.",
    )
    blind_test = st.checkbox(
        "Blind test: hide this MOF from the model, then compare with QMOF",
        key="fidelity_blind_test",
        help="For a structure that is in QMOF: SciLink leaves it, and every QMOF MOF with "
             "the same composition, out of training, predicts it, and only then shows "
             "QMOF's stored HSE06. Demonstrates prediction, not lookup.",
    )

    relaxed = st.checkbox(
        "The uploaded geometry is relaxed at PBE-D3(BJ) and matches the geometry "
        "used for the low-fidelity band gap.",
        key="fidelity_geometry_confirmed",
    )
    uses_u = st.checkbox(
        "My target calculation includes a Hubbard U correction",
        key="fidelity_uses_u",
    )
    uses_soc = st.checkbox(
        "My target calculation includes spin-orbit coupling",
        key="fidelity_uses_soc",
    )

    st.markdown(
        "QMOF HSE06 labels are single-point calculations on PBE-D3(BJ)-relaxed "
        "geometries. Its paired-data model does not validate a target that adds "
        "U or SOC. [QMOF method definition](https://docs.materialsproject.org/"
        "methodology/mof-methodology/calculation-parameters/density-functionals)."
    )
    with st.expander("What the first model uses—and what it cannot see"):
        st.markdown(
            "SciLink first checks for an exact periodic structure match in QMOF. "
            "If there is no compatible stored pair, the model uses the low-fidelity "
            "gap, the PBE net magnetic moment, elemental fractions, atom count, "
            "unit-cell volume per atom, cell shape, and angles. Open-shell results "
            "get their own error interval and are withheld when QMOF has too few "
            "open-shell MOFs with the same metal. It does not yet "
            "encode atomic coordinates, local coordination, or MOF topology, so "
            "a close descriptor-space neighbor is not proof of a close chemical "
            "analog. The result is a screened estimate, not a substitute for a "
            "direct HSE06 calculation."
        )
    if target_method != _SUPPORTED_TARGET or uses_u or uses_soc:
        st.warning(
            "This request does not match the QMOF adapter. Choose **Search "
            "literature** or **Plan reference calculations** above; SciLink "
            "will not apply the QMOF model to this method pair."
        )

    if st.button(
        "Assess paired data and predict",
        type="primary",
        key="fidelity_predict_button",
        disabled=(
            structure_file is None or not relaxed or low_gap is None
            or target_method != _SUPPORTED_TARGET or uses_u or uses_soc
        ),
    ):
        try:
            prediction_key = _qmof_request_key(structure_file, low_gap, net_magmom, blind_test)
            prediction_cache = st.session_state.setdefault(
                "fidelity_prediction_cache", {}
            )
            if prediction_key in prediction_cache:
                prediction = prediction_cache[prediction_key]
                st.info("Reused this session's validated result for the same structure and input value.")
            else:
                prediction = None
            atoms = _read_uploaded_structure(structure_file)
            if prediction is None:
                progress = st.progress(0, text="Checking the QMOF v18 cache…")

                def on_download(received: int, total: int) -> None:
                    if total:
                        fraction = min(1.0, received / total)
                        progress.progress(fraction, text="Downloading QMOF v18 paired data…")
                    else:
                        progress.progress(0.25, text="Downloading QMOF v18 paired data…")

                from scilink.agents.sim_agents.fidelity_prediction import (
                    ensure_qmof_dataset,
                    predict_qmof_hse_band_gap,
                )
                with st.spinner("Validating paired rows and evaluating grouped transfer performance…"):
                    dataset_path = ensure_qmof_dataset(progress=on_download)
                    prediction = predict_qmof_hse_band_gap(
                        atoms, float(low_gap), dataset_path,
                        None if net_magmom is None else float(net_magmom),
                        blind_test=blind_test,
                    )
                progress.empty()
                prediction_cache[prediction_key] = prediction
            st.session_state["fidelity_prediction_result"] = prediction
            st.session_state["fidelity_prediction_structure"] = structure_file.name
            st.session_state["fidelity_prediction_low_gap"] = float(low_gap)
            st.session_state["fidelity_prediction_result_fingerprint"] = prediction_key
            st.rerun()
        except Exception as exc:
            st.error(f"High-fidelity prediction could not be completed: {exc}")

    request_key = _qmof_request_key(structure_file, low_gap, net_magmom, blind_test)
    result = st.session_state.get("fidelity_prediction_result")
    if result is not None and request_key != st.session_state.get(
        "fidelity_prediction_result_fingerprint"
    ):
        st.info("The inputs changed since the previous result; assess again to refresh it.")
        result = None
    if result is not None:
        _render_prediction(result)

    _render_qmof_candidates(structure_file, low_gap)

    with st.expander("How SciLink chooses the evidence path"):
        st.markdown(
            "1. **Paired public data:** check method compatibility, pair identity, "
            "grouped validation, and target-domain distance before estimating.\n"
            "2. **Literature only:** curate source and method details; unlike "
            "structures or U/spin/SOC settings are not interchangeable training labels.\n"
            "3. **Coverage gap:** plan a small, informative set of high-fidelity "
            "reference calculations and select an engine only for that step.\n\n"
            "The QMOF route validates a public paired-data estimate. Literature "
            "search returns source-grounded evidence for review. Reference planning "
            "creates a downloadable calculation campaign without launching jobs."
        )


def _render_qmof_candidates(structure_file, low_gap) -> None:
    """Offer deterministic public analog candidates without another LLM call."""
    with st.expander("Find QMOF analog structures that still need HSE06"):
        st.caption(
            "SciLink can rank QMOF structures with a PBE gap but no HSE06 label, "
            "then package the structures for you to run. Ranking uses composition "
            "and cell descriptors, not local bonding or framework topology."
        )
        limit = st.slider(
            "Number of analog structures", min_value=5, max_value=20, value=8,
            key="fidelity_qmof_candidate_count",
        )
        request_key = _qmof_request_key(structure_file, low_gap)
        if st.button(
            "Rank unpaired QMOF analogs",
            key="fidelity_qmof_candidate_button",
            disabled=request_key is None,
        ):
            try:
                from ase.io import write
                from scilink.agents.sim_agents.fidelity_prediction import (
                    ensure_qmof_dataset,
                    rank_unpaired_qmof_candidates,
                )

                with st.spinner("Checking the cached QMOF v18 structures…"):
                    dataset_path = ensure_qmof_dataset()
                    atoms = _read_uploaded_structure(structure_file)
                    candidates = rank_unpaired_qmof_candidates(
                        atoms, float(low_gap), dataset_path, limit=limit
                    )
                rows = []
                archive = io.BytesIO()
                with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
                    for candidate in candidates:
                        cif = io.StringIO()
                        write(cif, candidate["atoms"], format="cif")
                        filename = f"qmof_row_{candidate['row_index']:05d}.cif"
                        zipped.writestr(filename, cif.getvalue())
                        rows.append({
                            "qmof_row_index": candidate["row_index"],
                            "formula": candidate["formula"],
                            "PBE_gap_eV": candidate["pbe_band_gap_ev"],
                            "descriptor_distance": candidate["target_descriptor_distance"],
                            "structure_file": filename,
                        })
                    manifest = io.StringIO()
                    writer = csv.DictWriter(manifest, fieldnames=list(rows[0]) if rows else [
                        "qmof_row_index", "formula", "PBE_gap_eV",
                        "descriptor_distance", "structure_file",
                    ])
                    writer.writeheader()
                    writer.writerows(rows)
                    zipped.writestr("manifest.csv", manifest.getvalue())
                st.session_state["fidelity_qmof_candidates"] = {
                    "request_key": request_key,
                    "rows": rows,
                    "archive": archive.getvalue(),
                }
            except Exception as exc:
                st.error(f"Could not rank QMOF analogs: {exc}")

        result = st.session_state.get("fidelity_qmof_candidates")
        if result and result.get("request_key") == request_key:
            if result["rows"]:
                st.dataframe(result["rows"], use_container_width=True, hide_index=True)
                st.download_button(
                    "Download candidate CIF files and manifest",
                    data=result["archive"],
                    file_name="qmof_unpaired_hse_candidates.zip",
                    mime="application/zip",
                    key="download_qmof_candidates",
                )
            else:
                st.info(
                    "No unpaired QMOF candidates matched the target's required "
                    "rare-earth elements. The tool did not substitute a different lanthanide."
                )


def _render_literature_path() -> None:
    st.subheader("Literature evidence review")
    st.caption(
        "SciLink searches only after you click. The material description and "
        "calculation details below are sent to the configured FutureHouse/Edison service."
    )
    material = st.text_area(
        "Material, phase, and structure",
        placeholder="e.g. Eu3+ on the metal node of a carboxylate MOF; state the site/phase if known",
        key="fidelity_lit_material",
    ).strip()
    c1, c2 = st.columns(2)
    with c1:
        low_method = st.text_input(
            "Low-fidelity method", key="fidelity_lit_low_method",
            placeholder="e.g. PBE-D3(BJ)+U",
        ).strip()
        observable = st.text_input(
            "Observable", key="fidelity_lit_observable",
            placeholder="e.g. band gap, formation energy",
        ).strip()
        geometry = st.text_input(
            "Geometry protocol", key="fidelity_lit_geometry",
            placeholder="e.g. high-level single point on low-level relaxed geometry",
        ).strip()
    with c2:
        high_method = st.text_input(
            "Target high-fidelity method", key="fidelity_lit_high_method",
            placeholder="e.g. HSE06 on the same geometry",
        ).strip()
        units = st.text_input(
            "Units", key="fidelity_lit_units", placeholder="e.g. eV",
        ).strip()
        low_value = st.text_input(
            "Existing low-fidelity result (optional)",
            key="fidelity_lit_low_value", placeholder="e.g. 0.84",
        ).strip()
        material_state = st.text_input(
            "Known U / valence / spin / SOC context (optional)",
            key="fidelity_lit_state",
        ).strip()

    from scilink.auth import edison_api_key

    default_key = edison_api_key() or ""
    if "fidelity_literature_api_key" not in st.session_state:
        st.session_state.fidelity_literature_api_key = default_key
    api_key = st.text_input(
        "FutureHouse/Edison API key", type="password",
        key="fidelity_literature_api_key",
        help="The key is used for this request and is not included in the report.",
    ).strip()
    if not api_key:
        st.info("Set the FutureHouse/Edison key in the sidebar or enter it above to enable the search.")
    query_parts = [material, low_method, high_method, observable, units, low_value, geometry, material_state]
    query = "\n".join(part.strip() for part in query_parts)
    fingerprint = hashlib.sha256(query.encode("utf-8")).hexdigest()
    valid = all((material, low_method, high_method, observable, units, api_key))
    if st.button(
        "Search comparable literature", type="primary",
        key="fidelity_literature_search_button", disabled=not valid,
    ):
        from scilink.skills.simulation_analysis.high_fidelity_prediction.context import (
            load_high_fidelity_context_modules,
        )

        cache = st.session_state.setdefault("fidelity_literature_cache", {})
        if fingerprint not in cache:
            modules = load_high_fidelity_context_modules(
                "literature", context_text=f"{material}\n{material_state}"
            )
            specialist = "\n".join(modules.values())
            try:
                from scilink.agents.lit_agents.literature_agent import IncarLiteratureAgent
                lock = st.session_state.setdefault(
                    "fidelity_literature_run_lock", threading.Lock()
                )
                if not lock.acquire(blocking=False):
                    st.warning("A fidelity literature search is already running in this session.")
                    return
                try:
                    with st.spinner("Searching up to four primary studies (maximum wait: 5 minutes)…"):
                        agent = IncarLiteratureAgent(api_key=api_key, max_wait_time=300)
                        cache[fingerprint] = agent.search_high_fidelity_pairs(
                            material_context=material,
                            low_method=low_method,
                            high_method=high_method,
                            observable=observable,
                            units=units,
                            geometry_protocol=geometry,
                            specialist_context=(material_state + "\n" + specialist).strip(),
                            low_fidelity_value=low_value,
                        )
                finally:
                    lock.release()
            except Exception as exc:
                cache[fingerprint] = {"status": "error", "message": str(exc)}
    cached = st.session_state.get("fidelity_literature_cache", {})
    if fingerprint in cached:
        result = cached[fingerprint]
        st.markdown("### Search result")
        if result.get("status") == "success":
            response = result.get("response", "")
            st.session_state.fidelity_last_literature_result = response
            st.session_state.fidelity_last_literature_material = material
            st.markdown(response)
            st.warning(
                "This is a literature evidence summary, not a paired training "
                "dataset. Verify the cited papers and method/geometry details "
                "before combining any values."
            )
            report = (
                "# High-fidelity literature evidence\n\n"
                f"- Material: {material}\n- Low method: {low_method}\n"
                f"- Target method: {high_method}\n- Observable: {observable} ({units})\n"
                f"- Existing low-fidelity result: {low_value or 'not supplied'} {units}\n"
                f"- Geometry protocol: {geometry or 'not specified'}\n\n"
                "## Retrieved summary\n\n" + response + "\n"
            )
            st.download_button(
                "Download literature evidence report", data=report,
                file_name="high_fidelity_literature_review.md",
                mime="text/markdown", key="download_fidelity_literature",
            )
            curated_fields = [
                "record_id", "doi_or_url", "structure_id", "structure_group", "structure_sha256",
                "material", "phase", "low_method", "high_method", "observable",
                "units", "geometry_protocol", "same_geometry", "value_low", "value_high",
                "base_high_prediction", "state_signature",
                "functional_low", "functional_high", "basis_or_pseudopotential",
                "U_definition", "U_value", "spin_initialization", "magnetic_order",
                "SOC", "compatibility", "missing_metadata", "evidence_notes",
                "user_verified", "include_in_training",
            ]
            curated_csv = io.StringIO()
            csv.writer(curated_csv).writerow(curated_fields)
            st.download_button(
                "Download verified-pair curation CSV template",
                data=curated_csv.getvalue(),
                file_name="high_fidelity_curated_pairs_template.csv",
                mime="text/csv", key="download_fidelity_curation_template",
                help=(
                    "Keep one row per structure and method/state pair. Leave "
                    "include_in_training false until you have verified source, "
                    "structure, geometry, methods, units, and material state."
                ),
            )
        else:
            st.error(
                "Literature search did not complete: "
                + str(result.get("message", result.get("status", "unknown error")))
            )
        if st.button("Clear this session's literature search cache", key="clear_fidelity_literature_cache"):
            st.session_state.fidelity_literature_cache = {}
            st.rerun()


def _render_reference_campaign_path() -> None:
    st.subheader("Target-specific reference campaign")
    st.caption(
        "Build a small, reviewable calculation plan for a weakly covered target. "
        "This creates a plan only; it does not submit or run jobs."
    )
    material = st.text_area(
        "Material and target structure", key="fidelity_campaign_material",
        placeholder="e.g. Eu-based carboxylate MOF; describe the metal site if known",
    ).strip()
    c1, c2 = st.columns(2)
    with c1:
        low_method = st.text_input(
            "Low-fidelity method", key="fidelity_campaign_low_method",
            placeholder="e.g. PBE-D3(BJ)+U",
        ).strip()
        observable = st.text_input(
            "Observable", key="fidelity_campaign_observable",
            placeholder="e.g. band gap, formation energy",
        ).strip()
        geometry = st.text_input(
            "Geometry protocol", key="fidelity_campaign_geometry",
            placeholder="e.g. both levels evaluated on the low-level relaxed geometry",
        ).strip()
    with c2:
        high_method = st.text_input(
            "Target high-fidelity method", key="fidelity_campaign_high_method",
            placeholder="e.g. HSE06+SOC",
        ).strip()
        units = st.text_input(
            "Units", key="fidelity_campaign_units", placeholder="e.g. eV",
        ).strip()
        low_value = st.text_input(
            "Existing low-fidelity result (optional)",
            key="fidelity_campaign_low_value",
            placeholder="e.g. 0.84",
        ).strip()
        state_signature = st.text_input(
            "Target electronic/material state",
            key="fidelity_campaign_state_signature",
            value="none specified",
            help="Record U/projector, valence, spin/order, and SOC when they define the calculation.",
        ).strip()
        budget = st.slider(
            "Reference calculation budget", min_value=5, max_value=20, value=8,
            key="fidelity_campaign_budget",
        )
    structure_file = st.file_uploader(
        "Optional target structure (CIF / POSCAR / XYZ)",
        type=["cif", "vasp", "poscar", "contcar", "xyz", "extxyz"],
        key="fidelity_campaign_structure_upload",
    )
    candidate_low_gap = _campaign_qmof_low_gap(
        structure_file, low_method, high_method, observable, units, low_value
    )
    if candidate_low_gap is not None:
        _render_qmof_candidates(structure_file, candidate_low_gap)
    _render_lanthanide_proposal(
        structure_file, low_method=low_method, high_method=high_method,
        observable=observable, units=units, geometry=geometry,
        state_signature=state_signature, budget=budget,
    )
    st.session_state.setdefault("fidelity_campaign_literature_context", "")
    previous_literature = st.session_state.get("fidelity_last_literature_result", "")
    if previous_literature and st.button(
        "Insert the latest literature search into this plan",
        key="fidelity_insert_literature_context",
        help=(
            "The material from that search was: "
            + st.session_state.get("fidelity_last_literature_material", "unknown")
        ),
    ):
        st.session_state.fidelity_campaign_literature_context = previous_literature
        st.rerun()
    literature_evidence = st.text_area(
        "Literature evidence and citations to use (optional)",
        key="fidelity_campaign_literature_context",
        help="Paste reviewed sources here or insert the latest literature search above.",
    ).strip()
    prior_literature_material = st.session_state.get(
        "fidelity_last_literature_material", ""
    )
    if literature_evidence and prior_literature_material and prior_literature_material != material:
        st.warning(
            f"The inserted search was for {prior_literature_material!r}. "
            "Review whether those sources apply to the current target before using them."
        )
    structure_digest = (
        hashlib.sha256(structure_file.getvalue()).hexdigest()
        if structure_file is not None else ""
    )
    plan_fingerprint = hashlib.sha256("\n".join((
        material, low_method, high_method, observable, units, geometry,
        low_value, state_signature, str(budget), structure_digest, literature_evidence,
    )).encode("utf-8")).hexdigest()

    if st.button(
        "Prepare reference campaign plan", type="primary",
        key="fidelity_campaign_build_button",
        disabled=not all((material, low_method, high_method, observable, units)),
    ):
        from scilink.agents.sim_agents.fidelity_prediction import build_reference_campaign_plan
        from scilink.skills.simulation_analysis.high_fidelity_prediction.context import (
            load_high_fidelity_context_modules,
        )

        elements = set()
        structure_summary = ""
        if structure_file is not None:
            try:
                atoms = _read_uploaded_structure(structure_file, require_periodic=False)
                elements = set(atoms.get_chemical_symbols())
                structure_summary = (
                    f"\nUploaded geometry: {atoms.get_chemical_formula()}, "
                    f"{len(atoms)} atoms, periodic flags {list(atoms.pbc)}."
                )
            except Exception as exc:
                st.error(f"Could not inspect the optional structure: {exc}")
                return
        context_text = "\n".join((material, observable, high_method, state_signature)) + structure_summary
        modules = load_high_fidelity_context_modules(
            "reference_campaign", context_text=context_text,
            structure_elements=elements,
        )
        specialist = tuple(modules)
        candidate_rows = ()
        candidate_result = st.session_state.get("fidelity_qmof_candidates")
        candidate_key = _qmof_request_key(structure_file, candidate_low_gap)
        if (
            candidate_key
            and candidate_result
            and candidate_result.get("request_key") == candidate_key
        ):
            candidate_rows = tuple(
                f"QMOF row {row['qmof_row_index']}: {row['formula']} "
                f"(PBE gap {row['PBE_gap_eV']:.3f} eV)"
                for row in candidate_result["rows"]
            )
        proposal_entry = st.session_state.get("fidelity_ln_proposal")
        if (
            not candidate_rows and proposal_entry and structure_file is not None
            and proposal_entry.get("structure_sha256")
            == hashlib.sha256(structure_file.getvalue()).hexdigest()
        ):
            candidate_rows = tuple(
                f"{slot.candidate.candidate_id} ({slot.role}, "
                f"{slot.candidate.atoms.get_chemical_formula()}, {len(slot.candidate.atoms)} atoms)"
                for slot in proposal_entry["proposal"].slots
                if slot.role in ("calibration", "held_out")
            )
        plan = build_reference_campaign_plan(
            material_context=material + structure_summary + f"\nElectronic/material state: {state_signature}",
            low_method=low_method,
            high_method=high_method,
            observable=observable,
            units=units,
            geometry_protocol=geometry or "not specified",
            low_fidelity_value=low_value,
            reference_budget=budget,
            specialist_modules=specialist,
            literature_evidence=literature_evidence,
            specialist_guidance=modules,
            candidate_structures=candidate_rows,
        )
        st.session_state.fidelity_campaign_plan = plan
        st.session_state.fidelity_campaign_modules = specialist
        st.session_state.fidelity_campaign_plan_fingerprint = plan_fingerprint

    plan = st.session_state.get("fidelity_campaign_plan")
    if plan and st.session_state.get("fidelity_campaign_plan_fingerprint") == plan_fingerprint:
        st.markdown("### Proposed plan")
        st.markdown(plan)
        st.download_button(
            "Download reference campaign plan", data=plan,
            file_name="high_fidelity_reference_campaign.md",
            mime="text/markdown", key="download_fidelity_campaign",
        )

    _render_campaign_calibration(
        low_method=low_method,
        high_method=high_method,
        observable=observable,
        units=units,
        geometry_protocol=geometry or "not specified",
        state_signature=state_signature,
        target_low_value=low_value,
    )


def _qmof_request_key(upload, pbe_gap_ev, net_magmom=None, blind_test=False) -> str | None:
    if upload is None or pbe_gap_ev is None:
        return None
    moment = "unknown" if net_magmom is None else f"{float(net_magmom):.12g}"
    return hashlib.sha256(
        b"qmof-v18-spin\0" + upload.getvalue()
        + f"\0{float(pbe_gap_ev):.12g}\0{moment}\0{int(bool(blind_test))}".encode()
    ).hexdigest()


def _campaign_qmof_low_gap(
    structure_file, low_method: str, high_method: str, observable: str,
    units: str, low_value: str,
) -> float | None:
    """Enable QMOF analog ranking only for the exact supported request shape."""
    normalize = lambda value: " ".join(str(value).strip().casefold().split())
    if structure_file is None:
        return None
    if normalize(low_method) != "pbe-d3(bj)":
        return None
    if normalize(high_method) != normalize(_SUPPORTED_TARGET):
        return None
    if normalize(observable) not in {"band gap", "electronic band gap"}:
        return None
    if normalize(units) != "ev":
        return None
    try:
        value = float(low_value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _render_campaign_calibration(
    *,
    low_method: str,
    high_method: str,
    observable: str,
    units: str,
    geometry_protocol: str,
    state_signature: str,
    target_low_value: str,
) -> None:
    st.divider()
    st.subheader("Calibrate from completed reference calculations")
    st.caption(
        "After you run selected calculations in your chosen engine, upload 5–20 "
        "reviewed, compatible low/high pairs. SciLink fits only a grouped mean "
        "delta and checks it against the low-only baseline; it does not run jobs."
    )
    fields = [
        "structure_id", "structure_group", "low_method", "high_method",
        "observable", "units", "geometry_protocol", "state_signature",
        "value_low", "value_high", "base_high_prediction", "compatibility", "same_geometry",
        "user_verified", "include_in_training", "source_doi_or_url",
    ]
    template = io.StringIO()
    writer = csv.DictWriter(template, fieldnames=fields)
    writer.writeheader()
    st.download_button(
        "Download paired-reference results template",
        data=template.getvalue(),
        file_name="high_fidelity_reference_results_template.csv",
        mime="text/csv", key="download_fidelity_reference_template",
    )
    pair_file = st.file_uploader(
        "Completed paired calculations (CSV)", type=["csv"],
        key="fidelity_calibration_upload",
    )
    target_low = st.text_input(
        f"Target low-fidelity {observable or 'property'} ({units or 'units'}) for calibration",
        value=target_low_value,
        key="fidelity_calibration_target_low",
    ).strip()
    target_base = st.text_input(
        "Base-model high-fidelity prediction for this target (optional)",
        key="fidelity_calibration_target_base",
        help=(
            "Provide this, and base_high_prediction for every reference row, "
            "to calibrate the public/model residual. Leave both blank for local mean-delta calibration."
        ),
    ).strip()
    fingerprint = hashlib.sha256("\n".join((
        hashlib.sha256(pair_file.getvalue()).hexdigest() if pair_file is not None else "",
        target_low, target_base, low_method, high_method, observable, units,
        geometry_protocol, state_signature,
    )).encode("utf-8")).hexdigest()
    if st.button(
        "Validate pairs and calibrate",
        key="fidelity_calibration_button",
        disabled=pair_file is None or not target_low,
    ):
        try:
            from scilink.agents.sim_agents.fidelity_prediction import calibrate_local_delta

            content = pair_file.getvalue().decode("utf-8-sig")
            all_records = list(csv.DictReader(io.StringIO(content)))
            # Rows explicitly marked not-for-training (held-out checks, the target)
            # are left out; any other row must still pass the approval checks.
            records = [r for r in all_records
                       if str(r.get("include_in_training", "")).strip().lower()
                       not in {"false", "no", "0"}]
            if len(records) < len(all_records):
                st.caption(f"{len(all_records) - len(records)} row(s) marked "
                           "include_in_training = false were left out of the calibration.")
            result = calibrate_local_delta(
                records,
                float(target_low),
                low_method=low_method,
                high_method=high_method,
                observable=observable,
                units=units,
                geometry_protocol=geometry_protocol,
                state_signature=state_signature,
                target_base_high_prediction=float(target_base) if target_base else None,
            )
            st.session_state["fidelity_local_calibration"] = result
            st.session_state["fidelity_local_calibration_fingerprint"] = fingerprint
        except Exception as exc:
            st.error(f"Calibration was not run: {exc}")
    result = st.session_state.get("fidelity_local_calibration")
    if result is not None and st.session_state.get(
        "fidelity_local_calibration_fingerprint"
    ) == fingerprint:
        if result.estimate is not None:
            st.success(f"Calibrated high-fidelity estimate: **{result.estimate:.4f} {units}**")
            st.write(f"Empirical grouped 90% interval: **{result.interval90[0]:.4f} to {result.interval90[1]:.4f} {units}**")
        else:
            st.warning("Calibration did not pass grouped holdout validation; no value is reported.")
        st.write(
            f"{result.n_pairs} reviewed pairs across {result.n_groups} groups; "
            f"grouped CV MAE {result.grouped_cv_mae:.4f} {units}, "
            f"{result.baseline_description} MAE {result.low_only_baseline_mae:.4f} {units}."
        )
        for warning in result.warnings:
            st.caption(warning)
    _render_batch_prediction(
        pair_file, low_method=low_method, high_method=high_method, observable=observable,
        units=units, geometry_protocol=geometry_protocol, state_signature=state_signature,
    )


def _render_batch_prediction(pair_file, *, low_method, high_method, observable, units,
                             geometry_protocol, state_signature) -> None:
    st.markdown("**Predict the remaining structures**")
    st.caption(
        "After the calibration validates, apply it to structures you computed only at the "
        "low level. A structure outside the calibrated range of low-fidelity values, or "
        "with a different state signature, is listed with the reason instead of a number."
    )
    target_file = st.file_uploader(
        "Structures to predict (CSV: structure_id, value_low; optional state_signature, "
        "base_high_prediction)", type=["csv"], key="fidelity_batch_targets_upload",
    )
    margin = st.number_input(
        f"Allowed extrapolation beyond the calibrated range ({units or 'units'})",
        min_value=0.0, value=0.25, step=0.05, key="fidelity_batch_margin",
    )
    if st.button("Predict these structures", key="fidelity_batch_button",
                 disabled=pair_file is None or target_file is None):
        try:
            from scilink.agents.sim_agents.fidelity_campaign import (
                predict_batch_with_local_calibration,
            )

            records = list(csv.DictReader(io.StringIO(pair_file.getvalue().decode("utf-8-sig"))))
            targets = list(csv.DictReader(io.StringIO(target_file.getvalue().decode("utf-8-sig"))))
            calibration, results = predict_batch_with_local_calibration(
                records, targets, low_method=low_method, high_method=high_method,
                observable=observable, units=units, geometry_protocol=geometry_protocol,
                state_signature=state_signature, extrapolation_margin=float(margin),
            )
        except Exception as exc:
            st.error(f"Batch prediction was not run: {exc}")
            return
        rows = [{
            "structure_id": r.structure_id, "value_low": r.value_low, "status": r.status,
            f"estimate ({units})": None if r.estimate is None else round(r.estimate, 4),
            "interval90_low": None if r.interval90 is None else round(r.interval90[0], 4),
            "interval90_high": None if r.interval90 is None else round(r.interval90[1], 4),
            "note": r.note,
        } for r in results]
        predicted = sum(r.status == "predicted" for r in results)
        st.write(f"{predicted} of {len(results)} structures predicted "
                 f"(calibration: {calibration.status}, grouped CV MAE "
                 f"{calibration.grouped_cv_mae:.3f} {units}).")
        for warning in calibration.warnings:
            st.caption(warning)
        st.dataframe(rows, use_container_width=True)
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        st.download_button("Download predictions (CSV)", data=out.getvalue(),
                           file_name="high_fidelity_batch_predictions.csv", mime="text/csv",
                           key="fidelity_batch_download")


def _render_lanthanide_proposal(structure_file, *, low_method, high_method, observable,
                                units, geometry, state_signature, budget) -> None:
    """Per-lanthanide reference-structure proposal for a rare-earth target."""
    if structure_file is None:
        return
    from scilink.agents.sim_agents.fidelity_campaign import (
        DEFAULT_EXTRA_ELEMENTS, LANTHANIDES, target_lanthanide, lanthanide_literature_note,
    )

    try:
        atoms = _read_uploaded_structure(structure_file)
    except Exception:
        return  # not a periodic structure: nothing to propose
    if not set(atoms.get_chemical_symbols()) & set(LANTHANIDES):
        return  # no lanthanide: this step does not apply
    try:
        lanthanide = target_lanthanide(atoms)
    except ValueError as exc:
        st.divider()
        st.subheader("Propose lanthanide reference structures")
        st.warning(str(exc))
        return
    st.divider()
    st.subheader(f"Propose {lanthanide} reference structures")
    st.caption(
        f"SciLink selects structures for a {lanthanide}-specific calibration: your target, "
        f"real QMOF MOFs containing {lanthanide}, and (if needed) QMOF MOFs of another "
        f"trivalent lanthanide with it swapped for {lanthanide}. It writes POSCARs; it does "
        "not run calculations."
    )
    note = lanthanide_literature_note(lanthanide)
    if note:
        st.info(note)
    c1, c2, c3 = st.columns(3)
    with c1:
        n_held_out = st.number_input("Held-out structures", min_value=1, max_value=5,
                                     value=3, key="fidelity_ln_held_out")
    with c2:
        max_atoms = st.number_input("Largest structure (atoms)", min_value=20, max_value=400,
                                    value=150, step=10, key="fidelity_ln_max_atoms")
    with c3:
        extra = st.text_input(
            "Other elements allowed", value=", ".join(sorted(DEFAULT_EXTRA_ELEMENTS)),
            key="fidelity_ln_extra_elements",
            help="Besides the target's elements and H/C/O. Widen only for chemistry you want to cover.",
        )
    include_substituted = st.checkbox(
        f"Allow lanthanide-swapped QMOF structures when real {lanthanide} MOFs run out "
        "(they must be relaxed first)", value=True, key="fidelity_ln_substituted",
    )
    anchor_file = st.file_uploader(
        f"Optional {lanthanide}2O3 crystal structure (measured gap known: checks the high-fidelity method)",
        type=["cif", "vasp", "poscar", "contcar"], key="fidelity_ln_anchor_upload",
    )
    if st.button("Propose reference structures", type="primary", key="fidelity_ln_propose"):
        try:
            from scilink.agents.sim_agents.fidelity_campaign import (
                build_lanthanide_candidate_pool, select_reference_structures,
            )
            from scilink.agents.sim_agents.fidelity_prediction import ensure_qmof_dataset

            anchor = _read_uploaded_structure(anchor_file) if anchor_file is not None else None
            with st.spinner("Screening QMOF for this lanthanide…"):
                dataset_path = ensure_qmof_dataset()
                pool = build_lanthanide_candidate_pool(
                    atoms, dataset_path, max_atoms=int(max_atoms),
                    include_substituted=include_substituted,
                    extra_elements={e.strip() for e in extra.split(",") if e.strip()},
                )
                proposal = select_reference_structures(
                    atoms, pool, budget=int(budget), n_held_out=int(n_held_out),
                    anchor=anchor, target_id=Path(structure_file.name).stem or "target",
                )
            st.session_state["fidelity_ln_proposal"] = {
                "proposal": proposal,
                "structure_sha256": hashlib.sha256(structure_file.getvalue()).hexdigest(),
            }
        except Exception as exc:
            st.error(f"No proposal was made: {exc}")
    entry = st.session_state.get("fidelity_ln_proposal")
    if not entry or entry["structure_sha256"] != hashlib.sha256(structure_file.getvalue()).hexdigest():
        return
    proposal = entry["proposal"]
    st.write(f"{len(proposal.slots)} structures selected from {proposal.pool_size} candidates.")
    st.dataframe([{
        "structure": s.candidate.candidate_id, "role": s.role, "source": s.candidate.source,
        "atoms": len(s.candidate.atoms),
        "relax first": "yes" if s.candidate.needs_relaxation else "no",
        "QMOF HSE06, f-in-core (eV)": (None if s.candidate.qmof_hse06_ev is None
                                       else round(s.candidate.qmof_hse06_ev, 3)),
        "why": s.reason,
    } for s in proposal.slots], use_container_width=True)
    for warning in proposal.warnings:
        st.warning(warning)
    from scilink.agents.sim_agents.fidelity_campaign import proposal_zip_bytes

    st.download_button(
        "Download POSCARs, manifest and results template (zip)",
        data=proposal_zip_bytes(
            proposal, low_method=low_method or "low-fidelity method",
            high_method=high_method or "high-fidelity method",
            observable=observable or "band gap", units=units or "eV",
            geometry_protocol=geometry or "same low-fidelity-relaxed geometry at both levels",
            state_signature="" if state_signature in ("", "none specified") else state_signature,
        ),
        file_name=f"{proposal.lanthanide}_reference_proposal.zip", mime="application/zip",
        key="fidelity_ln_download",
    )


def _read_uploaded_structure(upload, require_periodic: bool = True):
    from ase.io import read

    suffix = Path(upload.name).suffix.lower()
    fmt = {
        ".cif": "cif",
        ".xyz": "xyz",
        ".extxyz": "extxyz",
        ".vasp": "vasp",
        ".poscar": "vasp",
        ".contcar": "vasp",
    }.get(suffix, "vasp")
    try:
        atoms = read(io.BytesIO(upload.getvalue()), format=fmt)
    except Exception as exc:
        raise ValueError(f"Could not read {upload.name} as a periodic structure: {exc}") from exc
    if len(atoms) == 0:
        raise ValueError("The uploaded structure contains no atoms.")
    if require_periodic and not all(atoms.pbc):
        raise ValueError("QMOF prediction requires a 3D-periodic structure.")
    if require_periodic and (
        not math.isfinite(float(atoms.get_volume())) or atoms.get_volume() <= 0
    ):
        raise ValueError("The uploaded structure has no valid periodic cell volume.")
    return atoms


def _render_prediction(result) -> None:
    from scilink.agents.sim_agents.fidelity_prediction import FidelityPrediction

    if not isinstance(result, FidelityPrediction):
        st.warning("A prior fidelity result could not be restored; run the assessment again.")
        return

    st.markdown("### Prediction review")
    if result.status == "exact_reference" and result.estimate_ev is not None:
        st.success(
            "Exact QMOF paired reference found: "
            f"**HSE06 band gap = {result.estimate_ev:.3f} eV**"
        )
        rows = ", ".join(str(row) for row in result.reference_row_indices)
        st.caption(
            f"QMOF v18 row(s): {rows}. This is a stored paired result, "
            "not a model estimate; no prediction interval is applicable."
        )
    elif result.estimate_ev is not None and result.status == "supported":
        st.success(f"Estimated HSE06//PBE-D3(BJ) band gap: **{result.estimate_ev:.3f} eV**")
    if result.blind_reference_ev is not None:
        line = (f"Blind test — QMOF's stored HSE06, hidden from the model: "
                f"**{result.blind_reference_ev:.3f} eV** "
                f"({result.blind_excluded_rows} QMOF MOF(s) left out of training).")
        if result.estimate_ev is not None and result.interval90_ev is not None:
            error = result.estimate_ev - result.blind_reference_ev
            inside = result.interval90_ev[0] <= result.blind_reference_ev <= result.interval90_ev[1]
            line += (f" Prediction error **{error:+.3f} eV**; the stored value is "
                     f"{'inside' if inside else 'outside'} the 90% error bar.")
        st.info(line)
    else:
        st.warning(f"No numeric estimate is reported: validation status `{result.status}`.")
    if result.interval90_ev:
        st.write(
            "Empirical 90th-percentile grouped-CV error interval: "
            f"**[{result.interval90_ev[0]:.3f}, {result.interval90_ev[1]:.3f}] eV** "
            f"(from {result.interval_basis})"
        )
    if result.status != "exact_reference":
        st.caption(_spin_summary(result))
    if result.grouped_cv_mae_ev is not None:
        metric_cols = st.columns(3)
        metric_cols[0].metric("Grouped-CV MAE", f"{result.grouped_cv_mae_ev:.3f} eV")
        metric_cols[1].metric(
            "Mean-delta baseline MAE", f"{result.mean_delta_baseline_mae_ev:.3f} eV"
        )
        metric_cols[2].metric("Grouped-CV R²", f"{result.grouped_cv_r2:.3f}")
    relevant_elements = result.target_elements
    pair_details = ", ".join(
        f"{element}: {result.element_pair_counts.get(element, 0)} paired rows"
        + (
            f", {result.element_cv_mae_ev[element]:.3f} eV element-subset CV MAE"
            if element in result.element_cv_mae_ev else ""
        )
        for element in relevant_elements
    )
    distance_note = (
        f"Feature-space neighbor distance: {result.target_neighbor_distance:.3f} "
        f"(training 95th percentile {result.training_neighbor_distance_p95:.3f})."
        if result.target_neighbor_distance is not None else ""
    )
    st.caption(
        f"Source: {result.dataset_source}; {result.rare_earth_pair_count} "
        "rare-earth-containing paired rows overall. Target-element coverage: "
        f"{pair_details}. {distance_note}"
    )
    for warning in result.warnings:
        st.warning(warning)

    report = _prediction_report(result)
    st.download_button(
        "Download prediction and provenance report",
        data=report,
        file_name="high_fidelity_prediction_report.md",
        mime="text/markdown",
        key="download_fidelity_report",
    )


def _spin_summary(result) -> str:
    if result.target_open_shell is None:
        state = "not given"
    else:
        state = "open-shell" if result.target_open_shell else "closed-shell"
    moment = ("" if result.target_net_magmom is None
              else f" ({result.target_net_magmom:.3f} μB)")
    text = f"Spin state of the PBE result: {state}{moment}."
    if result.open_shell_analog_counts is not None:
        counts = ", ".join(
            f"{metal}: {count}" for metal, count in result.open_shell_analog_counts.items()
        ) or "no spin-carrying metals"
        text += f" Open-shell QMOF analogs by metal: {counts}."
    return text


def _prediction_report(result) -> str:
    low_gap = st.session_state.get("fidelity_prediction_low_gap", "unknown")
    structure_name = st.session_state.get("fidelity_prediction_structure", "unknown")
    estimate = (
        f"{result.estimate_ev:.6f} eV"
        if result.estimate_ev is not None else "withheld after validation checks"
    )
    estimate_label = (
        "Stored paired QMOF HSE06 reference"
        if result.status == "exact_reference" else "Estimated high-fidelity value"
    )
    interval = (
        f"[{result.interval90_ev[0]:.6f}, {result.interval90_ev[1]:.6f}] eV"
        if result.interval90_ev is not None else "not reported"
    )
    warnings = "\n".join(f"- {item}" for item in result.warnings) or "- None"
    def metric(value, pattern):
        return pattern.format(value) if value is not None else "not applicable"

    return f"""# High-fidelity prediction report

## Request

- Target structure file: `{structure_name}`
- Low-fidelity method/value: PBE-D3(BJ), {low_gap} eV
- Target method/property: HSE06//PBE-D3(BJ), band gap
- Paired dataset: {result.dataset_source}
- Dataset license: CC BY 4.0
- Dataset documentation: https://huggingface.co/datasets/materials-toolkits/qmof
- Dataset file SHA-256: `{result.dataset_sha256}`

## Result

- Status: `{result.status}`
- {estimate_label}: {estimate}
- Empirical grouped-CV error interval: {interval}
- Interval basis: {result.interval_basis}
- Blind test (stored QMOF HSE06 hidden from training): {metric(result.blind_reference_ev, '{:.6f} eV')}
- {_spin_summary(result)}
- Grouped-CV MAE: {metric(result.grouped_cv_mae_ev, '{:.6f} eV')}
- Mean-delta baseline MAE: {metric(result.mean_delta_baseline_mae_ev, '{:.6f} eV')}
- Grouped-CV R²: {metric(result.grouped_cv_r2, '{:.6f}')}
- Rare-earth-containing paired rows: {result.rare_earth_pair_count}
- Target elements: {', '.join(result.target_elements)}
- Target element paired-row counts: {result.element_pair_counts}
- Target rare-earth element-subset grouped-CV MAE (eV): {result.element_cv_mae_ev}
- Target nearest-neighbor distance: {metric(result.target_neighbor_distance, '{:.6f}')}
- Training nearest-neighbor distance 95th percentile: {metric(result.training_neighbor_distance_p95, '{:.6f}')}
- Exact QMOF row index/indices: {', '.join(map(str, result.reference_row_indices)) or 'none'}

## Limitations and warnings

{warnings}

The interval is based on grouped cross-validation residuals; it is an empirical
error range, not a guarantee of target-specific coverage. The model predicts a
functional correction from the PBE gap, the PBE net magnetic moment, elemental
fractions, atom count, and unit-cell descriptors. It does not encode local
coordination or MOF topology
and does not replace a direct high-fidelity calculation.
"""
