# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ADK FunctionTools for staged AlphaFold 3 execution and confidence analysis.

Covers `docs/performance.md` (staged data-pipeline vs inference-only workflows,
MSA reuse across ligands/dimers) and `docs/output.md` (GCS output hierarchy,
pTM/ipTM/pLDDT/PAE/chain-pair metrics, multi-seed ranking, chirality caveats).
"""

from __future__ import annotations

import json
from typing import Any

from google.adk.tools import ToolContext

from app.af3_validation import (
    build_af3_input,
    interpret_confidence_summary,
    validate_af3_input,
    validate_request_parameters,
)
from app.gcs_and_endpoint import (
    build_default_output_dir,
    download_gcs_artifact_locally,
    list_gcs_prefix,
    predict_vertex_endpoint,
    read_gcs_text_object,
)


def _parse_json_str(raw: str, field_name: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in '{field_name}': {exc}") from exc


def submit_af3_prediction(
    input_json: str,
    output_dir: str,
    run_data_pipeline: bool,
    run_inference: bool,
    num_recycles: int,
    num_diffusion_samples: int,
    extra_parameters_json: str,
    user_confirmed: bool,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Submits an AlphaFold 3 prediction job to the Vertex AI Dedicated Endpoint.

    Enforces a mandatory human-in-the-loop confirmation gate (user_confirmed=True)
    because live GPU predictions run for up to 60 minutes on H100 GPUs. Supports
    all three execution stages from docs/performance.md:
      - End-to-End: run_data_pipeline=True, run_inference=True
      - Stage 1 (MSA & Templates only): run_data_pipeline=True, run_inference=False
      - Stage 2 (Inference only on pre-computed MSA): run_data_pipeline=False, run_inference=True

    Args:
        input_json: AlphaFold 3 v4 JSON string, or "" to use the validated input
            stored in session state.
        output_dir: Destination gs://<ALLOWED_BUCKET>/... directory, or "" to
            auto-generate a unique UTC-timestamped output subdirectory.
        run_data_pipeline: Whether to run Jackhmmer/Nhmmer genetic search and templates.
        run_inference: Whether to run neural network featurisation and diffusion inference.
        num_recycles: Number of trunk recycles (standard default is 10).
        num_diffusion_samples: Number of diffusion samples per seed (standard default is 5).
        extra_parameters_json: Optional JSON dict string for advanced parameters
            (max_template_date, conformer_max_iterations, resolve_msa_overlaps,
            fix_standalone_glycans, flash_attention_implementation,
            save_embeddings, save_distogram, compress_large_output_files,
            force_output_dir), or "" if none.
        user_confirmed: Must be True ONLY after the user has explicitly approved
            the job summary, output directory, and GPU runtime/cost estimate.

    Returns:
        Dictionary with prediction summary metrics, GCS output_dir, elapsed time,
        or structured confirmation_required / HTTP remediation details.
    """
    if not user_confirmed:
        return {
            "status": "confirmation_required",
            "error": (
                "Execution halted: user_confirmed must be True after explicit user approval."
            ),
        }

    if input_json.strip():
        try:
            payload = _parse_json_str(input_json, "input_json")
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
    else:
        payload = tool_context.state.get("af3_current_input")
        if not payload:
            return {
                "status": "error",
                "error": "No input_json provided and no af3_current_input in session state.",
            }

    extra_params: dict[str, Any] = {}
    if extra_parameters_json.strip():
        try:
            parsed_extra = _parse_json_str(
                extra_parameters_json, "extra_parameters_json"
            )
            if not isinstance(parsed_extra, dict):
                return {
                    "status": "error",
                    "error": "extra_parameters_json must be a JSON object.",
                }
            extra_params = parsed_extra
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}

    try:
        resolved_output_dir = (
            output_dir.strip()
            if output_dir.strip()
            else build_default_output_dir(str(payload.get("name", "af3_job")))
        )
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}

    params: dict[str, Any] = {
        **extra_params,
        "output_dir": resolved_output_dir,
        "dry_run": False,
        "run_data_pipeline": run_data_pipeline,
        "run_inference": run_inference,
        "num_recycles": num_recycles,
        "num_diffusion_samples": num_diffusion_samples,
    }

    param_errors, param_warnings = validate_request_parameters(params)
    if param_errors:
        return {
            "status": "validation_failed",
            "errors": param_errors,
            "warnings": param_warnings,
        }

    input_validation = validate_af3_input(
        payload,
        run_data_pipeline=run_data_pipeline,
        resolve_msa_overlaps=params.get("resolve_msa_overlaps"),
    )
    if not input_validation["valid"]:
        return {
            "status": "validation_failed",
            "errors": input_validation["errors"],
            "warnings": input_validation["warnings"],
        }

    resp = predict_vertex_endpoint(af3_input=payload, parameters=params)
    if resp.get("status") == "success":
        tool_context.state["af3_last_output_dir"] = resolved_output_dir
        tool_context.state["af3_last_prediction"] = resp
    return {
        **resp,
        "output_dir": resolved_output_dir,
        "parameter_warnings": param_warnings,
        "input_warnings": input_validation["warnings"],
    }


def prepare_reusable_msa_job(
    data_json_gcs_uri: str,
    new_job_name: str,
    extra_sequences_json: str,
    model_seeds: list[int],
    bonded_atom_pairs_json: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Builds a Stage-2 inference-only input JSON reusing a Stage-1 *_data.json MSA.

    Implements the docs/performance.md 'Pre-computing and reusing MSA and templates'
    pattern: loads an augmented *_data.json produced by an earlier run
    (run_inference=False or full E2E), keeps all pre-computed unpairedMsa,
    pairedMsa, and templates intact, appends new ligands/partner chains, updates
    job name and seeds, and saves the ready-to-run Stage-2 JSON in session state.

    Args:
        data_json_gcs_uri: GCS URI to an existing *_data.json file in an allow-listed bucket.
        new_job_name: Name for the new Stage-2 screening/inference job.
        extra_sequences_json: JSON array string of additional entities (e.g. new
            SMILES/CCD ligands or candidate partner chains) to append, or "" if none.
        model_seeds: Deterministic integer seeds for the new inference run, e.g. [1, 2].
        bonded_atom_pairs_json: Optional covalent bond JSON array string, or "" if none.

    Returns:
        Dictionary with the assembled Stage-2 AF3 v4 input JSON, validation report,
        and recommended run_data_pipeline setting.
    """
    try:
        raw_text = read_gcs_text_object(data_json_gcs_uri)
        base_data = _parse_json_str(raw_text, "data_json_gcs_uri")
        if not isinstance(base_data, dict):
            return {
                "status": "error",
                "error": "Loaded *_data.json is not a JSON object.",
            }
        extra_seqs = (
            _parse_json_str(extra_sequences_json, "extra_sequences_json")
            if extra_sequences_json.strip()
            else []
        )
        if not isinstance(extra_seqs, list):
            return {
                "status": "error",
                "error": "extra_sequences_json must be a JSON array.",
            }
        bonds = (
            _parse_json_str(bonded_atom_pairs_json, "bonded_atom_pairs_json")
            if bonded_atom_pairs_json.strip()
            else base_data.get("bondedAtomPairs")
        )
    except (ValueError, PermissionError, FileNotFoundError) as exc:
        return {"status": "error", "error": str(exc)}

    combined_sequences = list(base_data.get("sequences") or []) + extra_seqs

    # Determine whether any newly added polymer chain lacks pre-computed MSA
    needs_pipeline_for_new_chains = any(
        (
            "protein" in entry
            and entry["protein"].get("unpairedMsa") is None
            and entry["protein"].get("unpairedMsaPath") is None
        )
        or (
            "rna" in entry
            and entry["rna"].get("unpairedMsa") is None
            and entry["rna"].get("unpairedMsaPath") is None
        )
        for entry in extra_seqs
        if isinstance(entry, dict)
    )

    stage2_payload = build_af3_input(
        job_name=new_job_name,
        sequences=combined_sequences,
        model_seeds=model_seeds,
        bonded_atom_pairs=bonds,
        user_ccd=str(base_data.get("userCCD") or ""),
        user_ccd_path=str(base_data.get("userCCDPath") or ""),
        version=4,
    )
    recommended_run_data_pipeline = needs_pipeline_for_new_chains
    validation = validate_af3_input(
        stage2_payload, run_data_pipeline=recommended_run_data_pipeline
    )

    tool_context.state["af3_current_input"] = stage2_payload
    tool_context.state["af3_last_validation"] = validation

    return {
        "status": "success" if validation["valid"] else "validation_failed",
        "source_data_json": data_json_gcs_uri,
        "recommended_run_data_pipeline": recommended_run_data_pipeline,
        "note": (
            "New polymer chain(s) lack pre-computed MSA; run_data_pipeline=True will "
            "compute MSA only for the new chains while reusing fixed chains."
            if needs_pipeline_for_new_chains
            else "All polymer chains have pre-computed MSA/templates; set "
            "run_data_pipeline=False for fast inference-only execution."
        ),
        "af3_input": stage2_payload,
        "validation": validation,
    }


def list_af3_outputs(
    output_dir_uri: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Lists all AlphaFold 3 output artifacts inside a GCS output directory.

    Categorizes files per docs/output.md: top-ranked mmCIF structure, summary
    confidences JSON, full confidences JSON, ranking_scores.csv, augmented
    *_data.json, per-seed/sample subdirectories, and optional distogram/embeddings.

    Args:
        output_dir_uri: GCS directory URI (gs://<ALLOWED_BUCKET>/...), or "" to
            inspect the most recent output_dir stored in session state.

    Returns:
        Dictionary with categorized artifact URIs and total object count.
    """
    target_uri = output_dir_uri.strip() or str(
        tool_context.state.get("af3_last_output_dir") or ""
    )
    if not target_uri:
        return {
            "status": "error",
            "error": "No output_dir_uri supplied and no recent output_dir in session state.",
        }

    try:
        objects = list_gcs_prefix(target_uri)
    except (ValueError, PermissionError) as exc:
        return {"status": "error", "error": str(exc)}

    categories: dict[str, list[str]] = {
        "top_level_cif": [],
        "summary_confidences": [],
        "full_confidences": [],
        "ranking_scores": [],
        "data_json": [],
        "sample_files": [],
        "embeddings_or_distogram": [],
        "other": [],
    }
    for obj in objects:
        rel = obj["name"]
        uri = obj["uri"]
        if "seed-" in rel and "_sample-" in rel:
            categories["sample_files"].append(uri)
        elif rel.endswith("ranking_scores.csv"):
            categories["ranking_scores"].append(uri)
        elif rel.endswith("_summary_confidences.json") or rel.endswith(
            "_summary_confidences.json.zst"
        ):
            categories["summary_confidences"].append(uri)
        elif rel.endswith("_confidences.json") or rel.endswith("_confidences.json.zst"):
            categories["full_confidences"].append(uri)
        elif rel.endswith("_model.cif") or rel.endswith("_model.cif.zst"):
            categories["top_level_cif"].append(uri)
        elif rel.endswith("_data.json") or rel.endswith("_data.json.zst"):
            categories["data_json"].append(uri)
        elif rel.endswith(".npz"):
            categories["embeddings_or_distogram"].append(uri)
        else:
            categories["other"].append(uri)

    tool_context.state["af3_last_output_dir"] = target_uri
    return {
        "status": "success",
        "output_dir": target_uri,
        "total_objects": len(objects),
        "artifacts": categories,
    }


def analyze_confidence_metrics(
    output_dir_uri: str,
    focus_chain_a: str,
    focus_chain_b: str,
    include_full_plddt: bool,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Reads and interprets AlphaFold 3 confidence metrics and multi-sample rankings.

    Loads *_summary_confidences.json, ranking_scores.csv, and optionally
    *_confidences.json from GCS and evaluates pTM, ipTM (>0.8 confident,
    0.6-0.8 gray zone, <0.6 likely failed), ranking_score, has_clash,
    fraction_disordered, chain_ptm, chain_iptm, chain_pair_iptm,
    chain_pair_pae_min, pLDDT summary stats, and ligand chirality caveats.

    Args:
        output_dir_uri: GCS directory URI (gs://<ALLOWED_BUCKET>/...), or "" to
            analyze the most recent output_dir in session state.
        focus_chain_a: Optional first chain ID for interface focus (e.g. 'H'), or "".
        focus_chain_b: Optional second chain ID for interface focus (e.g. 'A'), or "".
        include_full_plddt: If True, also parses *_confidences.json for atom pLDDT
            summary statistics (skipped if file exceeds 50 MB safety cap).

    Returns:
        Dictionary with structured scientific quality assessment and rankings.
    """
    target_uri = output_dir_uri.strip() or str(
        tool_context.state.get("af3_last_output_dir") or ""
    )
    if not target_uri:
        return {
            "status": "error",
            "error": "No output_dir_uri supplied and no recent output_dir in session state.",
        }

    try:
        objects = list_gcs_prefix(target_uri)
    except (ValueError, PermissionError) as exc:
        return {"status": "error", "error": str(exc)}

    summary_uri = next(
        (
            o["uri"]
            for o in objects
            if o["name"].endswith("_summary_confidences.json")
            and "seed-" not in o["name"]
        ),
        None,
    )
    ranking_uri = next(
        (o["uri"] for o in objects if o["name"].endswith("ranking_scores.csv")),
        None,
    )
    full_conf_uri = next(
        (
            o["uri"]
            for o in objects
            if o["name"].endswith("_confidences.json")
            and "_summary_confidences" not in o["name"]
            and "seed-" not in o["name"]
        ),
        None,
    )

    if not summary_uri:
        return {
            "status": "not_found",
            "error": (
                f"No top-level *_summary_confidences.json found under '{target_uri}'. "
                "If this was a Stage-1 (run_inference=False) run, only *_data.json is generated."
            ),
            "total_objects": len(objects),
        }

    try:
        summary_data = json.loads(read_gcs_text_object(summary_uri))
        ranking_csv = read_gcs_text_object(ranking_uri) if ranking_uri else ""
        full_conf_data = None
        if include_full_plddt and full_conf_uri:
            full_conf_data = json.loads(read_gcs_text_object(full_conf_uri))
    except (ValueError, PermissionError, FileNotFoundError) as exc:
        return {"status": "error", "error": str(exc)}

    focus_pair = (
        (focus_chain_a.strip(), focus_chain_b.strip())
        if focus_chain_a.strip() and focus_chain_b.strip()
        else None
    )

    analysis = interpret_confidence_summary(
        summary=summary_data,
        ranking_csv_text=ranking_csv,
        full_confidences=full_conf_data,
        focus_chain_pair=focus_pair,
    )
    return {
        "status": "success",
        "output_dir": target_uri,
        "summary_uri": summary_uri,
        "ranking_uri": ranking_uri,
        "analysis": analysis,
    }


def download_structure_artifact(
    gcs_uri: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Safely downloads a predicted structure or summary artifact to ./downloads/.

    Enforces bucket allow-listing, extension allow-listing (.cif, .json, .csv,
    .a3m, .zst, .md), confined local directory containment, and a 50 MB size cap.

    Args:
        gcs_uri: Full GCS URI of the artifact to download (gs://<ALLOWED_BUCKET>/...).

    Returns:
        Dictionary with local_path, size_bytes, and visualization commands for
        PyMOL / ChimeraX / Mol*.
    """
    try:
        result = download_gcs_artifact_locally(gcs_uri)
    except (ValueError, PermissionError, FileNotFoundError) as exc:
        return {"status": "error", "error": str(exc)}

    tool_context.state["af3_last_downloaded_file"] = result["local_path"]
    return {
        **result,
        "visualization_tips": (
            "Open the downloaded .cif file in Mol* (https://molstar.org/viewer/), "
            "UCSF ChimeraX, or PyMOL. Color by B-factor column to visualize per-atom pLDDT."
        ),
    }
