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

"""ADK FunctionTools for AlphaFold 3 input design, validation, conversion, and preflight.

Covers the complete specification in `google-deepmind/alphafold3/docs/input.md`.
All tool signatures avoid default parameter values and complex union types for
maximum compatibility with Vertex AI Gemini FunctionDeclarations.
"""

from __future__ import annotations

import json
from typing import Any

from google.adk.tools import ToolContext

from app.af3_validation import (
    build_af3_input,
    convert_alphafold_server_to_af3,
    validate_af3_input,
)
from app.gcs_and_endpoint import predict_vertex_endpoint, upload_text_to_gcs


def _parse_json_str(raw: str, field_name: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in '{field_name}': {exc}") from exc


def build_af3_input_json(
    job_name: str,
    sequences_json: str,
    model_seeds: list[int],
    bonded_atom_pairs_json: str,
    user_ccd: str,
    user_ccd_path: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Builds and validates a canonical AlphaFold 3 v4 input JSON payload.

    Supports proteins (single or homomer list id, modifications, custom
    unpairedMsa/pairedMsa or *Path, structural templates), RNA (A/C/G/U,
    modifications, unpairedMsa), DNA (A/C/G/T, modifications), ligands and ions
    (ccdCodes or SMILES), covalent bondedAtomPairs (covalent inhibitors and
    branched multi-CCD glycans), and custom userCCD/userCCDPath definitions.
    Saves the built payload to session state for downstream dry-run or execution.

    Args:
        job_name: Descriptive job name used to name output files.
        sequences_json: JSON array string of AF3 entity objects, e.g.
            '[{"protein": {"id": "A", "sequence": "MQIFVK..."}}, {"ligand": {"id": "B", "ccdCodes": ["MG"]}}]'.
        model_seeds: Non-empty list of deterministic integer seeds, e.g. [1] or [1, 2].
        bonded_atom_pairs_json: JSON array string of covalent atom pairs
            '[[["A", 145, "SG"], ["L", 1, "C04"]]]', or "" if no covalent bonds.
        user_ccd: Inline custom CCD mmCIF string, or "" if unused.
        user_ccd_path: GCS URI (gs://...) to custom CCD mmCIF file, or "" if unused.

    Returns:
        Dictionary containing status, built af3_input dict, and static validation report.
    """
    try:
        sequences = _parse_json_str(sequences_json, "sequences_json")
        bonds = (
            _parse_json_str(bonded_atom_pairs_json, "bonded_atom_pairs_json")
            if bonded_atom_pairs_json.strip()
            else None
        )
        payload = build_af3_input(
            job_name=job_name,
            sequences=sequences,
            model_seeds=model_seeds,
            bonded_atom_pairs=bonds,
            user_ccd=user_ccd.strip(),
            user_ccd_path=user_ccd_path.strip(),
            version=4,
        )
    except (ValueError, TypeError) as exc:
        return {"status": "error", "error": str(exc)}

    validation = validate_af3_input(payload, run_data_pipeline=True)
    tool_context.state["af3_current_input"] = payload
    tool_context.state["af3_last_validation"] = validation

    return {
        "status": "success" if validation["valid"] else "validation_failed",
        "af3_input": payload,
        "validation": validation,
    }


def validate_af3_input_and_budget(
    input_json: str,
    run_data_pipeline: bool,
    resolve_msa_overlaps: bool,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Validates an AlphaFold 3 JSON input and checks H100 token & 8 MB payload budgets.

    Checks all docs/input.md invariants: unique chain IDs, valid AA/RNA/DNA
    alphabets, mutual exclusivity of ccdCodes vs smiles and inline vs *Path
    fields, protein unpairedMsa/pairedMsa pairing symmetry, A3M rectangularity,
    template index bounds, covalent bond validity (disallowing SMILES and
    polymer-polymer bonds), ketose O1 leaving-atom caveat, 8 MB REST payload
    size, and ~4,500 E2E / ~5,400 inference-only H100 biological token limits.

    Args:
        input_json: AlphaFold 3 JSON string to validate, or "" to validate the
            current input stored in session state.
        run_data_pipeline: Whether MSA/template search will run (True for E2E or
            Stage 1; False for pre-computed MSA inference-only Stage 2).
        resolve_msa_overlaps: Intended resolve_msa_overlaps flag (set False when
            providing manually paired unpairedMsa + empty pairedMsa).

    Returns:
        Dictionary with valid boolean, errors, warnings, payload_bytes, and token_budget.
    """
    if input_json.strip():
        try:
            payload = _parse_json_str(input_json, "input_json")
        except ValueError as exc:
            return {"status": "error", "valid": False, "errors": [str(exc)]}
    else:
        payload = tool_context.state.get("af3_current_input")
        if not payload:
            return {
                "status": "error",
                "valid": False,
                "errors": [
                    "No input_json provided and no af3_current_input found in session state."
                ],
            }

    report = validate_af3_input(
        payload,
        run_data_pipeline=run_data_pipeline,
        resolve_msa_overlaps=resolve_msa_overlaps,
    )
    tool_context.state["af3_current_input"] = payload
    tool_context.state["af3_last_validation"] = report
    return {"status": "success", **report}


def convert_alphafold_server_json(
    server_json_str: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Converts AlphaFold Server JSON (list format) into canonical AlphaFold 3 v4 JSON.

    Automatically assigns reverse-spreadsheet chain IDs (A..Z, AA, BA...),
    converts ion entities into ligand.ccdCodes, fills empty modelSeeds with a
    random seed, strips CCD_ prefixes, and flags unsupported Server glycans with
    instructions for modeling them via AF3 bondedAtomPairs.

    Args:
        server_json_str: Raw JSON string in AlphaFold Server top-level list format.

    Returns:
        Dictionary with converted_count, converted AF3 v4 jobs list, validation
        summary for the first job, and migration notes.
    """
    try:
        parsed = _parse_json_str(server_json_str, "server_json_str")
        result = convert_alphafold_server_to_af3(parsed)
    except (ValueError, KeyError, TypeError) as exc:
        return {"status": "error", "error": str(exc)}

    if result["jobs"]:
        first_job = result["jobs"][0]
        tool_context.state["af3_current_input"] = first_job
        first_validation = validate_af3_input(first_job, run_data_pipeline=True)
        tool_context.state["af3_last_validation"] = first_validation
        result["first_job_validation"] = first_validation

    return {"status": "success", **result}


def stage_input_asset_to_gcs(
    content: str,
    filename: str,
    subdir: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Stages a large input file (.a3m, .cif, custom CCD .cif, or .json) to GCS.

    Use this whenever an inline MSA, structural template, or custom CCD would
    push the REST request payload near or above Vertex AI's 8 MB limit. Returns
    a gs:// URI suitable for unpairedMsaPath, pairedMsaPath, mmcifPath, or
    userCCDPath.

    Args:
        content: Plain-text contents of the A3M, mmCIF, userCCD, or JSON asset.
        filename: Target filename with an allowed extension (.a3m, .cif, .json).
        subdir: Subdirectory slug inside the configured GCS bucket, e.g. 'precomputed_msa'.

    Returns:
        Dictionary containing status, gcs_uri, and bytes_uploaded.
    """
    try:
        result = upload_text_to_gcs(
            content=content,
            filename=filename,
            subdir=subdir or "af3_staged_inputs",
        )
    except (ValueError, PermissionError) as exc:
        return {"status": "error", "error": str(exc)}

    staged = list(tool_context.state.get("af3_staged_assets") or [])
    staged.append({"filename": filename, "gcs_uri": result["gcs_uri"]})
    tool_context.state["af3_staged_assets"] = staged
    return result


def dry_run_endpoint_preflight(
    input_json: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Runs a zero-GPU dry_run=True preflight check against the AlphaFold 3 endpoint.

    Validates endpoint connectivity, authentication, Dedicated Endpoint routing,
    and server-side AlphaFold 3 JSON schema acceptance in ~1-2 seconds without
    running MSA search or GPU inference. Note: dry_run=True does not check
    destination GCS bucket write permissions.

    Args:
        input_json: AlphaFold 3 v4 JSON string to preflight, or "" to use the
            latest input stored in session state.

    Returns:
        Dictionary with endpoint preflight status, static validation summary,
        and endpoint response or remediation guidance.
    """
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
                "error": "No input_json supplied and session has no built AF3 input.",
            }

    static_check = validate_af3_input(payload, run_data_pipeline=True)
    if not static_check["valid"]:
        return {
            "status": "validation_failed",
            "message": "Static validation failed before contacting endpoint.",
            "validation": static_check,
        }

    resp = predict_vertex_endpoint(
        af3_input=payload,
        parameters={"dry_run": True},
    )
    tool_context.state["af3_current_input"] = payload
    tool_context.state["af3_preflight_report"] = {
        "static_validation": static_check,
        "endpoint_response": resp,
    }
    return {
        "status": resp.get("status", "error"),
        "static_validation": static_check,
        "endpoint_response": resp,
    }
