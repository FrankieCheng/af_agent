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

"""Secure Vertex AI Dedicated Endpoint & GCS client wrapper for AlphaFold 3.

Security controls enforced here (per mandatory-secure-web-skills):
  - Fail-closed GCS bucket allow-list (`config.is_bucket_allowed`).
  - Strict GCS URI parsing rejecting `..`, backslashes, and control characters.
  - Strict local filesystem containment (`os.path.realpath` + trailing `os.sep`),
    extension allow-list, and download/upload size limits.
  - Sanitized error mapping so raw credentials/tokens are never surfaced.
  - Deterministic `AF3_MOCK_MODE=true` backend for zero-GPU local testing & eval.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from app.af3_validation import sanitize_job_name
from app.config import (
    ALLOWED_ARTIFACT_EXTENSIONS,
    ALLOWED_STAGING_EXTENSIONS,
    MAX_DOWNLOAD_BYTES,
    MAX_UPLOAD_BYTES,
    Af3PlatformConfig,
    get_config,
)

logger = logging.getLogger(__name__)

_GCS_URI_RE = re.compile(r"^gs://([a-z0-9][a-z0-9._-]{1,61}[a-z0-9])/(.*)$")

# In-memory mock GCS store used ONLY when AF3_MOCK_MODE=true
_MOCK_GCS_STORE: dict[str, bytes] = {}


def parse_and_validate_gcs_uri(
    uri: str,
    config: Af3PlatformConfig | None = None,
    allow_empty_object: bool = False,
) -> tuple[str, str]:
    """Parses a `gs://bucket/prefix` URI and enforces the bucket allow-list."""
    cfg = config or get_config()
    if not isinstance(uri, str) or not uri.strip():
        raise ValueError("GCS URI must be a non-empty string starting with 'gs://'.")
    cleaned = uri.strip()
    if any(ch in cleaned for ch in ("\x00", "\\", "\n", "\r")):
        raise ValueError("GCS URI contains disallowed control or backslash characters.")

    match = _GCS_URI_RE.match(cleaned)
    if not match:
        raise ValueError(f"Invalid GCS URI format: '{cleaned}'. Expected gs://<bucket>/<path>.")

    bucket, obj_path = match.group(1), match.group(2)
    segments = [seg for seg in obj_path.split("/") if seg]
    if any(seg in {".", ".."} for seg in segments):
        raise ValueError("GCS URI must not contain path traversal segments ('.' or '..').")
    if not allow_empty_object and not segments:
        raise ValueError("GCS URI must include an object path or subdirectory prefix.")

    if not cfg.is_bucket_allowed(bucket):
        raise PermissionError(
            f"Bucket '{bucket}' is not in the configured AF3 allow-list "
            f"({list(cfg.allowed_buckets) or ['<none configured>']})."
        )
    return bucket, obj_path


def resolve_confined_local_path(
    base_dir: Path,
    filename: str,
    allowed_extensions: frozenset[str],
) -> Path:
    """Safely resolves a local file path strictly inside `base_dir`.

    Uses `os.path.basename` + `os.path.realpath` + trailing `os.sep` boundary
    check to prevent directory traversal and partial prefix bypasses.
    """
    if not filename or "\x00" in filename:
        raise ValueError("Filename must be non-empty and free of null bytes.")
    # Normalize Windows backslashes before taking basename
    safe_name = os.path.basename(filename.replace("\\", "/")).strip()
    if not safe_name or safe_name in {".", ".."}:
        raise ValueError(f"Invalid filename: '{filename}'.")

    suffix = Path(safe_name).suffix.lower()
    if suffix not in allowed_extensions:
        raise ValueError(
            f"File extension '{suffix}' is not allowed. "
            f"Allowed: {sorted(allowed_extensions)}."
        )

    base_dir.mkdir(parents=True, exist_ok=True)
    base_real = os.path.realpath(str(base_dir))
    target_real = os.path.realpath(os.path.join(base_real, safe_name))
    if not target_real.startswith(base_real + os.sep):
        raise PermissionError("Resolved file path escapes the confined directory.")
    return Path(target_real)


def build_default_output_dir(job_name: str, config: Af3PlatformConfig | None = None) -> str:
    """Creates a unique UTC-timestamped GCS output directory URI."""
    cfg = config or get_config()
    if not cfg.af3_output_bucket:
        raise ValueError(
            "AF3_OUTPUT_BUCKET is not configured. Set AF3_OUTPUT_BUCKET in .env "
            "or pass an explicit allow-listed output_dir."
        )
    slug = sanitize_job_name(job_name)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d_%H%M%S")
    return f"gs://{cfg.af3_output_bucket}/af3_runs/{slug}_{stamp}/"


def classify_endpoint_error(exc: Exception) -> dict[str, Any]:
    """Maps Vertex AI AlphaFold 3 HTTP status codes to actionable diagnostics."""
    msg = str(exc)
    lower = msg.lower()
    if "503" in lower or "loading msa" in lower or "service unavailable" in lower:
        code = 503
        remediation = (
            "Container is still staging ~327 GB sharded MSA databases onto Local SSD "
            "(typically 15-30 min on cold start). Wait and retry dry_run."
        )
    elif "429" in lower or "too many requests" in lower or "already working" in lower:
        code = 429
        remediation = (
            "Target AF3 replica is busy (concurrency = 1 per H100 replica). "
            "Serialize requests with exponential backoff or scale min_replica_count."
        )
    elif "403" in lower or "permission" in lower or "write access" in lower:
        code = 403
        remediation = (
            "Endpoint service account (default Tenant SA or BYOSA) lacks "
            "roles/storage.objectUser on output_dir, or Org Policy Domain Restricted "
            "Sharing blocked the grant. Check Cloud Storage Audit Logs for principalEmail."
        )
    elif "400" in lower or "contains files" in lower or "inference_only" in lower:
        code = 400
        remediation = (
            "Pre-check failed: output_dir is non-empty (use a fresh timestamped subdir "
            "or pass force_output_dir=True after confirming) or INFERENCE_ONLY mismatch."
        )
    elif "422" in lower or "unprocessable" in lower or "extra inputs" in lower:
        code = 422
        remediation = (
            "Payload schema validation failed: verify instances length == 1, "
            "AF3_PAYLOAD_STYLE ('top_level' vs 'nested'), sequence length, "
            "and YYYY-MM-DD max_template_date."
        )
    elif "504" in lower or "deadline" in lower or "timeout" in lower:
        code = 504
        remediation = (
            "Request timed out. Verify Dedicated Endpoint clientConnectionConfig."
            "inferenceTimeout is '3600s' and split complexes > 4,500 tokens into "
            "Stage 1 (run_inference=False) + Stage 2 (run_data_pipeline=False)."
        )
    else:
        code = 500
        remediation = (
            "Check Cloud Logging for resource.type='aiplatform.googleapis.com/Endpoint' "
            "to inspect container stderr."
        )
    # Truncate raw exception string to avoid leaking verbose stack internals
    safe_detail = msg[:400]
    return {
        "status": "error",
        "http_status": code,
        "error": safe_detail,
        "remediation": remediation,
    }


def _seed_mock_artifacts(
    output_dir: str,
    af3_input: dict[str, Any],
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """Populates realistic mock AF3 output artifacts in memory for local dev/eval."""
    prefix = output_dir.rstrip("/") + "/"
    slug = sanitize_job_name(str(af3_input.get("name", "mock_job")))
    seeds = af3_input.get("modelSeeds") or [1]
    num_samples = int(parameters.get("num_diffusion_samples") or 5)
    run_inference = parameters.get("run_inference", True)

    chain_ids: list[str] = []
    for entry in af3_input.get("sequences", []):
        if isinstance(entry, dict) and len(entry) == 1:
            spec = next(iter(entry.values()))
            raw_id = spec.get("id", "A")
            if isinstance(raw_id, list):
                chain_ids.extend(raw_id)
            else:
                chain_ids.append(str(raw_id))
    chain_ids = chain_ids or ["A"]

    # Always write Stage-1 augmented *_data.json
    data_payload = json.loads(json.dumps(af3_input))
    for entry in data_payload.get("sequences", []):
        if "protein" in entry:
            seq = entry["protein"].get("sequence", "")
            entry["protein"].setdefault("unpairedMsa", f">query\n{seq}\n")
            entry["protein"].setdefault("pairedMsa", "")
            entry["protein"].setdefault("templates", [])
    _MOCK_GCS_STORE[f"{prefix}{slug}_data.json"] = json.dumps(
        data_payload, indent=2
    ).encode("utf-8")

    if run_inference is False:
        return {"summary": {"name": af3_input.get("name")}, "output_dir": prefix}

    n = len(chain_ids)
    ptm_val = 0.89
    iptm_val = 0.84 if n > 1 else None
    ranking_val = round(
        (0.8 * (iptm_val or 0.0)) + (0.2 * ptm_val) + (0.5 * 0.04), 4
    )
    summary = {
        "ptm": ptm_val,
        "iptm": iptm_val,
        "fraction_disordered": 0.04,
        "has_clash": 0.0,
        "ranking_score": ranking_val,
        "chain_ids": chain_ids,
        "chain_ptm": [round(0.90 - 0.02 * i, 2) for i in range(n)],
        "chain_iptm": [round(0.84 - 0.01 * i, 2) for i in range(n)] if n > 1 else [0.0],
        "chain_pair_iptm": [
            [round(0.90 if i == j else 0.84, 2) for j in range(n)] for i in range(n)
        ],
        "chain_pair_pae_min": [
            [round(0.76 if i == j else 2.85, 2) for j in range(n)] for i in range(n)
        ],
    }

    confidences = {
        "atom_plddts": [92.4, 91.1, 88.7, 94.2, 86.5, 90.3, 93.0, 89.8],
        "pae": [[0.8, 2.5], [2.4, 0.9]],
        "contact_probs": [[1.0, 0.72], [0.72, 1.0]],
        "token_chain_ids": chain_ids,
        "atom_chain_ids": [chain_ids[0]] * 8,
    }

    csv_lines = ["seed,sample,ranking_score"]
    for s_idx, seed in enumerate(seeds):
        for sample in range(num_samples):
            score = round(ranking_val - 0.015 * sample - 0.01 * s_idx, 4)
            csv_lines.append(f"{seed},{sample},{score}")
            sub = f"{prefix}seed-{seed}_sample-{sample}/"
            _MOCK_GCS_STORE[f"{sub}{slug}_seed-{seed}_sample-{sample}_model.cif"] = (
                f"data_{slug}_s{seed}_{sample}\n# Mock mmCIF output\n".encode()
            )
            _MOCK_GCS_STORE[
                f"{sub}{slug}_seed-{seed}_sample-{sample}_summary_confidences.json"
            ] = json.dumps({**summary, "ranking_score": score}, indent=2).encode("utf-8")

    _MOCK_GCS_STORE[f"{prefix}{slug}_model.cif"] = (
        f"data_{slug}\n# Mock top-ranked AlphaFold 3 mmCIF\n".encode()
    )
    _MOCK_GCS_STORE[f"{prefix}{slug}_summary_confidences.json"] = json.dumps(
        summary, indent=2
    ).encode("utf-8")
    _MOCK_GCS_STORE[f"{prefix}{slug}_confidences.json"] = json.dumps(
        confidences, indent=2
    ).encode("utf-8")
    _MOCK_GCS_STORE[f"{prefix}ranking_scores.csv"] = "\n".join(csv_lines).encode(
        "utf-8"
    )
    if parameters.get("save_distogram"):
        _MOCK_GCS_STORE[f"{prefix}seed-{seeds[0]}_distogram/distogram.npz"] = b"PK\x03\x04mock"
    if parameters.get("save_embeddings"):
        _MOCK_GCS_STORE[f"{prefix}seed-{seeds[0]}_embeddings/embeddings.npz"] = b"PK\x03\x04mock"

    return {"summary": summary, "output_dir": prefix}


_DEMO_MOCK_PREFIX = "sample_ubiquitin_complex"


def _maybe_seed_demo_mock_prefix(
    bucket_name: str,
    obj_or_prefix: str,
    cfg: Af3PlatformConfig,
) -> None:
    """Seeds a realistic demo mock run on demand when accessing sample_ubiquitin_complex."""
    if not cfg.mock_mode:
        return
    normalized = obj_or_prefix.strip("/")
    if normalized != _DEMO_MOCK_PREFIX and not normalized.startswith(
        f"{_DEMO_MOCK_PREFIX}/"
    ):
        return
    demo_dir = f"gs://{bucket_name}/{_DEMO_MOCK_PREFIX}/"
    if any(k.startswith(demo_dir) for k in _MOCK_GCS_STORE):
        return
    demo_input = {
        "name": "ubiquitin_complex",
        "modelSeeds": [1, 2],
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": (
                        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIF"
                        "AGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
                    ),
                }
            },
            {"ligand": {"id": "B", "ccdCodes": ["MG"]}},
            {"ligand": {"id": "C", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"}},
        ],
        "dialect": "alphafold3",
        "version": 4,
    }
    _seed_mock_artifacts(
        demo_dir,
        demo_input,
        {"num_diffusion_samples": 3, "run_inference": True},
    )


def predict_vertex_endpoint(
    af3_input: dict[str, Any],
    parameters: dict[str, Any],
    config: Af3PlatformConfig | None = None,
) -> dict[str, Any]:
    """Calls the configured Vertex AI Dedicated Endpoint (or deterministic mock)."""
    cfg = config or get_config()
    is_dry_run = bool(parameters.get("dry_run", False))

    if cfg.mock_mode:
        if is_dry_run:
            return {
                "status": "success",
                "mode": "mock",
                "dry_run": True,
                "elapsed_seconds": 0.12,
                "predictions": [],
                "message": "Mock dry_run validation succeeded (0 GPU cost).",
            }
        out_dir = parameters.get("output_dir")
        if out_dir:
            parse_and_validate_gcs_uri(out_dir, cfg, allow_empty_object=False)
            pred = _seed_mock_artifacts(out_dir, af3_input, parameters)
        else:
            pred = {
                "summary": {
                    "ptm": 0.89,
                    "iptm": 0.84,
                    "fraction_disordered": 0.04,
                    "has_clash": 0.0,
                    "ranking_score": 0.87,
                },
                "output_dir": None,
            }
        return {
            "status": "success",
            "mode": "mock",
            "dry_run": False,
            "elapsed_seconds": 1.5,
            "predictions": [pred],
        }

    # Live Vertex AI Dedicated Endpoint invocation
    if not cfg.af3_project_id or not cfg.af3_endpoint_id:
        return {
            "status": "error",
            "error": (
                "AF3_PROJECT_ID and AF3_ENDPOINT_ID must be set in .env when "
                "AF3_MOCK_MODE is false."
            ),
            "remediation": (
                "Configure AF3_PROJECT_ID, AF3_ENDPOINT_REGION, AF3_ENDPOINT_ID, "
                "and AF3_OUTPUT_BUCKET in .env, or set AF3_MOCK_MODE=true for offline testing."
            ),
        }

    if parameters.get("output_dir"):
        parse_and_validate_gcs_uri(parameters["output_dir"], cfg)

    try:
        from google.cloud import aiplatform

        aiplatform.init(project=cfg.af3_project_id, location=cfg.af3_endpoint_region)
        endpoint = aiplatform.Endpoint(cfg.af3_endpoint_id)

        timeout_sec = cfg.dry_run_timeout_sec if is_dry_run else cfg.endpoint_timeout_sec
        t0 = time.monotonic()

        if cfg.payload_style == "nested":
            instance_with_params = {**af3_input, "parameters": parameters}
            resp = endpoint.predict(
                instances=[instance_with_params],
                use_dedicated_endpoint=True,
                timeout=timeout_sec,
            )
        else:
            resp = endpoint.predict(
                instances=[af3_input],
                parameters=parameters,
                use_dedicated_endpoint=True,
                timeout=timeout_sec,
            )

        elapsed = round(time.monotonic() - t0, 2)
        return {
            "status": "success",
            "mode": "live_vertex_dedicated_endpoint",
            "dry_run": is_dry_run,
            "elapsed_seconds": elapsed,
            "endpoint_id": cfg.af3_endpoint_id,
            "region": cfg.af3_endpoint_region,
            "predictions": list(resp.predictions or []),
        }
    except Exception as exc:
        logger.warning("Vertex AI AF3 endpoint prediction failed: %s", type(exc).__name__)
        return classify_endpoint_error(exc)


def upload_text_to_gcs(
    content: str,
    filename: str,
    subdir: str = "af3_staged_inputs",
    config: Af3PlatformConfig | None = None,
) -> dict[str, Any]:
    """Uploads an inline asset (A3M, mmCIF, userCCD, JSON) to the allow-listed GCS bucket."""
    cfg = config or get_config()
    if not cfg.af3_output_bucket:
        raise ValueError("AF3_OUTPUT_BUCKET must be configured to stage input assets.")

    safe_name = os.path.basename(filename.replace("\\", "/")).strip()
    if not safe_name or safe_name in {".", ".."}:
        raise ValueError(f"Invalid asset filename: '{filename}'.")
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_STAGING_EXTENSIONS:
        raise ValueError(
            f"Unsupported staging extension '{ext}'. Allowed: {sorted(ALLOWED_STAGING_EXTENSIONS)}."
        )

    raw_bytes = content.encode("utf-8")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"Asset size ({len(raw_bytes)} bytes) exceeds {MAX_UPLOAD_BYTES} byte upload cap."
        )

    safe_subdir = sanitize_job_name(subdir)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d_%H%M%S")
    obj_path = f"{safe_subdir}/{stamp}_{safe_name}"
    gcs_uri = f"gs://{cfg.af3_output_bucket}/{obj_path}"
    bucket_name, validated_path = parse_and_validate_gcs_uri(gcs_uri, cfg)

    if cfg.mock_mode:
        _MOCK_GCS_STORE[gcs_uri] = raw_bytes
        return {
            "status": "success",
            "mode": "mock",
            "gcs_uri": gcs_uri,
            "bytes_uploaded": len(raw_bytes),
        }

    from google.cloud import storage

    client = storage.Client(project=cfg.af3_project_id or None)
    blob = client.bucket(bucket_name).blob(validated_path)
    blob.upload_from_string(raw_bytes, content_type="text/plain; charset=utf-8")
    return {
        "status": "success",
        "mode": "live_gcs",
        "gcs_uri": gcs_uri,
        "bytes_uploaded": len(raw_bytes),
    }


def list_gcs_prefix(
    gcs_prefix_uri: str,
    config: Af3PlatformConfig | None = None,
) -> list[dict[str, Any]]:
    """Lists objects under an allow-listed GCS prefix."""
    cfg = config or get_config()
    bucket_name, prefix = parse_and_validate_gcs_uri(
        gcs_prefix_uri, cfg, allow_empty_object=True
    )
    if prefix and not prefix.endswith("/"):
        prefix += "/"

    if cfg.mock_mode:
        _maybe_seed_demo_mock_prefix(bucket_name, prefix, cfg)
        full_prefix = f"gs://{bucket_name}/{prefix}"
        items = []
        for uri, data in sorted(_MOCK_GCS_STORE.items()):
            if uri.startswith(full_prefix):
                items.append(
                    {
                        "uri": uri,
                        "name": uri[len(full_prefix) :],
                        "size_bytes": len(data),
                    }
                )
        return items

    from google.cloud import storage

    client = storage.Client(project=cfg.af3_project_id or None)
    blobs = client.list_blobs(bucket_name, prefix=prefix, max_results=500)
    return [
        {
            "uri": f"gs://{bucket_name}/{b.name}",
            "name": b.name[len(prefix) :] if b.name.startswith(prefix) else b.name,
            "size_bytes": int(b.size or 0),
        }
        for b in blobs
    ]


def read_gcs_text_object(
    gcs_uri: str,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    config: Af3PlatformConfig | None = None,
) -> str:
    """Reads a UTF-8 text artifact from an allow-listed GCS bucket with size cap."""
    cfg = config or get_config()
    bucket_name, obj_path = parse_and_validate_gcs_uri(gcs_uri, cfg)

    if cfg.mock_mode:
        _maybe_seed_demo_mock_prefix(bucket_name, obj_path, cfg)
        if gcs_uri not in _MOCK_GCS_STORE:
            raise FileNotFoundError(f"Mock GCS object not found: {gcs_uri}")
        data = _MOCK_GCS_STORE[gcs_uri]
        if len(data) > max_bytes:
            raise ValueError(f"Object exceeds {max_bytes} byte read limit.")
        return data.decode("utf-8")

    from google.cloud import storage

    client = storage.Client(project=cfg.af3_project_id or None)
    blob = client.bucket(bucket_name).get_blob(obj_path)
    if blob is None:
        raise FileNotFoundError(f"GCS object not found: {gcs_uri}")
    if (blob.size or 0) > max_bytes:
        raise ValueError(
            f"GCS object size ({blob.size} bytes) exceeds {max_bytes} byte safety limit."
        )
    return blob.download_as_bytes().decode("utf-8")


def download_gcs_artifact_locally(
    gcs_uri: str,
    config: Af3PlatformConfig | None = None,
) -> dict[str, Any]:
    """Downloads an allow-listed GCS artifact into the confined local download_dir."""
    cfg = config or get_config()
    bucket_name, obj_path = parse_and_validate_gcs_uri(gcs_uri, cfg)
    target_path = resolve_confined_local_path(
        cfg.download_dir,
        obj_path,
        ALLOWED_ARTIFACT_EXTENSIONS,
    )

    if cfg.mock_mode:
        _maybe_seed_demo_mock_prefix(bucket_name, obj_path, cfg)
        if gcs_uri not in _MOCK_GCS_STORE:
            raise FileNotFoundError(f"Mock GCS object not found: {gcs_uri}")
        raw = _MOCK_GCS_STORE[gcs_uri]
        if len(raw) > MAX_DOWNLOAD_BYTES:
            raise ValueError(f"Artifact exceeds {MAX_DOWNLOAD_BYTES} byte cap.")
        target_path.write_bytes(raw)
        return {
            "status": "success",
            "mode": "mock",
            "gcs_uri": gcs_uri,
            "local_path": str(target_path),
            "size_bytes": len(raw),
        }

    from google.cloud import storage

    client = storage.Client(project=cfg.af3_project_id or None)
    blob = client.bucket(bucket_name).get_blob(obj_path)
    if blob is None:
        raise FileNotFoundError(f"GCS object not found: {gcs_uri}")
    if (blob.size or 0) > MAX_DOWNLOAD_BYTES:
        raise ValueError(
            f"Artifact size ({blob.size} bytes) exceeds {MAX_DOWNLOAD_BYTES} byte cap. "
            f"Use `gcloud storage cp '{gcs_uri}' ./` directly."
        )
    blob.download_to_filename(str(target_path))
    return {
        "status": "success",
        "mode": "live_gcs",
        "gcs_uri": gcs_uri,
        "local_path": str(target_path),
        "size_bytes": int(blob.size or 0),
    }


def clear_mock_store() -> None:
    """Clears the in-memory mock GCS store (used in unit tests)."""
    _MOCK_GCS_STORE.clear()
