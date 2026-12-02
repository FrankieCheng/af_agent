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

"""Environment-driven configuration for the AlphaFold 3 ADK Platform.

All sensitive identifiers (GCP projects, endpoint IDs, GCS buckets) are read
strictly from environment variables. No secrets or customer identifiers are
hardcoded in source.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Preserved from scaffold — do not alter without explicit request.
DEFAULT_LLM_MODEL = "gemini-3.6-flash"

# AlphaFold 3 operational limits from official docs & commercial serving container.
MAX_REST_PAYLOAD_BYTES = 8 * 1024 * 1024  # 8 MB Vertex AI REST limit
SAFE_REST_PAYLOAD_BYTES = int(7.5 * 1024 * 1024)
H100_E2E_TOKEN_LIMIT = 4500
H100_INFERENCE_ONLY_TOKEN_LIMIT = 5400
DEDICATED_ENDPOINT_TIMEOUT_SECONDS = 3600
DRY_RUN_TIMEOUT_SECONDS = 120
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MB local download cap
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB GCS staging upload cap

ALLOWED_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset(
    {".cif", ".json", ".csv", ".a3m", ".zst", ".md", ".txt", ".gz"}
)
ALLOWED_STAGING_EXTENSIONS: frozenset[str] = frozenset(
    {".a3m", ".cif", ".json", ".gz", ".xz", ".zst"}
)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Af3PlatformConfig:
    """Resolved runtime settings for AlphaFold 3 endpoint and GCS operations."""

    af3_project_id: str
    af3_endpoint_region: str
    af3_endpoint_id: str
    af3_output_bucket: str
    allowed_buckets: tuple[str, ...]
    payload_style: str  # "top_level" (sibling parameters) or "nested" (inside instance)
    mock_mode: bool
    download_dir: Path
    endpoint_timeout_sec: int
    dry_run_timeout_sec: int

    def is_bucket_allowed(self, bucket_name: str) -> bool:
        """Fail-closed bucket allow-list verification."""
        if not bucket_name:
            return False
        if not self.allowed_buckets:
            return False
        return bucket_name in self.allowed_buckets


def get_config() -> Af3PlatformConfig:
    """Loads current AlphaFold 3 settings from environment variables."""
    project_id = (
        os.getenv("AF3_PROJECT_ID") or os.getenv("GOOGLE_CLOUD_PROJECT") or ""
    ).strip()
    region = os.getenv("AF3_ENDPOINT_REGION", "us-west1").strip() or "us-west1"
    endpoint_id = os.getenv("AF3_ENDPOINT_ID", "").strip()
    output_bucket = os.getenv("AF3_OUTPUT_BUCKET", "").strip()
    mock_mode = _env_bool("AF3_MOCK_MODE", default=False)

    # In mock mode, default to a safe placeholder bucket name if unset so local
    # evaluation and smoke tests run cleanly without real GCP resources.
    if mock_mode and not output_bucket:
        output_bucket = "mock-af3-outputs"

    extra_raw = os.getenv("AF3_ALLOWED_BUCKETS", "")
    extra_buckets = [b.strip() for b in extra_raw.split(",") if b.strip()]
    buckets_ordered: list[str] = []
    for b in ([output_bucket] if output_bucket else []) + extra_buckets:
        if b and b not in buckets_ordered:
            buckets_ordered.append(b)

    payload_style = os.getenv("AF3_PAYLOAD_STYLE", "top_level").strip().lower()
    if payload_style not in {"top_level", "nested"}:
        payload_style = "top_level"

    default_dl = Path(__file__).resolve().parent.parent / "downloads"
    dl_dir = Path(os.getenv("AF3_DOWNLOAD_DIR", str(default_dl))).resolve()

    timeout_raw = os.getenv(
        "AF3_ENDPOINT_TIMEOUT_SEC", str(DEDICATED_ENDPOINT_TIMEOUT_SECONDS)
    )
    try:
        endpoint_timeout = max(60, min(3600, int(timeout_raw)))
    except ValueError:
        endpoint_timeout = DEDICATED_ENDPOINT_TIMEOUT_SECONDS

    return Af3PlatformConfig(
        af3_project_id=project_id,
        af3_endpoint_region=region,
        af3_endpoint_id=endpoint_id,
        af3_output_bucket=output_bucket,
        allowed_buckets=tuple(buckets_ordered),
        payload_style=payload_style,
        mock_mode=mock_mode,
        download_dir=dl_dir,
        endpoint_timeout_sec=endpoint_timeout,
        dry_run_timeout_sec=DRY_RUN_TIMEOUT_SECONDS,
    )
