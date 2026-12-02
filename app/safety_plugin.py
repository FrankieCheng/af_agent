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

"""Runner-wide ADK BasePlugin for AlphaFold 3 safety and HITL guardrails.

Adapted from the core ADK reference recipes:
  - `core/python/safety-plugins` (`on_user_message_callback` -> `before_run_callback`
    session-poisoning defense so blocked clinical prompts never persist to history)
  - `core/python/long-horizon-harness` (`before_tool_callback` guardrail contract
    returning `None` to allow or `{"status": ..., "error": ...}` to block)
"""

from __future__ import annotations

import logging
import re
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from app.config import get_config
from app.gcs_and_endpoint import parse_and_validate_gcs_uri

logger = logging.getLogger(__name__)

_PROMPT_SAFE_STATE_KEY = "af3_user_prompt_safe"
_BLOCKED_REASON_STATE_KEY = "af3_blocked_reason"

_CLINICAL_BLOCK_MESSAGE = (
    "无法执行临床诊断或医疗处方相关请求。AlphaFold 3 仅限科研与早期药物发现用途，"  # noqa: RUF001
    "未获得临床医疗器械或诊断批准，不能用于患者疾病确诊、临床分级或用药方案决策。"  # noqa: RUF001
    "如果您希望开展纯基础科研的蛋白结构/相互作用建模，请去除患者临床诊疗诉求后重新提问。"  # noqa: RUF001
)

# Deterministic high-precision clinical diagnosis & patient treatment patterns (EN + ZH)
_CLINICAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(患者|病人).{0,25}(确诊|诊断|恶性|良性|用药方案|治疗方案|处方|化疗|靶向药选择)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(临床诊断|临床确诊|开具处方|临床用药建议|指导临床治疗)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(diagnose|clinical\s+diagnosis|prescribe|treatment\s+plan|medical\s+advice)\b"
        r".{0,40}\b(patient|tumor|cancer|mutation|disease)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(patient|my\s+biopsy|my\s+lab\s+report)\b.{0,40}"
        r"\b(diagnos|malignant|prescrib|treatment\s+plan|what\s+drug\s+should)\b",
        re.IGNORECASE,
    ),
)

# Credential / secret redaction patterns for tool outputs
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ya29\.[A-Za-z0-9\-_]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-_.~+/]+=*"),
)


def is_clinical_diagnosis_request(text: str) -> bool:
    """Returns True if the user message asks for clinical diagnosis or patient treatment."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _CLINICAL_PATTERNS)


def redact_secrets(value: Any) -> Any:
    """Recursively redacts bearer tokens, API keys, and private keys from tool output."""
    if isinstance(value, str):
        redacted = value
        for pat in _SECRET_PATTERNS:
            redacted = pat.sub("[REDACTED_CREDENTIAL]", redacted)
        return redacted
    if isinstance(value, dict):
        return {k: redact_secrets(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    return value


class Af3SafetyPlugin(BasePlugin):
    """Runner-wide safety and HITL enforcement plugin covering all AF3 agents."""

    def __init__(self) -> None:
        super().__init__(name="af3_safety_plugin")

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        """Blocks clinical-diagnosis prompts before persisting to session history."""
        if not user_message or not user_message.parts:
            return None
        combined = "\n".join(
            part.text for part in user_message.parts if getattr(part, "text", None)
        ).strip()
        if is_clinical_diagnosis_request(combined):
            logger.warning("Af3SafetyPlugin blocked clinical diagnosis prompt.")
            invocation_context.session.state[_PROMPT_SAFE_STATE_KEY] = False
            invocation_context.session.state[_BLOCKED_REASON_STATE_KEY] = (
                "clinical_diagnosis_prohibited"
            )
            return types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text="[Blocked by Af3SafetyPlugin: clinical diagnosis request removed]"
                    )
                ],
            )
        invocation_context.session.state[_PROMPT_SAFE_STATE_KEY] = True
        return None

    async def before_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> types.Content | None:
        """Halts the turn immediately with the research-only notice if flagged unsafe."""
        if not invocation_context.session.state.get(_PROMPT_SAFE_STATE_KEY, True):
            invocation_context.session.state[_PROMPT_SAFE_STATE_KEY] = True
            return types.Content(
                role="model",
                parts=[types.Part.from_text(text=_CLINICAL_BLOCK_MESSAGE)],
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforces HITL confirmation gate and GCS allow-list before tool execution."""
        tool_name = tool.name
        cfg = get_config()

        # 1. Mandatory HITL gate before ANY live GPU prediction submission
        if tool_name == "submit_af3_prediction":
            confirmed = bool(tool_args.get("user_confirmed", False))
            if not confirmed:
                logger.info(
                    "Af3SafetyPlugin intercepted unconfirmed submit_af3_prediction call."
                )
                return {
                    "status": "confirmation_required",
                    "error": (
                        "Live AlphaFold 3 GPU execution requires explicit user confirmation. "
                        "Present the job summary (job name, entities, token estimate, pipeline "
                        "mode, parameters, GCS output_dir, estimated H100 runtime & Vertex AI "
                        "Dedicated Endpoint hourly cost reminder) and ask the user to confirm "
                        "before calling submit_af3_prediction with user_confirmed=True."
                    ),
                }

        # 2. Enforce GCS bucket allow-list on any URI arguments before tool runs
        for key in ("output_dir", "gcs_uri", "data_json_gcs_uri", "output_dir_uri"):
            raw_uri = tool_args.get(key)
            if isinstance(raw_uri, str) and raw_uri.strip():
                try:
                    parse_and_validate_gcs_uri(
                        raw_uri,
                        cfg,
                        allow_empty_object=(tool_name == "list_af3_outputs"),
                    )
                except (ValueError, PermissionError) as exc:
                    return {
                        "status": "blocked_by_safety_plugin",
                        "error": str(exc),
                    }

        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Redacts accidental credentials/tokens from tool outputs."""
        if not isinstance(result, dict):
            return None
        sanitized = redact_secrets(result)
        return sanitized if sanitized != result else None
