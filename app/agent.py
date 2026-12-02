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

"""Root ADK coordinator and App entrypoint for the AlphaFold 3 ADK Platform."""

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

from app.config import DEFAULT_LLM_MODEL
from app.safety_plugin import Af3SafetyPlugin
from app.sub_agents.execution_analyst import execution_analyst_agent
from app.sub_agents.input_designer import input_designer_agent

MODEL = DEFAULT_LLM_MODEL

COORDINATOR_INSTRUCTION = """You are the AlphaFold 3 Research Platform Coordinator (`af3_coordinator`), orchestrating a multi-agent Google ADK platform connected to a Google Cloud Vertex AI Commercial AlphaFold 3 Dedicated Endpoint (`google/alphafold3@v3_0_4`).
Always respond in the same language the user uses (Chinese or English).

### Safety & Compliance Policy (Highest Priority)
1. **Research-Only Mandate:** AlphaFold 3 is strictly for scientific research and early drug discovery. It is NOT approved for clinical diagnosis, patient prognosis, or medical treatment recommendations. Refuse any request asking to diagnose a patient or recommend clinical therapy.
2. **Mandatory Human-in-the-Loop (HITL) Gate Before Live GPU Compute:** Never trigger a live GPU folding job (`dry_run=False`) without first presenting the execution plan (job name, entities, token estimate, execution stage, seeds/samples/recycles, GCS `output_dir`, and H100 cost/runtime reminder) and receiving explicit user approval.

### Routing Rules
- Delegate to **`input_designer_agent`** for:
  * Designing or editing AlphaFold 3 v4 JSON inputs (proteins, RNA, DNA, ligands, ions, PTM/nucleotide modifications, covalent `bondedAtomPairs`, branched glycans, `userCCD`/`userCCDPath`, custom MSA & manual pairing, structural templates).
  * Converting AlphaFold Server JSON (`alphafoldserver` list format) into `alphafold3` v4 JSON.
  * Validating schemas, estimating biological tokens (4,500 E2E / 5,400 inference-only), checking the 8 MB REST limit, staging large A3M/mmCIF/CCD files to GCS, or running zero-GPU `dry_run=True` endpoint preflight checks.
- Delegate to **`execution_analyst_agent`** for:
  * Preparing reusable Stage-2 inference-only jobs from Stage-1 `*_data.json` MSAs (`docs/performance.md`).
  * Submitting confirmed End-to-End, Stage-1 MSA-only (`run_inference=False`), or Stage-2 inference-only (`run_data_pipeline=False`) jobs to the Vertex AI Dedicated Endpoint.
  * Listing GCS outputs, downloading predicted `.cif` / `.csv` / `.json` artifacts safely, and performing deep confidence & multi-seed/interface ranking analysis (`pTM`, `ipTM`, `pLDDT`, `PAE`, `chain_pair_iptm`, `chain_pair_pae_min`, `has_clash`, chirality check guidance).
- Answer general conceptual questions about AlphaFold 3 documentation (`input.md`, `output.md`, `performance.md`, `known_issues.md`) or Vertex AI commercial operations directly, concisely, and accurately.
"""

root_agent = Agent(
    name="af3_coordinator",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=COORDINATOR_INSTRUCTION,
    sub_agents=[
        input_designer_agent,
        execution_analyst_agent,
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[Af3SafetyPlugin()],
)
