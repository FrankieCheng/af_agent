# AlphaFold 3 ADK Multi-Agent Platform (`af3-adk-platform`)

A Google ADK multi-agent platform (ADK Web / Playground UI + built-in A2A API) for designing, validating, running, and analyzing **AlphaFold 3** biomolecular structure predictions on a **Google Cloud Vertex AI Commercial Dedicated Endpoint** (`google/alphafold3@v3_0_4`).

Covers the full feature set documented in [google-deepmind/alphafold3/docs](https://github.com/google-deepmind/alphafold3/blob/main/docs) (`input.md`, `output.md`, `performance.md`, `known_issues.md`).

## Architecture

- **`af3_coordinator` (`app/agent.py`)**: Root coordinator handling user intent, clinical-use compliance, and sub-agent routing.
- **`input_designer_agent` (`app/sub_agents/input_designer.py`)**: Builds and validates canonical `alphafold3` v4 JSON (Protein/RNA/DNA/Ligand/Ion, PTMs, `bondedAtomPairs` covalent ligands & branched glycans, `userCCD`/`userCCDPath`, custom MSA & manual pairing, structural templates), converts `alphafoldserver` JSON, checks H100 biological token & 8 MB REST payload budgets, stages large assets to GCS, and runs zero-GPU `dry_run=True` endpoint preflight checks.
- **`execution_analyst_agent` (`app/sub_agents/execution_analyst.py`)**: Executes confirmed End-to-End, Stage-1 MSA-only (`run_inference=False`), and Stage-2 pre-computed MSA inference-only (`run_data_pipeline=False`) jobs on the 3,600s Dedicated Endpoint, builds reusable Stage-2 screening jobs from `*_data.json`, inspects/downloads GCS artifacts, and performs deep confidence & multi-seed interface ranking analysis (`pTM`, `ipTM`, `pLDDT`, `PAE`, `chain_pair_iptm`, `chain_pair_pae_min`, `has_clash`, chirality guidance).
- **`Af3SafetyPlugin` (`app/safety_plugin.py`)**: Runner-wide ADK `BasePlugin` enforcing clinical-diagnosis prompt blocking (with session-poisoning defense), mandatory HITL confirmation before live GPU submission (`dry_run=False`), GCS bucket allow-listing, and secret redaction.

## Quick Start

1. **Install dependencies:**
   ```bash
   uv sync --extra eval --extra lint --group dev
   ```
2. **Configure `.env`:**
   - For **offline testing & evaluation (0 GPU cost)**, keep `AF3_MOCK_MODE=true`. A pre-seeded mock run is automatically available at `gs://mock-af3-outputs/sample_ubiquitin_complex/` so you can test `list_af3_outputs`, `analyze_confidence_metrics`, `prepare_reusable_msa_job`, and `download_structure_artifact` immediately.
   - For **live commercial AlphaFold 3 endpoint**, copy `.env.example` → `.env`, set `AF3_MOCK_MODE=false`, populate `AF3_PROJECT_ID`, `AF3_ENDPOINT_REGION`, `AF3_ENDPOINT_ID`, `AF3_OUTPUT_BUCKET`, and authenticate via:
     ```bash
     gcloud auth application-default login
     ```
3. **Launch interactive ADK Playground (Web UI):**
   ```bash
   agents-cli playground
   ```
4. **Run CLI smoke test:**
   ```bash
   agents-cli run "帮我构建一个人类泛素蛋白结合镁离子(MG)和阿司匹林(SMILES)的 AlphaFold 3 v4 输入并做一次 dry-run 预检"
   ```
5. **Run unit tests & behavioral evaluations:**
   ```bash
   uv run pytest tests/unit -v
   uv run ruff check app tests

   # Behavioral evaluation against the live local ADK App server (exercises Af3SafetyPlugin):
   agents-cli run --start-server "ping" > /dev/null
   agents-cli eval generate --dataset tests/eval/datasets/af3_core_dataset.json --url http://127.0.0.1:18080 --app-name app
   agents-cli run --stop-server
   agents-cli eval grade --config tests/eval/eval_config.yaml
   ```
6. **Deploy later (when ready):**
   ```bash
   agents-cli scaffold enhance . --deployment-target cloud_run
   ```
