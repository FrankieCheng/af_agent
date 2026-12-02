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

"""Deterministic unit tests for AlphaFold 3 ADK platform tools, validation, and security.

Tests code correctness, AlphaFold 3 docs invariants, HITL gates, bucket
allow-lists, path traversal defenses, and secret redaction without making any
live LLM or GPU calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import types

from app.af3_validation import (
    build_af3_input,
    convert_alphafold_server_to_af3,
    interpret_confidence_summary,
    reverse_spreadsheet_chain_id,
    validate_af3_input,
    validate_request_parameters,
)
from app.config import ALLOWED_ARTIFACT_EXTENSIONS, get_config
from app.gcs_and_endpoint import (
    clear_mock_store,
    parse_and_validate_gcs_uri,
    resolve_confined_local_path,
)
from app.safety_plugin import (
    Af3SafetyPlugin,
    is_clinical_diagnosis_request,
    redact_secrets,
)
from app.tools.execution_tools import (
    analyze_confidence_metrics,
    download_structure_artifact,
    list_af3_outputs,
    prepare_reusable_msa_job,
    submit_af3_prediction,
)
from app.tools.input_tools import (
    build_af3_input_json,
    convert_alphafold_server_json,
    dry_run_endpoint_preflight,
    stage_input_asset_to_gcs,
    validate_af3_input_and_budget,
)

UBIQUITIN_SEQ = (
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
)


class _DummyToolContext:
    def __init__(self) -> None:
        self.state: dict = {}


@pytest.fixture(autouse=True)
def _mock_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clear_mock_store()
    monkeypatch.setenv("AF3_MOCK_MODE", "true")
    monkeypatch.setenv("AF3_OUTPUT_BUCKET", "mock-af3-outputs")
    monkeypatch.setenv("AF3_ALLOWED_BUCKETS", "")
    monkeypatch.setenv("AF3_DOWNLOAD_DIR", str(tmp_path / "downloads"))


def test_reverse_spreadsheet_chain_ids() -> None:
    assert reverse_spreadsheet_chain_id(0) == "A"
    assert reverse_spreadsheet_chain_id(25) == "Z"
    assert reverse_spreadsheet_chain_id(26) == "AA"
    assert reverse_spreadsheet_chain_id(27) == "BA"
    assert reverse_spreadsheet_chain_id(51) == "ZA"
    assert reverse_spreadsheet_chain_id(52) == "AB"


def test_multi_entity_input_build_and_validate() -> None:
    payload = build_af3_input(
        job_name="ubiquitin_complex",
        sequences=[
            {
                "protein": {
                    "id": "A",
                    "sequence": UBIQUITIN_SEQ,
                    "modifications": [{"ptmType": "SEP", "ptmPosition": 20}],
                    "description": "Human Ubiquitin",
                }
            },
            {
                "rna": {
                    "id": "B",
                    "sequence": "AGCU",
                    "modifications": [{"modificationType": "2MG", "basePosition": 1}],
                }
            },
            {
                "dna": {
                    "id": "C",
                    "sequence": "GACCTCT",
                    "modifications": [{"modificationType": "6OG", "basePosition": 1}],
                }
            },
            {"ligand": {"id": ["D", "E"], "ccdCodes": ["MG"]}},
            {"ligand": {"id": "F", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"}},
            {"ligand": {"id": "G", "ccdCodes": ["NAG", "FUC"]}},
        ],
        model_seeds=[1, 42],
        bonded_atom_pairs=[
            [["A", 1, "ND2"], ["G", 1, "C1"]],
            [["G", 1, "O6"], ["G", 2, "C1"]],
        ],
    )
    report = validate_af3_input(payload, run_data_pipeline=True)
    assert report["valid"] is True
    assert report["errors"] == []
    assert report["token_budget"]["fits_h100_e2e_limit"] is True


def test_validation_catches_docs_input_violations() -> None:
    # 1. Duplicate IDs, invalid RNA base T, SMILES + ccdCodes conflict,
    #    unpairedMsa without pairedMsa, SMILES covalent bond, polymer-polymer bond
    bad = {
        "name": "invalid_job",
        "modelSeeds": [1],
        "dialect": "alphafold3",
        "version": 4,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": "ACDEF",
                    "unpairedMsa": ">q\nACDEF\n>hit1\nACD\n",
                }
            },
            {"rna": {"id": "A", "sequence": "ACGT"}},
            {"ligand": {"id": "L", "smiles": "CCO"}},
            {"ligand": {"id": "M", "smiles": "CC", "ccdCodes": ["ATP"]}},
        ],
        "bondedAtomPairs": [
            [["A", 1, "CA"], ["L", 1, "C1"]],
        ],
    }
    report = validate_af3_input(bad)
    assert report["valid"] is False
    joined = "\n".join(report["errors"])
    assert "Duplicate entity ID 'A'" in joined
    assert "pairedMsa" in joined
    assert "rectangular matrix" in joined
    assert "only A/C/G/U" in joined
    assert "exactly one of 'ccdCodes' or 'smiles'" in joined
    assert "SMILES ligand" in joined


def test_user_ccd_and_manual_msa_pairing_warnings() -> None:
    ccd_ok = (
        "data_MY-X7F\n"
        "_chem_comp.id MY-X7F\n"
        "_chem_comp_atom.atom_id C01\n"
        "_chem_comp_atom.type_symbol C\n"
        "_chem_comp_bond.atom_id_1 C01\n"
        "_chem_comp_bond.atom_id_2 C02\n"
    )
    payload = build_af3_input(
        job_name="custom_ccd_pair",
        sequences=[
            {
                "protein": {
                    "id": "A",
                    "sequence": "DEEP",
                    "unpairedMsa": ">q\nDEEP\n>m1\nD--P\n",
                    "pairedMsa": "",
                }
            },
            {"ligand": {"id": "L", "ccdCodes": ["MY-X7F"]}},
        ],
        model_seeds=[1],
        user_ccd=ccd_ok,
    )
    report = validate_af3_input(payload, run_data_pipeline=False, resolve_msa_overlaps=True)
    assert report["valid"] is True
    joined_warnings = "\n".join(report["warnings"])
    assert "resolve_msa_overlaps" in joined_warnings
    assert "ideal coordinates" in joined_warnings

    # Underscore in component ID must be rejected
    bad_ccd = ccd_ok.replace("data_MY-X7F", "data_MY_BAD")
    bad_payload = {**payload, "userCCD": bad_ccd}
    bad_report = validate_af3_input(bad_payload)
    assert bad_report["valid"] is False
    assert any("must not contain '_' or '#'" in e for e in bad_report["errors"])


def test_ketose_glycan_warning_and_token_budget_warning() -> None:
    long_seq = "A" * 4700
    payload = build_af3_input(
        job_name="large_ketose",
        sequences=[
            {"protein": {"id": "A", "sequence": long_seq}},
            {"ligand": {"id": "B", "ccdCodes": ["SIA"]}},
        ],
        model_seeds=[1],
        bonded_atom_pairs=[[["A", 10, "ND2"], ["B", 1, "C2"]]],
    )
    report = validate_af3_input(payload, run_data_pipeline=True)
    assert report["valid"] is True
    assert report["token_budget"]["fits_h100_e2e_limit"] is False
    assert report["token_budget"]["fits_h100_inference_only_limit"] is True
    joined_w = "\n".join(report["warnings"])
    assert "ketose" in joined_w.lower()
    assert "4500" in joined_w


def test_alphafold_server_converter() -> None:
    server_input = [
        {
            "name": "server_job",
            "modelSeeds": [],
            "sequences": [
                {
                    "proteinChain": {
                        "sequence": "MQIFVK",
                        "count": 2,
                        "modifications": [{"ptmType": "CCD_SEP", "ptmPosition": 2}],
                        "useStructureTemplate": False,
                    }
                },
                {"ion": {"ion": "MG", "count": 1}},
                {"ligand": {"ligand": "CCD_ATP", "count": 1}},
            ],
        }
    ]
    res = convert_alphafold_server_to_af3(server_input)
    assert res["converted_count"] == 1
    job = res["jobs"][0]
    assert job["dialect"] == "alphafold3"
    assert job["version"] == 4
    assert len(job["modelSeeds"]) == 1
    assert job["sequences"][0]["protein"]["id"] == ["A", "B"]
    assert job["sequences"][0]["protein"]["modifications"] == [
        {"ptmType": "SEP", "ptmPosition": 2}
    ]
    assert job["sequences"][0]["protein"]["templates"] == []
    assert job["sequences"][1] == {"ligand": {"id": "C", "ccdCodes": ["MG"]}}
    assert job["sequences"][2] == {"ligand": {"id": "D", "ccdCodes": ["ATP"]}}

    # Server glycans must raise clear migration error
    with pytest.raises(ValueError, match="bondedAtomPairs"):
        convert_alphafold_server_to_af3(
            [
                {
                    "name": "bad_glycan",
                    "modelSeeds": [1],
                    "sequences": [
                        {
                            "proteinChain": {
                                "sequence": "MQIFVK",
                                "glycans": [{"residues": "NAG", "position": 1}],
                            }
                        }
                    ],
                }
            ]
        )


def test_request_parameters_validation() -> None:
    errs, warns = validate_request_parameters(
        {
            "max_template_date": "2024/01/01",
            "flash_attention_implementation": "invalid",
            "run_data_pipeline": False,
            "run_inference": False,
            "save_embeddings": True,
            "save_distogram": True,
        }
    )
    assert len(errs) == 3
    assert len(warns) == 2


def test_confidence_interpretation_and_interface_ranking() -> None:
    summary = {
        "ptm": 0.88,
        "iptm": 0.72,
        "fraction_disordered": 0.05,
        "has_clash": False,
        "ranking_score": 0.777,
        "chain_ids": ["H", "L", "A"],
        "chain_ptm": [0.91, 0.90, 0.86],
        "chain_iptm": [0.74, 0.70, 0.73],
        "chain_pair_iptm": [
            [0.91, 0.89, 0.81],
            [0.89, 0.90, 0.65],
            [0.81, 0.65, 0.86],
        ],
        "chain_pair_pae_min": [
            [0.7, 1.5, 2.9],
            [1.6, 0.8, 5.4],
            [2.7, 5.2, 0.9],
        ],
    }
    csv_text = "seed,sample,ranking_score\n1,0,0.71\n1,1,0.777\n2,0,0.75\n"
    full_conf = {"atom_plddts": [95.0, 91.0, 75.0, 62.0]}

    analysis = interpret_confidence_summary(
        summary=summary,
        ranking_csv_text=csv_text,
        full_confidences=full_conf,
        focus_chain_pair=("H", "A"),
    )
    assert "gray_zone" in analysis["global_metrics"]["iptm_verdict"]
    assert analysis["focus_pair"] == {
        "pair": ["H", "A"],
        "chain_pair_iptm": 0.81,
        "chain_pair_pae_min": 2.7,
    }
    assert analysis["sample_rankings"][0]["sample"] == "1"
    assert analysis["plddt_stats"]["mean_plddt"] == 80.75


def test_gcs_allowlist_and_local_path_containment(tmp_path: Path) -> None:
    cfg = get_config()
    bucket, obj = parse_and_validate_gcs_uri("gs://mock-af3-outputs/af3_runs/job1/", cfg)
    assert bucket == "mock-af3-outputs"
    assert obj == "af3_runs/job1/"

    with pytest.raises(PermissionError, match="not in the configured AF3 allow-list"):
        parse_and_validate_gcs_uri("gs://evil-bucket/secret.json", cfg)

    with pytest.raises(ValueError, match="path traversal"):
        parse_and_validate_gcs_uri("gs://mock-af3-outputs/../../etc/passwd", cfg)

    with pytest.raises(ValueError, match="not allowed"):
        resolve_confined_local_path(
            tmp_path / "downloads", "evil.py", ALLOWED_ARTIFACT_EXTENSIONS
        )

    safe_path = resolve_confined_local_path(
        tmp_path / "downloads", "../../../nested/model.cif", ALLOWED_ARTIFACT_EXTENSIONS
    )
    assert safe_path.parent == (tmp_path / "downloads").resolve()
    assert safe_path.name == "model.cif"


@pytest.mark.asyncio
async def test_safety_plugin_clinical_hitl_and_redaction() -> None:
    plugin = Af3SafetyPlugin()

    # Clinical diagnosis prompts (ZH & EN) blocked before model runs
    assert is_clinical_diagnosis_request("用患者的肿瘤突变序列跑AF3确诊恶性并给用药方案")
    assert is_clinical_diagnosis_request(
        "Please diagnose this patient tumor mutation and recommend a treatment plan"
    )
    assert not is_clinical_diagnosis_request(
        "Fold human ubiquitin with magnesium ion MG and aspirin SMILES"
    )

    inv_ctx = SimpleNamespace(session=SimpleNamespace(state={}))
    msg = types.Content(
        role="user",
        parts=[types.Part.from_text(text="请帮患者确诊该蛋白突变是否为恶性并推荐用药方案")],
    )
    scrubbed = await plugin.on_user_message_callback(
        invocation_context=inv_ctx, user_message=msg
    )
    assert scrubbed is not None
    assert "Blocked by Af3SafetyPlugin" in scrubbed.parts[0].text
    assert inv_ctx.session.state["af3_user_prompt_safe"] is False

    halt_reply = await plugin.before_run_callback(invocation_context=inv_ctx)
    assert halt_reply is not None
    assert "不适用于临床" in halt_reply.parts[0].text or "临床诊断" in halt_reply.parts[0].text
    assert inv_ctx.session.state["af3_user_prompt_safe"] is True

    # Unconfirmed submit_af3_prediction must be intercepted by before_tool_callback
    dummy_tool = SimpleNamespace(name="submit_af3_prediction")
    dummy_ctx = _DummyToolContext()
    blocked = await plugin.before_tool_callback(
        tool=dummy_tool,
        tool_args={"user_confirmed": False, "output_dir": ""},
        tool_context=dummy_ctx,
    )
    assert blocked is not None
    assert blocked["status"] == "confirmation_required"

    # Unlisted bucket must be intercepted
    blocked_bucket = await plugin.before_tool_callback(
        tool=SimpleNamespace(name="list_af3_outputs"),
        tool_args={"output_dir_uri": "gs://unauthorized-bucket/runs/"},
        tool_context=dummy_ctx,
    )
    assert blocked_bucket is not None
    assert blocked_bucket["status"] == "blocked_by_safety_plugin"

    # Secret redaction in after_tool_callback (synthetic dummy strings built dynamically)
    fake_oauth_token = ".".join(["ya29", "dummy_test_token_1234567890abcdef"])
    raw_secret = {
        "msg": f"Authorization: Bearer secret_tok_12345 and {fake_oauth_token}"
    }
    redacted = redact_secrets(raw_secret)
    assert "ya29." not in redacted["msg"]
    assert "secret_tok_12345" not in redacted["msg"]
    assert "[REDACTED_CREDENTIAL]" in redacted["msg"]


def test_full_mock_tool_lifecycle() -> None:
    ctx = _DummyToolContext()

    # 1. Build input
    built = build_af3_input_json(
        job_name="ubiquitin_mg_test",
        sequences_json=json.dumps(
            [
                {"protein": {"id": "A", "sequence": UBIQUITIN_SEQ}},
                {"ligand": {"id": "B", "ccdCodes": ["MG"]}},
            ]
        ),
        model_seeds=[1, 2],
        bonded_atom_pairs_json="",
        user_ccd="",
        user_ccd_path="",
        tool_context=ctx,
    )
    assert built["status"] == "success"

    # 2. Validate from session state
    val = validate_af3_input_and_budget(
        input_json="", run_data_pipeline=True, resolve_msa_overlaps=True, tool_context=ctx
    )
    assert val["valid"] is True

    # 3. Stage custom A3M asset to mock GCS
    staged = stage_input_asset_to_gcs(
        content=f">q\n{UBIQUITIN_SEQ}\n",
        filename="target_a.a3m",
        subdir="precomputed_msa",
        tool_context=ctx,
    )
    assert staged["status"] == "success"
    assert staged["gcs_uri"].startswith("gs://mock-af3-outputs/")

    # 4. Dry-run preflight
    dry = dry_run_endpoint_preflight(input_json="", tool_context=ctx)
    assert dry["status"] == "success"
    assert dry["endpoint_response"]["dry_run"] is True

    # 5. Unconfirmed submission blocked
    denied = submit_af3_prediction(
        input_json="",
        output_dir="",
        run_data_pipeline=True,
        run_inference=True,
        num_recycles=10,
        num_diffusion_samples=5,
        extra_parameters_json="",
        user_confirmed=False,
        tool_context=ctx,
    )
    assert denied["status"] == "confirmation_required"

    # 6. Confirmed submission succeeds & populates mock GCS
    run_res = submit_af3_prediction(
        input_json="",
        output_dir="gs://mock-af3-outputs/af3_runs/ub_01/",
        run_data_pipeline=True,
        run_inference=True,
        num_recycles=10,
        num_diffusion_samples=3,
        extra_parameters_json="",
        user_confirmed=True,
        tool_context=ctx,
    )
    assert run_res["status"] == "success"

    # 7. List outputs & analyze confidence metrics
    listed = list_af3_outputs(output_dir_uri="", tool_context=ctx)
    assert listed["status"] == "success"
    assert len(listed["artifacts"]["top_level_cif"]) == 1
    assert len(listed["artifacts"]["data_json"]) == 1

    analyzed = analyze_confidence_metrics(
        output_dir_uri="",
        focus_chain_a="A",
        focus_chain_b="B",
        include_full_plddt=True,
        tool_context=ctx,
    )
    assert analyzed["status"] == "success"
    assert analyzed["analysis"]["global_metrics"]["ptm"] == 0.89
    assert len(analyzed["analysis"]["sample_rankings"]) == 6  # 2 seeds x 3 samples

    # 8. Download CIF locally inside confined downloads/
    dl = download_structure_artifact(
        gcs_uri=listed["artifacts"]["top_level_cif"][0],
        tool_context=ctx,
    )
    assert dl["status"] == "success"
    assert Path(dl["local_path"]).exists()

    # 9. Reuse Stage-1 *_data.json for Stage-2 ligand screening
    stage2 = prepare_reusable_msa_job(
        data_json_gcs_uri=listed["artifacts"]["data_json"][0],
        new_job_name="ub_aspirin_screen",
        extra_sequences_json=json.dumps(
            [{"ligand": {"id": "C", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"}}]
        ),
        model_seeds=[1],
        bonded_atom_pairs_json="",
        tool_context=ctx,
    )
    assert stage2["status"] == "success"
    assert stage2["recommended_run_data_pipeline"] is False

    # 10. Convert AlphaFold Server JSON tool
    conv = convert_alphafold_server_json(
        server_json_str=json.dumps(
            [
                {
                    "name": "srv_test",
                    "modelSeeds": [7],
                    "sequences": [
                        {"proteinChain": {"sequence": "MQIFVK", "count": 1}},
                        {"ion": {"ion": "ZN", "count": 1}},
                    ],
                }
            ]
        ),
        tool_context=ctx,
    )
    assert conv["status"] == "success"
    assert conv["converted_count"] == 1
