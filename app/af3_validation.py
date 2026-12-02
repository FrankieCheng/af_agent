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

"""Pure-Python AlphaFold 3 domain engine.

Implements input construction, deep validation, AlphaFold Server JSON conversion,
biological token estimation, and confidence/ranking analytics directly matching
https://github.com/google-deepmind/alphafold3/blob/main/docs:
  - input.md
  - output.md
  - performance.md
  - known_issues.md
"""

from __future__ import annotations

import csv
import io
import json
import re
import secrets
from typing import Any

from app.config import (
    H100_E2E_TOKEN_LIMIT,
    H100_INFERENCE_ONLY_TOKEN_LIMIT,
    MAX_REST_PAYLOAD_BYTES,
    SAFE_REST_PAYLOAD_BYTES,
)

# Standard 1-letter alphabets per docs/input.md
PROTEIN_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYBXZJUO")
STANDARD_AA_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")
RNA_ALPHABET = frozenset("ACGU")
DNA_ALPHABET = frozenset("ACGT")
CHAIN_ID_PATTERN = re.compile(r"^[A-Z]+$")
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SAFE_JOB_NAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")

# Common ketose sugar CCD codes affected by docs/known_issues.md
# ("Linked ketoses keep their leaving atom" — AF3 strips O1, not O2).
KETOSE_CCD_CODES = frozenset({"SIA", "SLB", "FRU", "KDN", "KDO", "NGC"})

MANDATORY_USER_CCD_TOKENS = (
    "data_",
    "_chem_comp.id",
    "_chem_comp_atom.atom_id",
    "_chem_comp_atom.type_symbol",
    "_chem_comp_bond.atom_id_1",
    "_chem_comp_bond.atom_id_2",
)

SUPPORTED_REQUEST_PARAMETERS = frozenset(
    {
        "output_dir",
        "dry_run",
        "run_data_pipeline",
        "run_inference",
        "resolve_msa_overlaps",
        "max_template_date",
        "conformer_max_iterations",
        "fix_standalone_glycans",
        "flash_attention_implementation",
        "num_recycles",
        "num_diffusion_samples",
        "save_embeddings",
        "save_distogram",
        "force_output_dir",
        "compress_large_output_files",
        "num_seeds",
    }
)


def sanitize_job_name(name: str) -> str:
    """Produces a clean, filesystem- and GCS-safe AlphaFold 3 job slug."""
    cleaned = SAFE_JOB_NAME_PATTERN.sub("_", name.strip()).strip("_.")
    return (cleaned or "af3_job")[:80]


def reverse_spreadsheet_chain_id(index: int) -> str:
    """Generates chain IDs in AlphaFold 3's reverse-spreadsheet order.

    Matches docs/input.md:
      0 -> A, 1 -> B, ..., 25 -> Z, 26 -> AA, 27 -> BA, ..., 51 -> ZA, 52 -> AB...
    """
    if index < 0:
        raise ValueError("index must be non-negative")
    chars: list[str] = []
    n = index
    while True:
        chars.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(chars)


def _normalize_ids(raw_id: Any) -> list[str]:
    if isinstance(raw_id, str):
        return [raw_id]
    if isinstance(raw_id, list) and all(isinstance(x, str) for x in raw_id):
        return raw_id
    return []


def _validate_a3m_rectangularity(a3m_text: str, query_seq: str) -> list[str]:
    """Checks docs/input.md A3M invariants (query match + rectangular matrix)."""
    errors: list[str] = []
    lines = [line.strip() for line in a3m_text.strip().splitlines() if line.strip()]
    if not lines:
        return errors

    sequences: list[str] = []
    current_parts: list[str] = []
    for line in lines:
        if line.startswith(">"):
            if current_parts:
                sequences.append("".join(current_parts))
                current_parts = []
        else:
            current_parts.append(line)
    if current_parts:
        sequences.append("".join(current_parts))

    if not sequences:
        errors.append("A3M string contains headers but no sequences.")
        return errors

    first_aligned = re.sub(r"[a-z]", "", sequences[0])
    if first_aligned != query_seq:
        errors.append(
            "First sequence in custom A3M does not match the entity query sequence."
        )

    expected_len = len(query_seq)
    for idx, seq in enumerate(sequences[1:], start=2):
        # Remove lowercase insertions per docs/input.md
        aligned = re.sub(r"[a-z]", "", seq)
        if len(aligned) != expected_len:
            errors.append(
                f"Custom A3M sequence #{idx} has aligned length {len(aligned)}, "
                f"expected {expected_len} (must form a rectangular matrix after "
                "removing lowercase insertions)."
            )
            break  # Report first mismatch to keep output concise.
    return errors


def _validate_user_ccd(user_ccd: str) -> tuple[list[str], list[str], set[str]]:
    """Validates mandatory CIF headers/loops and extracts custom component IDs."""
    errors: list[str] = []
    warnings: list[str] = []
    comp_ids: set[str] = set()

    for token in MANDATORY_USER_CCD_TOKENS:
        if token not in user_ccd:
            errors.append(f"userCCD is missing mandatory mmCIF field/token: '{token}'.")

    for match in re.finditer(r"(?m)^data_(\S+)", user_ccd):
        cid = match.group(1)
        comp_ids.add(cid)
        if "_" in cid or "#" in cid:
            errors.append(
                f"userCCD component ID '{cid}' must not contain '_' or '#' characters "
                "(docs/input.md)."
            )

    if "_chem_comp_atom.pdbx_model_Cartn_x_ideal" not in user_ccd:
        warnings.append(
            "userCCD does not include ideal coordinates "
            "(_chem_comp_atom.pdbx_model_Cartn_{x,y,z}_ideal); if RDKit conformer "
            "generation fails, ligand confidences may fall back to NaN/null."
        )

    return errors, warnings, comp_ids


def estimate_biological_tokens(payload: dict[str, Any]) -> dict[str, Any]:
    """Estimates AlphaFold 3 biological token count and H100 budget status.

    Approximate token accounting:
      - Protein / RNA / DNA: 1 token per residue/nucleotide * copy count
      - Ligand (CCD): ~10-25 heavy-atom tokens estimated per CCD component
        (ions = 1 token; multi-atom ligands approximated conservatively at 15)
      - Ligand (SMILES): count of heavy atom tokens parsed from SMILES string
    """
    polymer_tokens = 0
    ligand_tokens = 0
    entity_breakdown: list[dict[str, Any]] = []

    single_atom_ions = {
        "MG",
        "ZN",
        "CA",
        "NA",
        "K",
        "FE",
        "FE2",
        "MN",
        "CU",
        "CO",
        "NI",
        "CL",
        "BR",
        "IOD",
    }

    for entry in payload.get("sequences", []):
        if not isinstance(entry, dict) or len(entry) != 1:
            continue
        etype, spec = next(iter(entry.items()))
        if not isinstance(spec, dict):
            continue
        ids = _normalize_ids(spec.get("id"))
        copies = max(1, len(ids))

        if etype in {"protein", "rna", "dna"}:
            seq = str(spec.get("sequence", ""))
            tokens = len(seq) * copies
            polymer_tokens += tokens
            entity_breakdown.append(
                {
                    "type": etype,
                    "ids": ids,
                    "length": len(seq),
                    "copies": copies,
                    "estimated_tokens": tokens,
                }
            )
        elif etype == "ligand":
            if "smiles" in spec and isinstance(spec["smiles"], str):
                # Approximate non-hydrogen heavy atoms from SMILES
                heavy = len(
                    re.findall(
                        r"Cl|Br|[BCNOPSFIbcnops]|\[[A-Za-z][a-z]?[^\]]*\]",
                        spec["smiles"],
                    )
                )
                per_copy = max(1, heavy)
            else:
                ccd_codes = spec.get("ccdCodes") or []
                per_copy = sum(
                    1 if str(c).upper() in single_atom_ions else 15 for c in ccd_codes
                )
                per_copy = max(1, per_copy)
            tokens = per_copy * copies
            ligand_tokens += tokens
            entity_breakdown.append(
                {
                    "type": "ligand",
                    "ids": ids,
                    "copies": copies,
                    "estimated_tokens": tokens,
                }
            )

    total_tokens = polymer_tokens + ligand_tokens
    return {
        "polymer_tokens": polymer_tokens,
        "ligand_tokens_estimated": ligand_tokens,
        "total_estimated_tokens": total_tokens,
        "fits_h100_e2e_limit": total_tokens <= H100_E2E_TOKEN_LIMIT,
        "fits_h100_inference_only_limit": total_tokens <= H100_INFERENCE_ONLY_TOKEN_LIMIT,
        "h100_e2e_limit": H100_E2E_TOKEN_LIMIT,
        "h100_inference_only_limit": H100_INFERENCE_ONLY_TOKEN_LIMIT,
        "entities": entity_breakdown,
    }


def build_af3_input(
    job_name: str,
    sequences: list[dict[str, Any]],
    model_seeds: list[int],
    bonded_atom_pairs: list[Any] | None = None,
    user_ccd: str = "",
    user_ccd_path: str = "",
    version: int = 4,
) -> dict[str, Any]:
    """Constructs a canonical `alphafold3` dialect JSON payload (default v4)."""
    if not job_name or not job_name.strip():
        raise ValueError("job_name must be a non-empty string.")
    if not sequences or not isinstance(sequences, list):
        raise ValueError("sequences must be a non-empty list of entity dicts.")
    if not model_seeds or not all(isinstance(s, int) and s >= 0 for s in model_seeds):
        raise ValueError("model_seeds must be a non-empty list of non-negative ints.")
    if version not in {1, 2, 3, 4}:
        raise ValueError("version must be 1, 2, 3, or 4.")
    if user_ccd and user_ccd_path:
        raise ValueError("user_ccd and user_ccd_path are mutually exclusive.")

    payload: dict[str, Any] = {
        "name": job_name.strip(),
        "modelSeeds": list(model_seeds),
        "sequences": sequences,
        "dialect": "alphafold3",
        "version": version,
    }
    if bonded_atom_pairs:
        payload["bondedAtomPairs"] = bonded_atom_pairs
    if user_ccd:
        payload["userCCD"] = user_ccd
    if user_ccd_path:
        payload["userCCDPath"] = user_ccd_path
    return payload


def validate_af3_input(
    payload: dict[str, Any],
    run_data_pipeline: bool = True,
    resolve_msa_overlaps: bool | None = None,
) -> dict[str, Any]:
    """Validates an AlphaFold 3 JSON input against all docs/input.md rules."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(payload, dict):
        return {
            "valid": False,
            "errors": ["Top-level AlphaFold 3 input must be a JSON object."],
            "warnings": [],
        }

    # Top-level required fields
    if not isinstance(payload.get("name"), str) or not payload["name"].strip():
        errors.append("Missing or empty required string field: 'name'.")

    dialect = payload.get("dialect")
    if dialect != "alphafold3":
        errors.append(
            f"Field 'dialect' must be 'alphafold3', got {dialect!r}. "
            "Use convert_alphafold_server_json if your input is in alphafoldserver format."
        )

    version = payload.get("version")
    if version not in {1, 2, 3, 4}:
        errors.append(f"Field 'version' must be 1, 2, 3, or 4; got {version!r}.")

    seeds = payload.get("modelSeeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)
    ):
        errors.append(
            "Field 'modelSeeds' must be a non-empty list of integers (e.g. [1])."
        )

    # userCCD mutual exclusivity & validation
    has_user_ccd = bool(payload.get("userCCD"))
    has_user_ccd_path = bool(payload.get("userCCDPath"))
    if has_user_ccd and has_user_ccd_path:
        errors.append("'userCCD' and 'userCCDPath' are mutually exclusive.")
    if has_user_ccd_path and isinstance(version, int) and version < 3:
        errors.append("'userCCDPath' requires input 'version' >= 3.")
    if has_user_ccd and isinstance(payload["userCCD"], str):
        ccd_errs, ccd_warns, _ = _validate_user_ccd(payload["userCCD"])
        errors.extend(ccd_errs)
        warnings.extend(ccd_warns)

    # Validate sequences
    sequences = payload.get("sequences")
    if not isinstance(sequences, list) or not sequences:
        errors.append("Field 'sequences' must be a non-empty list.")
        sequences = []

    seen_ids: set[str] = set()
    entity_info: dict[str, dict[str, Any]] = {}
    has_manual_unpaired_pairing = False
    has_ketose_ligand_ids: set[str] = set()

    for idx, entry in enumerate(sequences):
        if not isinstance(entry, dict) or len(entry) != 1:
            errors.append(
                f"sequences[{idx}] must be an object with exactly one key "
                "('protein', 'rna', 'dna', or 'ligand')."
            )
            continue

        etype, spec = next(iter(entry.items()))
        if etype not in {"protein", "rna", "dna", "ligand"}:
            errors.append(
                f"sequences[{idx}] has unsupported entity type '{etype}'. "
                "Allowed: protein, rna, dna, ligand (ions use ligand.ccdCodes)."
            )
            continue
        if not isinstance(spec, dict):
            errors.append(f"sequences[{idx}].{etype} must be an object.")
            continue

        ids = _normalize_ids(spec.get("id"))
        if not ids:
            errors.append(
                f"sequences[{idx}].{etype}.id must be an uppercase string or list of strings."
            )
        for cid in ids:
            if not CHAIN_ID_PATTERN.match(cid):
                errors.append(
                    f"Entity ID '{cid}' must contain only uppercase letters A-Z."
                )
            if cid in seen_ids:
                errors.append(f"Duplicate entity ID '{cid}' across sequences.")
            seen_ids.add(cid)

        if "description" in spec and isinstance(version, int) and version < 4:
            warnings.append(
                f"sequences[{idx}].{etype} uses 'description', which requires version >= 4."
            )

        if etype == "protein":
            seq = spec.get("sequence", "")
            if not isinstance(seq, str) or not seq:
                errors.append(f"Protein {ids} must have a non-empty 'sequence'.")
            else:
                invalid_chars = set(seq) - PROTEIN_ALPHABET
                if invalid_chars:
                    errors.append(
                        f"Protein {ids} sequence contains invalid characters: "
                        f"{sorted(invalid_chars)}."
                    )
                non_std = set(seq) - STANDARD_AA_ALPHABET
                if non_std:
                    warnings.append(
                        f"Protein {ids} contains ambiguous/non-standard residues "
                        f"{sorted(non_std)}; prefer standard 20 AA + 'modifications'."
                    )

            for mod in spec.get("modifications") or []:
                pos = mod.get("ptmPosition")
                if not isinstance(mod.get("ptmType"), str) or not mod["ptmType"]:
                    errors.append(f"Protein {ids} modification missing 'ptmType'.")
                if not isinstance(pos, int) or pos < 1 or pos > len(seq):
                    errors.append(
                        f"Protein {ids} modification ptmPosition={pos} out of 1..{len(seq)}."
                    )

            # Mutual exclusivity of MSA inline vs Path
            has_u = spec.get("unpairedMsa") is not None
            has_u_path = spec.get("unpairedMsaPath") is not None
            has_p = spec.get("pairedMsa") is not None
            has_p_path = spec.get("pairedMsaPath") is not None
            if has_u and has_u_path:
                errors.append(
                    f"Protein {ids}: 'unpairedMsa' and 'unpairedMsaPath' are mutually exclusive."
                )
            if has_p and has_p_path:
                errors.append(
                    f"Protein {ids}: 'pairedMsa' and 'pairedMsaPath' are mutually exclusive."
                )
            if (has_u_path or has_p_path) and isinstance(version, int) and version < 2:
                errors.append(f"Protein {ids}: '*MsaPath' fields require version >= 2.")

            # Protein paired/unpaired symmetry rule from docs/input.md
            u_set = has_u or has_u_path
            p_set = has_p or has_p_path
            if u_set != p_set:
                errors.append(
                    f"Protein {ids}: both unpairedMsa(Path) and pairedMsa(Path) must "
                    "either be BOTH set or BOTH unset (e.g. set pairedMsa='' when "
                    "supplying custom unpairedMsa)."
                )
            if u_set and spec.get("pairedMsa") == "":
                has_manual_unpaired_pairing = True
            if has_u and isinstance(spec["unpairedMsa"], str) and spec["unpairedMsa"]:
                errors.extend(_validate_a3m_rectangularity(spec["unpairedMsa"], seq))
            if not run_data_pipeline and not u_set:
                warnings.append(
                    f"Protein {ids} has no pre-computed MSA while run_data_pipeline=False; "
                    "set unpairedMsa='' and pairedMsa='' (and templates=[]) if intending MSA-free."
                )

            # Structural templates validation
            templates = spec.get("templates")
            if templates is not None:
                if not isinstance(templates, list):
                    errors.append(f"Protein {ids}: 'templates' must be a list or null.")
                else:
                    for t_idx, tmpl in enumerate(templates):
                        if not isinstance(tmpl, dict):
                            errors.append(
                                f"Protein {ids} templates[{t_idx}] must be an object."
                            )
                            continue
                        has_cif = tmpl.get("mmcif") is not None
                        has_cif_path = tmpl.get("mmcifPath") is not None
                        if has_cif == has_cif_path:
                            errors.append(
                                f"Protein {ids} templates[{t_idx}] must set exactly one of "
                                "'mmcif' or 'mmcifPath'."
                            )
                        if has_cif_path and isinstance(version, int) and version < 2:
                            errors.append(
                                f"Protein {ids} templates[{t_idx}]: 'mmcifPath' requires version >= 2."
                            )
                        q_idx = tmpl.get("queryIndices")
                        t_idx_list = tmpl.get("templateIndices")
                        if (
                            not isinstance(q_idx, list)
                            or not isinstance(t_idx_list, list)
                            or len(q_idx) != len(t_idx_list)
                        ):
                            errors.append(
                                f"Protein {ids} templates[{t_idx}]: 'queryIndices' and "
                                "'templateIndices' must be equal-length integer lists."
                            )
                        elif any(
                            not isinstance(i, int) or i < 0 or i >= len(seq)
                            for i in q_idx
                        ):
                            errors.append(
                                f"Protein {ids} templates[{t_idx}]: 'queryIndices' contains "
                                f"index outside 0..{len(seq) - 1}."
                            )

            for cid in ids:
                entity_info[cid] = {"type": "protein", "length": len(seq)}

        elif etype == "rna":
            seq = spec.get("sequence", "")
            if not isinstance(seq, str) or not seq:
                errors.append(f"RNA {ids} must have a non-empty 'sequence'.")
            else:
                invalid_chars = set(seq) - RNA_ALPHABET
                if invalid_chars:
                    errors.append(
                        f"RNA {ids} sequence must use only A/C/G/U; found {sorted(invalid_chars)}."
                    )
            for mod in spec.get("modifications") or []:
                pos = mod.get("basePosition")
                if not isinstance(mod.get("modificationType"), str):
                    errors.append(f"RNA {ids} modification missing 'modificationType'.")
                if not isinstance(pos, int) or pos < 1 or pos > len(seq):
                    errors.append(
                        f"RNA {ids} modification basePosition={pos} out of 1..{len(seq)}."
                    )
            if (
                spec.get("unpairedMsa") is not None
                and spec.get("unpairedMsaPath") is not None
            ):
                errors.append(
                    f"RNA {ids}: 'unpairedMsa' and 'unpairedMsaPath' are mutually exclusive."
                )
            if (
                isinstance(spec.get("unpairedMsa"), str)
                and spec["unpairedMsa"]
                and seq
            ):
                errors.extend(_validate_a3m_rectangularity(spec["unpairedMsa"], seq))
            for cid in ids:
                entity_info[cid] = {"type": "rna", "length": len(seq)}

        elif etype == "dna":
            seq = spec.get("sequence", "")
            if not isinstance(seq, str) or not seq:
                errors.append(f"DNA {ids} must have a non-empty 'sequence'.")
            else:
                invalid_chars = set(seq) - DNA_ALPHABET
                if invalid_chars:
                    errors.append(
                        f"DNA {ids} sequence must use only A/C/G/T; found {sorted(invalid_chars)}."
                    )
            for mod in spec.get("modifications") or []:
                pos = mod.get("basePosition")
                if not isinstance(mod.get("modificationType"), str):
                    errors.append(f"DNA {ids} modification missing 'modificationType'.")
                if not isinstance(pos, int) or pos < 1 or pos > len(seq):
                    errors.append(
                        f"DNA {ids} modification basePosition={pos} out of 1..{len(seq)}."
                    )
            for cid in ids:
                entity_info[cid] = {"type": "dna", "length": len(seq)}

        elif etype == "ligand":
            has_ccd = spec.get("ccdCodes") is not None
            has_smiles = spec.get("smiles") is not None
            if has_ccd == has_smiles:
                errors.append(
                    f"Ligand {ids} must specify exactly one of 'ccdCodes' or 'smiles'."
                )
            ccd_codes = spec.get("ccdCodes") or []
            if has_ccd and (
                not isinstance(ccd_codes, list)
                or not ccd_codes
                or not all(isinstance(c, str) and c for c in ccd_codes)
            ):
                errors.append(
                    f"Ligand {ids}: 'ccdCodes' must be a non-empty list of strings."
                )
            if has_smiles and (
                not isinstance(spec.get("smiles"), str) or not spec["smiles"].strip()
            ):
                errors.append(f"Ligand {ids}: 'smiles' must be a non-empty string.")
            for cid in ids:
                entity_info[cid] = {
                    "type": "ligand",
                    "uses_smiles": has_smiles,
                    "length": max(1, len(ccd_codes)) if has_ccd else 1,
                    "ccd_codes": [str(c).upper() for c in ccd_codes],
                }
                if any(str(c).upper() in KETOSE_CCD_CODES for c in ccd_codes):
                    has_ketose_ligand_ids.add(cid)

    # Validate bondedAtomPairs
    bonds = payload.get("bondedAtomPairs") or []
    if not isinstance(bonds, list):
        errors.append("'bondedAtomPairs' must be a list of [atomA, atomB] pairs.")
    else:
        for b_idx, pair in enumerate(bonds):
            if not isinstance(pair, list) or len(pair) != 2:
                errors.append(
                    f"bondedAtomPairs[{b_idx}] must be a 2-element list [[id, res, atom], [id, res, atom]]."
                )
                continue
            end_types = []
            for side_idx, atom in enumerate(pair):
                if (
                    not isinstance(atom, list)
                    or len(atom) != 3
                    or not isinstance(atom[0], str)
                    or not isinstance(atom[1], int)
                    or not isinstance(atom[2], str)
                ):
                    errors.append(
                        f"bondedAtomPairs[{b_idx}][{side_idx}] must be [entity_id: str, res_id: int, atom_name: str]."
                    )
                    continue
                eid, res_id, _ = atom
                info = entity_info.get(eid)
                if not info:
                    errors.append(
                        f"bondedAtomPairs[{b_idx}] references unknown entity ID '{eid}'."
                    )
                    continue
                end_types.append(info["type"])
                if info["type"] == "ligand" and info.get("uses_smiles"):
                    errors.append(
                        f"bondedAtomPairs[{b_idx}] references SMILES ligand '{eid}'. "
                        "SMILES ligands lack named atoms and cannot form covalent bonds — "
                        "define the ligand via 'userCCD' + 'ccdCodes' instead."
                    )
                if res_id < 1 or res_id > info["length"]:
                    errors.append(
                        f"bondedAtomPairs[{b_idx}] residue index {res_id} out of 1..{info['length']} "
                        f"for entity '{eid}'."
                    )
                if eid in has_ketose_ligand_ids:
                    warnings.append(
                        f"bondedAtomPairs[{b_idx}] links ketose sugar entity '{eid}'. "
                        "Per docs/known_issues.md, AF3 removes atom O1 rather than ketose leaving O2; "
                        "verify glycan chemistry carefully."
                    )
            if len(end_types) == 2 and all(
                t in {"protein", "rna", "dna"} for t in end_types
            ):
                errors.append(
                    f"bondedAtomPairs[{b_idx}] links two polymer entities ({end_types}); "
                    "AF3 does not support covalent bonds between/within polymers (docs/input.md)."
                )

    if has_manual_unpaired_pairing and resolve_msa_overlaps is not False:
        warnings.append(
            "Custom 'unpairedMsa' with empty 'pairedMsa' detected. For manual multimer "
            "MSA pairing, docs/input.md recommends setting parameter "
            "'resolve_msa_overlaps': false to avoid destroying row alignment."
        )

    # Payload byte size & token budget checks
    serialized_bytes = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    token_budget = estimate_biological_tokens(payload)
    if serialized_bytes > MAX_REST_PAYLOAD_BYTES:
        errors.append(
            f"Serialized JSON size ({serialized_bytes / (1024 * 1024):.2f} MB) exceeds "
            "Vertex AI's 8 MB REST payload limit. Upload large A3M/mmCIF/CCD files via "
            "stage_input_asset_to_gcs and reference them via unpairedMsaPath/mmcifPath/userCCDPath."
        )
    elif serialized_bytes > SAFE_REST_PAYLOAD_BYTES:
        warnings.append(
            f"Serialized JSON size ({serialized_bytes / (1024 * 1024):.2f} MB) is close to "
            "the 8 MB REST limit. Consider offloading large MSAs/templates to GCS *Path fields."
        )

    if run_data_pipeline and not token_budget["fits_h100_e2e_limit"]:
        warnings.append(
            f"Estimated {token_budget['total_estimated_tokens']} biological tokens exceeds "
            f"the practical ~{H100_E2E_TOKEN_LIMIT} token H100 end-to-end 3600s timeout budget. "
            "Split into Stage 1 (run_inference=False) + Stage 2 (run_data_pipeline=False)."
        )
    elif not run_data_pipeline and not token_budget["fits_h100_inference_only_limit"]:
        warnings.append(
            f"Estimated {token_budget['total_estimated_tokens']} biological tokens exceeds "
            f"the ~{H100_INFERENCE_ONLY_TOKEN_LIMIT} token single-H100 inference budget."
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "payload_bytes": serialized_bytes,
        "token_budget": token_budget,
    }


def convert_alphafold_server_to_af3(
    server_json: list[dict[str, Any]] | dict[str, Any],
) -> dict[str, Any]:
    """Converts AlphaFold Server JSON (list of jobs) into AlphaFold 3 v4 JSON list.

    Follows docs/input.md ('AlphaFold Server JSON Compatibility'):
      - Top-level must be a list of job dicts.
      - Reverse-spreadsheet chain IDs (A..Z, AA, BA...).
      - Ions converted to ligand entities with ccdCodes.
      - Empty modelSeeds [] populated with a cryptographic random seed.
      - Glycans in alphafoldserver format are rejected with migration guidance.
    """
    if not isinstance(server_json, list):
        raise ValueError(
            "AlphaFold Server JSON must have a top-level list of job objects "
            "(docs/input.md)."
        )

    converted_jobs: list[dict[str, Any]] = []
    notes: list[str] = []

    for job_idx, job in enumerate(server_json):
        if not isinstance(job, dict):
            raise ValueError(f"Job at index {job_idx} must be a JSON object.")

        name = str(job.get("name") or f"converted_job_{job_idx + 1}")
        raw_seeds = job.get("modelSeeds")
        if not raw_seeds:
            seeds = [secrets.randbelow(2**31 - 1) + 1]
            notes.append(
                f"Job '{name}' had empty modelSeeds; assigned random seed {seeds[0]}."
            )
        else:
            seeds = [int(s) for s in raw_seeds]

        af3_sequences: list[dict[str, Any]] = []
        id_counter = 0

        for seq_entry in job.get("sequences", []):
            if not isinstance(seq_entry, dict) or len(seq_entry) != 1:
                raise ValueError(
                    f"Job '{name}': each sequence item must have exactly 1 key."
                )
            etype, spec = next(iter(seq_entry.items()))
            if not isinstance(spec, dict):
                raise ValueError(f"Job '{name}': invalid entity body for '{etype}'.")

            if spec.get("glycans"):
                raise ValueError(
                    f"Job '{name}': translating AlphaFold Server 'glycans' is not "
                    "supported by the AF3 converter (docs/input.md). Model glycans as "
                    "multi-CCD 'ligand' entities linked via 'bondedAtomPairs'."
                )

            count = max(1, int(spec.get("count", 1)))
            assigned_ids = [
                reverse_spreadsheet_chain_id(id_counter + i) for i in range(count)
            ]
            id_counter += count
            chain_id: str | list[str] = (
                assigned_ids[0] if len(assigned_ids) == 1 else assigned_ids
            )

            if etype == "proteinChain":
                prot: dict[str, Any] = {
                    "id": chain_id,
                    "sequence": spec["sequence"],
                }
                if spec.get("modifications"):
                    prot["modifications"] = [
                        {
                            "ptmType": str(m["ptmType"]).replace("CCD_", ""),
                            "ptmPosition": int(m["ptmPosition"]),
                        }
                        for m in spec["modifications"]
                    ]
                if spec.get("useStructureTemplate") is False:
                    prot["templates"] = []
                af3_sequences.append({"protein": prot})

            elif etype == "rnaSequence":
                rna: dict[str, Any] = {"id": chain_id, "sequence": spec["sequence"]}
                if spec.get("modifications"):
                    rna["modifications"] = [
                        {
                            "modificationType": str(m["modificationType"]).replace(
                                "CCD_", ""
                            ),
                            "basePosition": int(m["basePosition"]),
                        }
                        for m in spec["modifications"]
                    ]
                af3_sequences.append({"rna": rna})

            elif etype == "dnaSequence":
                dna: dict[str, Any] = {"id": chain_id, "sequence": spec["sequence"]}
                if spec.get("modifications"):
                    dna["modifications"] = [
                        {
                            "modificationType": str(m["modificationType"]).replace(
                                "CCD_", ""
                            ),
                            "basePosition": int(m["basePosition"]),
                        }
                        for m in spec["modifications"]
                    ]
                af3_sequences.append({"dna": dna})

            elif etype == "ligand":
                ccd = str(spec["ligand"]).replace("CCD_", "")
                af3_sequences.append({"ligand": {"id": chain_id, "ccdCodes": [ccd]}})

            elif etype == "ion":
                ion_code = str(spec["ion"]).replace("CCD_", "")
                af3_sequences.append(
                    {"ligand": {"id": chain_id, "ccdCodes": [ion_code]}}
                )
                notes.append(
                    f"Converted AlphaFold Server ion '{ion_code}' to AF3 ligand.ccdCodes."
                )

            else:
                raise ValueError(
                    f"Job '{name}': unsupported AlphaFold Server entity type '{etype}'."
                )

        converted_jobs.append(
            build_af3_input(
                job_name=name,
                sequences=af3_sequences,
                model_seeds=seeds,
                version=4,
            )
        )

    return {
        "converted_count": len(converted_jobs),
        "jobs": converted_jobs,
        "notes": notes,
    }


def validate_request_parameters(params: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Validates Vertex AI AlphaFold 3 RequestParameters against models.py."""
    errors: list[str] = []
    warnings: list[str] = []

    unknown = set(params.keys()) - SUPPORTED_REQUEST_PARAMETERS
    if unknown:
        errors.append(
            f"Unsupported request parameters: {sorted(unknown)}. "
            f"Allowed: {sorted(SUPPORTED_REQUEST_PARAMETERS)}."
        )

    mtd = params.get("max_template_date")
    if mtd is not None and (not isinstance(mtd, str) or not DATE_PATTERN.match(mtd)):
        errors.append("max_template_date must match YYYY-MM-DD format.")

    fa = params.get("flash_attention_implementation")
    if fa is not None and fa not in {"triton", "cudnn", "xla"}:
        errors.append(
            "flash_attention_implementation must be one of 'triton', 'cudnn', 'xla'."
        )

    for pos_int in ("num_recycles", "num_diffusion_samples", "num_seeds"):
        val = params.get(pos_int)
        if val is not None and (not isinstance(val, int) or val < 1):
            errors.append(f"{pos_int} must be a positive integer.")

    cmi = params.get("conformer_max_iterations")
    if cmi is not None and (not isinstance(cmi, int) or cmi < 0):
        errors.append("conformer_max_iterations must be a non-negative integer.")

    if params.get("num_seeds") is not None:
        warnings.append(
            "Prefer setting deterministic 'modelSeeds' in the input JSON instead of "
            "request parameter 'num_seeds'."
        )
    if params.get("save_distogram"):
        warnings.append(
            "save_distogram=True can write up to ~3 GiB per seed for 5,000-token complexes."
        )
    if params.get("save_embeddings"):
        warnings.append(
            "save_embeddings=True can write up to ~6 GiB per seed for 5,000-token complexes."
        )
    if params.get("run_data_pipeline") is False and params.get("run_inference") is False:
        errors.append(
            "Both run_data_pipeline and run_inference cannot be False simultaneously."
        )

    return errors, warnings


def interpret_confidence_summary(
    summary: dict[str, Any],
    ranking_csv_text: str = "",
    full_confidences: dict[str, Any] | None = None,
    focus_chain_pair: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Produces a structured scientific interpretation per docs/output.md."""
    ptm = summary.get("ptm")
    iptm = summary.get("iptm")
    ranking_score = summary.get("ranking_score")
    fraction_disordered = summary.get("fraction_disordered")
    has_clash = bool(summary.get("has_clash", False))

    # Interpret pTM & ipTM using official docs/output.md thresholds
    if ptm is None:
        ptm_verdict = "unavailable"
    elif ptm >= 0.8:
        ptm_verdict = "high_confidence_fold (>= 0.8)"
    elif ptm >= 0.5:
        ptm_verdict = "plausible_overall_fold (0.5 - 0.8)"
    else:
        ptm_verdict = (
            "low_confidence_or_short_chain (< 0.5; note pTM < 0.05 for < 20 tokens — "
            "inspect pLDDT/PAE instead)"
        )

    if iptm is None:
        iptm_verdict = "not_applicable_monomer_or_unavailable"
    elif iptm > 0.8:
        iptm_verdict = "confident_high_quality_interface (> 0.8)"
    elif iptm >= 0.6:
        iptm_verdict = "gray_zone_interface (0.6 - 0.8; verify with PAE/experiments)"
    else:
        iptm_verdict = "likely_failed_interface (< 0.6)"

    # Per-chain & chain-pair matrix parsing
    chain_ptm = summary.get("chain_ptm") or []
    chain_iptm = summary.get("chain_iptm") or []
    chain_pair_iptm = summary.get("chain_pair_iptm") or []
    chain_pair_pae_min = summary.get("chain_pair_pae_min") or []
    chain_ids = summary.get("chain_ids") or [
        reverse_spreadsheet_chain_id(i) for i in range(len(chain_ptm))
    ]

    per_chain: list[dict[str, Any]] = []
    for i, cid in enumerate(chain_ids):
        per_chain.append(
            {
                "chain_id": cid,
                "chain_ptm": chain_ptm[i] if i < len(chain_ptm) else None,
                "chain_iptm": chain_iptm[i] if i < len(chain_iptm) else None,
            }
        )

    interfaces: list[dict[str, Any]] = []
    n = len(chain_ids)
    for i in range(n):
        for j in range(i + 1, n):
            pair_iptm = (
                chain_pair_iptm[i][j]
                if i < len(chain_pair_iptm) and j < len(chain_pair_iptm[i])
                else None
            )
            pae_ij = (
                chain_pair_pae_min[i][j]
                if i < len(chain_pair_pae_min) and j < len(chain_pair_pae_min[i])
                else None
            )
            pae_ji = (
                chain_pair_pae_min[j][i]
                if j < len(chain_pair_pae_min) and i < len(chain_pair_pae_min[j])
                else None
            )
            min_pae = (
                min(v for v in (pae_ij, pae_ji) if v is not None)
                if any(v is not None for v in (pae_ij, pae_ji))
                else None
            )
            interfaces.append(
                {
                    "pair": [chain_ids[i], chain_ids[j]],
                    "chain_pair_iptm": pair_iptm,
                    "chain_pair_pae_min": min_pae,
                }
            )

    focus_pair_report = None
    if focus_chain_pair:
        target = {focus_chain_pair[0].upper(), focus_chain_pair[1].upper()}
        for item in interfaces:
            if set(item["pair"]) == target:
                focus_pair_report = item
                break

    # Multi-seed/sample ranking_scores.csv parsing
    sample_rankings: list[dict[str, Any]] = []
    if ranking_csv_text.strip():
        reader = csv.DictReader(io.StringIO(ranking_csv_text.strip()))
        for row in reader:
            try:
                score_val = float(row.get("ranking_score", "nan"))
            except ValueError:
                score_val = float("nan")
            sample_rankings.append(
                {
                    "seed": row.get("seed"),
                    "sample": row.get("sample"),
                    "ranking_score": score_val,
                }
            )
        sample_rankings.sort(
            key=lambda r: (
                float("-inf")
                if r["ranking_score"] != r["ranking_score"]
                else r["ranking_score"]
            ),
            reverse=True,
        )

    # Optional full confidences (pLDDT summary)
    plddt_stats = None
    if full_confidences and isinstance(full_confidences.get("atom_plddts"), list):
        vals = [
            float(v)
            for v in full_confidences["atom_plddts"]
            if isinstance(v, (int, float))
        ]
        if vals:
            vals_sorted = sorted(vals)
            count = len(vals_sorted)
            plddt_stats = {
                "atom_count": count,
                "mean_plddt": round(sum(vals_sorted) / count, 2),
                "median_plddt": round(vals_sorted[count // 2], 2),
                "min_plddt": round(vals_sorted[0], 2),
                "max_plddt": round(vals_sorted[-1], 2),
                "pct_high_confidence_gt70": round(
                    100.0 * sum(1 for v in vals_sorted if v >= 70.0) / count, 1
                ),
                "pct_very_high_confidence_gt90": round(
                    100.0 * sum(1 for v in vals_sorted if v >= 90.0) / count, 1
                ),
            }

    recommendations: list[str] = []
    if has_clash:
        recommendations.append(
            "Severe steric clash detected (has_clash=True); ranking_score penalized by -100. "
            "Inspect other seeds/samples or check covalent bond / ligand geometry."
        )
    if iptm is not None and 0.6 <= iptm <= 0.8:
        recommendations.append(
            "ipTM is in the 0.6-0.8 gray zone. Run additional modelSeeds (e.g. 5 seeds) "
            "and inspect chain_pair_pae_min + contact_probs."
        )
    if iptm is not None and iptm < 0.6:
        recommendations.append(
            "ipTM < 0.6 suggests an unreliable complex interface. Verify stoichiometry, "
            "MSA depth/pairing, or run multi-seed sampling."
        )
    recommendations.append(
        "For chiral small-molecule ligands, perform stereochemical verification "
        "(e.g. AF3 compare_chirality / RDKit) across multiple seeds before downstream docking."
    )

    return {
        "global_metrics": {
            "ptm": ptm,
            "ptm_verdict": ptm_verdict,
            "iptm": iptm,
            "iptm_verdict": iptm_verdict,
            "ranking_score": ranking_score,
            "ranking_formula": "0.8*ipTM + 0.2*pTM + 0.5*fraction_disordered - 100*has_clash",
            "fraction_disordered": fraction_disordered,
            "has_clash": has_clash,
        },
        "per_chain": per_chain,
        "interfaces": interfaces,
        "focus_pair": focus_pair_report,
        "sample_rankings": sample_rankings,
        "plddt_stats": plddt_stats,
        "recommendations": recommendations,
    }
