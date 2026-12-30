#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only validator for the versioned V3 registry/manifest extension.

Checks:
  1. Canonical files are unchanged (hard-pinned SHA-256 constants).
  2. New registry: 28 Task04 clean_corpus_v1 entries + augmented int-persona-v2
     entry, required fields, local material evidence, consistent counts.
  3. New unified manifest: only refs.source_registry and extension block differ
     from canonical; registry path/bytes/sha256 match the new registry; materials
     and quarantine are unchanged.
  4. Neither any new source nor int-persona-v2 is in quarantine or ShareAlike.
  5. In-memory monkeypatch of v3.build_dataset_v3.ALLOWLIST_V3 only (nothing is
     written) + preflight_sources() against the new registry, new manifest and
     canonical quarantine index passes for all 35 candidates and for the 29 new
     ones separately; negative checks confirm the canonical allowlist rejects
     new sources and that a registry/unified-manifest SHA mismatch is caught.
  6. Optional canonical preflight still passes unchanged.

Usage: python -X utf8 validate_extension.py
Exit code 0 = EXTENSION_VALIDATION_OK, 1 = failures.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch
from typing import Any, Dict, List

EXT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXT_DIR.parent
TASK04_ROOT = Path(r"D:\coding\LLM_task04")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REG_PATH = EXT_DIR / "TECHCORE_UNIFIED_SOURCE_REGISTRY_V3_EXT.json"
MAN_PATH = EXT_DIR / "TECHCORE_UNIFIED_MANIFEST_V3_EXT.json"
CANON_REG = PROJECT_ROOT / "techcore_unified_dataset" / "source_registry.json"
CANON_MAN = PROJECT_ROOT / "techcore_unified_dataset" / "manifest.json"
QI_PATH = PROJECT_ROOT / "techcore_unified_dataset" / "quarantine" / "INDEX.json"
CLEAN_MANIFEST = TASK04_ROOT / "clean_corpus_manifest.json"
OWNER_DECISIONS = (
    PROJECT_ROOT / "owner_decision_session_50m_v3_v1" / "TECHCORE_OWNER_DECISIONS_50M_V3_V1.json"
)
INT_PERSONA_V2 = "int-persona-v2"
REG_REL = "v3_extension_50m_v3_v1/TECHCORE_UNIFIED_SOURCE_REGISTRY_V3_EXT.json"

# Pinned canonical hashes (must remain unchanged).
CANON_REG_SHA = "2b229ebd072972f94a426005ca100a9ff1d408040374c7b08e145c42745bcd5b"
CANON_REG_BYTES = 252281
CANON_MAN_SHA = "8151e2614e1b13e4974f0e4de2f87381f277f92fd778d912759137176fd0a43e"
CANON_MAN_BYTES = 400092
QI_SHA = "011c12f07f2920519eb9eeb13f21516e2022527227d180372e42be213972e89c"

SA_BAD = {"true", "yes", "required", "conditional", "sa", "share-alike", "sharealike"}
REQUIRED_TASK04_FIELDS = (
    "source_id", "name", "repo", "primary_url", "repo_url", "version_or_date",
    "commit", "source_type", "origin_acquisition", "license_id", "license",
    "license_status", "ai_training", "attribution_required", "share_alike",
    "restrictions", "training_admissibility", "verification_status", "checked_at",
    "local_material_sha256", "local_material_tree", "local_material_paths",
    "collected_locally", "unified_category", "category_rationale", "registered_in",
    "synthetic", "owner_decision_ref", "extension_membership", "materials",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def is_hex64(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def is_git_commit(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 40 and all(c in "0123456789abcdef" for c in value)


def is_share_alike_flag(value: Any) -> bool:
    if value is True:
        return True
    if value is None:
        return False
    return str(value).strip().lower() in SA_BAD


def compute_counts(sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_kind: Dict[str, int] = {}
    by_category: Dict[str, int] = {}
    by_verification: Dict[str, int] = {}
    collected = 0
    with_sha = 0
    for s in sources:
        by_kind[str(s.get("source_kind"))] = by_kind.get(str(s.get("source_kind")), 0) + 1
        by_category[str(s.get("unified_category"))] = by_category.get(str(s.get("unified_category")), 0) + 1
        by_verification[str(s.get("verification_status"))] = by_verification.get(str(s.get("verification_status")), 0) + 1
        if s.get("collected_locally") is True:
            collected += 1
        if s.get("local_material_sha256"):
            with_sha += 1
    return {
        "total": len(sources),
        "by_kind": dict(sorted(by_kind.items())),
        "by_category": dict(sorted(by_category.items())),
        "by_verification": dict(sorted(by_verification.items())),
        "collected_locally": collected,
        "with_local_material_sha256": with_sha,
    }


def quarantine_ids_from_index(qi: Dict[str, Any]) -> set:
    ids: set = set()
    for key in ("source_ids", "quarantined_sources"):
        val = qi.get(key)
        if isinstance(val, list):
            for x in val:
                if isinstance(x, str):
                    ids.add(x)
                elif isinstance(x, dict) and isinstance(x.get("source_id"), str):
                    ids.add(x["source_id"])
    return ids


def quarantine_ids_from_materials(materials: List[Dict[str, Any]]) -> set:
    ids: set = set()
    for mat in materials:
        if not isinstance(mat, dict):
            continue
        cat = str(mat.get("category", ""))
        status = str(mat.get("status", ""))
        if cat == "QUARANTINE" or status.startswith("QUARANTINED") or "QUARANTINE" in status:
            for sid in mat.get("source_ids") or []:
                if isinstance(sid, str):
                    ids.add(sid)
    return ids


def main() -> int:
    errors: List[str] = []

    def check(cond: Any, msg: str) -> bool:
        if not cond:
            errors.append(msg)
        return bool(cond)

    # --- load everything (read-only) ---------------------------------------
    canon_reg_bytes = CANON_REG.read_bytes()
    canon_man_bytes = CANON_MAN.read_bytes()
    reg_bytes = REG_PATH.read_bytes()
    man_bytes = MAN_PATH.read_bytes()
    q_bytes = QI_PATH.read_bytes()

    canon_reg = json.loads(canon_reg_bytes.decode("utf-8"))
    canon_man = json.loads(canon_man_bytes.decode("utf-8"))
    reg = json.loads(reg_bytes.decode("utf-8"))
    man = json.loads(man_bytes.decode("utf-8"))
    qi = json.loads(q_bytes.decode("utf-8"))
    clean_manifest = json.loads(CLEAN_MANIFEST.read_text(encoding="utf-8"))
    owner_decisions = json.loads(OWNER_DECISIONS.read_text(encoding="utf-8"))

    reg_sha = sha256_bytes(reg_bytes)
    man_sha = sha256_bytes(man_bytes)
    canon_reg_sha = sha256_bytes(canon_reg_bytes)
    canon_man_sha = sha256_bytes(canon_man_bytes)
    qi_sha = sha256_bytes(q_bytes)

    # --- 1. canonical integrity --------------------------------------------
    check(canon_reg_sha == CANON_REG_SHA and len(canon_reg_bytes) == CANON_REG_BYTES,
          "canonical source_registry.json changed")
    check(canon_man_sha == CANON_MAN_SHA and len(canon_man_bytes) == CANON_MAN_BYTES,
          "canonical unified manifest.json changed")
    check(qi_sha == QI_SHA, "canonical quarantine INDEX.json changed")

    # --- 2. extension registry ---------------------------------------------
    ext = reg.get("extension")
    check(isinstance(ext, dict), "registry.extension missing")
    ext = ext if isinstance(ext, dict) else {}
    check(ext.get("extension_id") == "v3_extension_50m_v3_v1", "registry extension_id mismatch")
    check(ext.get("canonical_files_modified") is False, "registry extension canonical_files_modified must be false")
    check(isinstance(ext.get("created_utc"), str) and bool(ext.get("created_utc")), "registry extension created_utc missing")
    check(isinstance(ext.get("owner_scope_note"), str) and "Q-SCOPE-01" in ext.get("owner_scope_note", ""),
          "registry extension owner_scope_note missing/without Q-SCOPE-01")
    bo = ext.get("based_on") or {}
    check(bo.get("path") == "techcore_unified_dataset/source_registry.json"
          and bo.get("bytes") == len(canon_reg_bytes) and bo.get("sha256") == canon_reg_sha,
          "registry extension.based_on mismatch canonical registry")

    sources = reg.get("sources")
    check(isinstance(sources, list), "registry.sources is not a list")
    sources = sources if isinstance(sources, list) else []
    ids = [s.get("source_id") for s in sources if isinstance(s, dict)]
    check(len(ids) == len(set(ids)) == len(sources), "registry has duplicate/non-string source_id")
    check(len(sources) == 125, f"expected 125 sources, got {len(sources)}")
    by_id = {s["source_id"]: s for s in sources if isinstance(s, dict) and isinstance(s.get("source_id"), str)}

    canon_sources = canon_reg["sources"]
    canon_ids = [s["source_id"] for s in canon_sources]
    check(ids[:len(canon_ids)] == canon_ids, "canonical 97 sources order/prefix changed")
    for cs in canon_sources:
        sid = cs["source_id"]
        ne = by_id.get(sid)
        if ne is None:
            errors.append(f"canonical source missing in extension: {sid}")
            continue
        if sid != INT_PERSONA_V2:
            if ne != cs:
                errors.append(f"canonical source entry unexpectedly modified: {sid}")
        else:
            # int-persona-v2 may be augmented only in the documented fields.
            for key, val in cs.items():
                if key in ("share_alike", "synthetic", "owner_decision_ref", "extension_membership",
                           "extension_checked_at", "synthetic_note"):
                    continue
                if ne.get(key) != val:
                    errors.append(f"int-persona-v2 canonical field unexpectedly changed: {key}")

    clean_sources = clean_manifest["sources_list"]
    task04_ids = [s["source_id"] for s in clean_sources]
    check(len(task04_ids) == 28, "clean manifest does not have 28 sources")
    added_ids = ids[len(canon_ids):]
    check(added_ids == task04_ids, "appended sources are not exactly the 28 Task04 source_ids in order")

    expected_counts = {
        "total": 125,
        "by_kind": {"internal": 13, "upstream": 112},
        "by_category": {"EVALUATION": 4, "PRETRAINING": 35, "QUARANTINE": 73, "REFERENCE_ONLY": 5, "SFT": 8},
        "by_verification": {"FAIL": 32, "PARTIAL": 21, "PASS": 54, "PENDING_REVIEW": 7, "UNKNOWN": 11},
        "collected_locally": 55,
        "with_local_material_sha256": 50,
    }
    computed_counts = compute_counts(sources)
    check(reg.get("counts") == computed_counts, "registry.counts != recomputed counts")
    check(reg.get("counts") == expected_counts, "registry.counts != expected extension counts")
    check(computed_counts == expected_counts, "recomputed counts != expected extension counts")

    # Task04 entry details + local evidence.
    task04_field_errors: List[str] = []
    task04_local_errors: List[str] = []
    for src in clean_sources:
        sid = src["source_id"]
        ent = by_id.get(sid)
        if not isinstance(ent, dict):
            task04_field_errors.append(f"missing Task04 source {sid}")
            continue
        missing = [f for f in REQUIRED_TASK04_FIELDS if f not in ent or ent.get(f) is None]
        if missing:
            task04_field_errors.append(f"{sid}: missing fields {missing}")
        if ent.get("repo") != src["repo"]:
            task04_field_errors.append(f"{sid}: repo mismatch")
        repo_url = f"https://github.com/{src['repo']}"
        if ent.get("primary_url") != repo_url or ent.get("urls") != [repo_url]:
            task04_field_errors.append(f"{sid}: URL mismatch")
        if ent.get("version_or_date") != src["commit"] or ent.get("commit") != src["commit"]:
            task04_field_errors.append(f"{sid}: commit/version_or_date mismatch")
        if not is_git_commit(src["commit"]):
            task04_field_errors.append(f"{sid}: clean commit is not a 40-char git SHA: {src['commit']!r}")
        if ent.get("license_status") != "PASS" or ent.get("ai_training") != "allowed" or ent.get("verification_status") != "PASS":
            task04_field_errors.append(f"{sid}: status flags not PASS/allowed/PASS")
        if ent.get("attribution_required") is not True:
            task04_field_errors.append(f"{sid}: attribution_required must be true")
        if is_share_alike_flag(ent.get("share_alike")):
            task04_field_errors.append(f"{sid}: ShareAlike flag {ent.get('share_alike')!r} not allowed")
        if ent.get("unified_category") != "PRETRAINING" or ent.get("synthetic") is not False:
            task04_field_errors.append(f"{sid}: category must be PRETRAINING and synthetic false")
        if ent.get("collected_locally") is not True or ent.get("checked_at") != "2026-12-30":
            task04_field_errors.append(f"{sid}: collected_locally/checked_at invalid")
        if not str(ent.get("license_id", "")).startswith("LIC-TASK04-"):
            task04_field_errors.append(f"{sid}: license_id must start with LIC-TASK04-")
        expected_license = (
            "CC0-1.0 (API; raw LICENSE not found, LICENSE-TEMPLATE.md)"
            if sid == "QuiltMC__quilt-template-mod" else src["license"]
        )
        if ent.get("license") != expected_license:
            task04_field_errors.append(f"{sid}: license {ent.get('license')!r} != {expected_license!r}")
        tree = ent.get("local_material_tree") or {}
        if (tree.get("files") != src["file_count"] or tree.get("bytes") != src["total_bytes"]
                or tree.get("tree_sha256") != src["tree_sha256"]
                or tree.get("commit") != src["commit"]
                or tree.get("manifest_sha256") != src.get("manifest_sha256")):
            task04_field_errors.append(f"{sid}: local_material_tree metadata mismatch")
        if ent.get("local_material_sha256") != src["tree_sha256"]:
            task04_field_errors.append(f"{sid}: local_material_sha256 != tree_sha256")
        expected_path = f"D:/coding/LLM_task04/clean_corpus_v1/{sid}"
        if ent.get("local_material_paths") != [expected_path] or tree.get("path") != expected_path:
            task04_field_errors.append(f"{sid}: local path mismatch")

        # Read-only local evidence (directory, per-source manifest sha).
        d = Path(expected_path)
        mp = d / "source_manifest.json"
        if not d.is_dir():
            task04_local_errors.append(f"{sid}: local clean dir missing: {expected_path}")
        elif not mp.is_file():
            task04_local_errors.append(f"{sid}: source_manifest.json missing")
        else:
            if sha256_file(mp) != src.get("manifest_sha256"):
                task04_local_errors.append(f"{sid}: source_manifest.json sha256 mismatch")
            sm = json.loads(mp.read_text(encoding="utf-8"))
            if (sm.get("file_count") != src["file_count"] or sm.get("total_bytes") != src["total_bytes"]
                    or sm.get("tree_sha256") != src["tree_sha256"] or sm.get("commit") != src["commit"]):
                task04_local_errors.append(f"{sid}: source_manifest.json content differs from clean manifest")
            if sm.get("license") != src["license"]:
                task04_local_errors.append(f"{sid}: source_manifest.json license differs from clean manifest")
    check(not task04_field_errors, "Task04 entry field errors: " + "; ".join(task04_field_errors[:10]))
    check(not task04_local_errors, "Task04 local evidence errors: " + "; ".join(task04_local_errors[:10]))

    # int-persona-v2 entry.
    ip = by_id.get(INT_PERSONA_V2)
    ip_errors: List[str] = []
    if not isinstance(ip, dict):
        ip_errors.append("int-persona-v2 missing")
    else:
        if ip.get("synthetic") is not True:
            ip_errors.append("synthetic must be true")
        if ip.get("attribution_required") is not False:
            ip_errors.append("attribution_required must be false")
        if ip.get("share_alike") is not False:
            ip_errors.append("share_alike must be false")
        if ip.get("source_kind") != "internal":
            ip_errors.append("source_kind must be internal")
        if ip.get("source_type") != "internal_synthetic_dataset":
            ip_errors.append("source_type must be internal_synthetic_dataset")
        if ip.get("license_id") != "LIC-INT-PERSONA-V2":
            ip_errors.append("license_id must be LIC-INT-PERSONA-V2")
        if ip.get("license_status") != "PASS" or ip.get("ai_training") != "allowed" or ip.get("verification_status") != "PASS":
            ip_errors.append("status flags must be PASS/allowed/PASS")
        if ip.get("unified_category") != "SFT":
            ip_errors.append("unified_category must be SFT")
        ref = str(ip.get("owner_decision_ref", ""))
        if "owner_decision_session_50m_v3_v1" not in ref or "int-persona-v2" not in ref:
            ip_errors.append("owner_decision_ref missing/malformed")
        ip_dec = owner_decisions.get("decisions", {}).get("int-persona-v2", {})
        if ip_dec.get("synthetic_required") is not True or ip_dec.get("include_in_50m_v3") is not True:
            ip_errors.append("owner decision int-persona-v2 does not confirm synthetic/include")
        if ext.get("int_persona_v2_update", {}).get("action") != "augmented_existing_entry_in_place":
            ip_errors.append("extension metadata must record augmented_existing_entry_in_place")
    check(not ip_errors, "int-persona-v2 errors: " + "; ".join(ip_errors))

    # --- 3. extension manifest ---------------------------------------------
    mext = man.get("extension")
    check(isinstance(mext, dict), "manifest.extension missing")
    mext = mext if isinstance(mext, dict) else {}
    check(mext.get("extension_id") == "v3_extension_50m_v3_v1", "manifest extension_id mismatch")
    check(mext.get("canonical_files_modified") is False, "manifest extension canonical_files_modified must be false")
    mbo = mext.get("based_on") or {}
    check(mbo.get("path") == "techcore_unified_dataset/manifest.json"
          and mbo.get("bytes") == len(canon_man_bytes) and mbo.get("sha256") == canon_man_sha,
          "manifest extension.based_on mismatch canonical manifest")
    ref_sr = (man.get("refs") or {}).get("source_registry") or {}
    check(ref_sr.get("path") == REG_REL, "manifest refs.source_registry.path mismatch")
    check(ref_sr.get("bytes") == len(reg_bytes), "manifest refs.source_registry.bytes mismatch")
    check(ref_sr.get("sha256") == reg_sha, "manifest refs.source_registry.sha256 mismatch")
    check_ref = mext.get("quarantine_index_ref") or {}
    check(check_ref.get("path") == "techcore_unified_dataset/quarantine/INDEX.json"
          and check_ref.get("bytes") == len(q_bytes) and check_ref.get("sha256") == qi_sha,
          "manifest extension quarantine_index_ref mismatch")
    check(mext.get("materials_total") == len(man.get("materials", [])) == 44,
          "manifest materials total must stay 44")
    check(mext.get("materials_catalog_unchanged") is True and mext.get("quarantine_unchanged") is True,
          "manifest extension must state materials/quarantine unchanged")
    check(mext.get("new_sources_not_yet_catalogued_as_materials") == task04_ids,
          "manifest extension new_sources_not_yet_catalogued_as_materials mismatch")

    # Strong structural check: only refs.source_registry + extension differ.
    man_cmp = copy.deepcopy(man)
    man_cmp.pop("extension", None)
    if isinstance(man_cmp.get("refs"), dict):
        man_cmp["refs"]["source_registry"] = copy.deepcopy(canon_man["refs"]["source_registry"])
    check(man_cmp == canon_man, "extension manifest differs from canonical beyond refs.source_registry/extension")
    check(man.get("materials") == canon_man.get("materials"), "materials differ from canonical")
    check(man.get("counts") == canon_man.get("counts"), "counts differ from canonical")

    # --- 4. quarantine / ShareAlike for new sources -----------------------
    q_ids = quarantine_ids_from_index(qi) | quarantine_ids_from_materials(man.get("materials", []))
    new_ids_29 = task04_ids + [INT_PERSONA_V2]
    in_quarantine = sorted(set(new_ids_29) & q_ids)
    check(not in_quarantine, f"new sources appear in quarantine: {in_quarantine}")
    sa_flags = {sid: by_id[sid].get("share_alike") for sid in new_ids_29 if is_share_alike_flag(by_id[sid].get("share_alike"))}
    check(not sa_flags, f"new sources have ShareAlike flags: {sa_flags}")

    # --- 5. preflight_sources with in-memory monkeypatch --------------------
    import v3.build_dataset_v3 as bdv
    from v3.build_dataset_v3 import BuilderError

    orig_allowlist = tuple(bdv.ALLOWLIST_V3)
    check(list(orig_allowlist) == [
        "docs-rust-book", "docs-cpython", "docs-kubernetes", "docs-docker", "docs-tldr", "qa-oasst2",
    ], "canonical ALLOWLIST_V3 changed unexpectedly")
    ext_allowlist = list(orig_allowlist) + task04_ids + [INT_PERSONA_V2]
    requested_34 = list(orig_allowlist) + task04_ids

    reg_loaded = bdv.load_registry(REG_PATH)
    unified_ext = {"raw": man, "sha256": man_sha, "bytes": len(man_bytes), "path": str(MAN_PATH)}
    qi_for_preflight = dict(qi)
    qi_for_preflight["sha256"] = qi_sha

    preflight_full: Dict[str, Any] = {}
    preflight_new: Dict[str, Any] = {}
    preflight_error: Any = None
    preflight_new_error: Any = None
    with patch.object(bdv, "ALLOWLIST_V3", tuple(ext_allowlist)):
        try:
            preflight_full = bdv.preflight_sources(
                ext_allowlist, reg_loaded, unified_ext, quarantine_index=qi_for_preflight,
            )
        except Exception as exc:  # noqa: BLE001
            preflight_error = f"{type(exc).__name__}: {exc}"
        try:
            preflight_new = bdv.preflight_sources(
                new_ids_29, reg_loaded, unified_ext, quarantine_index=qi_for_preflight,
            )
        except Exception as exc:  # noqa: BLE001
            preflight_new_error = f"{type(exc).__name__}: {exc}"

    check(preflight_error is None, f"preflight (35 sources) failed: {preflight_error}")
    check(preflight_new_error is None, f"preflight (29 new sources) failed: {preflight_new_error}")
    check(tuple(bdv.ALLOWLIST_V3) == orig_allowlist, "in-memory ALLOWLIST_V3 patch was not restored")

    if isinstance(preflight_full, dict) and preflight_full:
        pf_qg = preflight_full.get("quarantine_guard", {})
        check(preflight_full.get("allowlist") == ext_allowlist, "preflight allowlist mismatch")
        check([s["source_id"] for s in preflight_full.get("sources", [])] == ext_allowlist,
              "preflight sources order mismatch")
        check(pf_qg.get("hits") == [], "preflight quarantine hits not empty")
        check(pf_qg.get("fixed_allowlist") == ext_allowlist, "preflight fixed_allowlist != patched allowlist")
        check(pf_qg.get("registry_sha256") == reg_sha, "preflight registry_sha256 != new registry sha")
        check(pf_qg.get("unified_manifest_sha256") == man_sha,
              "preflight unified_manifest_sha256 != new manifest sha")
        check(pf_qg.get("quarantine_index_sha256") == qi_sha,
              "preflight quarantine_index_sha256 != canonical quarantine sha")
        for s in preflight_full.get("sources", []):
            if s.get("license_status") != "PASS" or s.get("ai_training") != "allowed" or s.get("verification_status") != "PASS":
                errors.append(f"preflight source {s.get('source_id')} status not PASS/allowed/PASS")
            if is_share_alike_flag(s.get("share_alike")):
                errors.append(f"preflight source {s.get('source_id')} ShareAlike")
            if not isinstance(s.get("attribution_required"), bool):
                errors.append(f"preflight source {s.get('source_id')} attribution_required not bool")
    if isinstance(preflight_new, dict) and preflight_new:
        check(preflight_new.get("allowlist") == new_ids_29, "preflight(new) allowlist mismatch")
        check([s["source_id"] for s in preflight_new.get("sources", [])] == new_ids_29,
              "preflight(new) sources order mismatch")
        check(preflight_new.get("quarantine_guard", {}).get("hits") == [],
              "preflight(new) quarantine hits not empty")

    # Negative check 1: canonical allowlist (unpatched) rejects a Task04 source.
    neg_canon_reject = None
    try:
        bdv.preflight_sources(["minecraft-fabric-loader"], reg_loaded, unified_ext, quarantine_index=qi_for_preflight)
    except BuilderError as exc:
        neg_canon_reject = exc.code
    except Exception as exc:  # noqa: BLE001
        neg_canon_reject = f"{type(exc).__name__}: {exc}"
    check(neg_canon_reject == "SOURCE_NOT_ALLOWED",
          f"expected SOURCE_NOT_ALLOWED without patch, got {neg_canon_reject!r}")

    # Negative check 2: new registry + canonical manifest -> REGISTRY_SHA_MISMATCH.
    canon_unified_raw = json.loads(canon_man_bytes.decode("utf-8"))
    canon_unified = {"raw": canon_unified_raw, "sha256": canon_man_sha, "bytes": len(canon_man_bytes)}
    neg_sha_mismatch = None
    with patch.object(bdv, "ALLOWLIST_V3", tuple(ext_allowlist)):
        try:
            bdv.preflight_sources(["docs-rust-book"], reg_loaded, canon_unified, quarantine_index=qi_for_preflight)
        except BuilderError as exc:
            neg_sha_mismatch = exc.code
        except Exception as exc:  # noqa: BLE001
            neg_sha_mismatch = f"{type(exc).__name__}: {exc}"
    check(neg_sha_mismatch == "REGISTRY_SHA_MISMATCH",
          f"expected REGISTRY_SHA_MISMATCH for mixed manifest/registry, got {neg_sha_mismatch!r}")

    # Negative check 3: quarantine guard rejects a quarantined canonical source.
    quarantined_sample = sorted(quarantine_ids_from_index(qi))[0] if quarantine_ids_from_index(qi) else None
    neg_quarantine = None
    if quarantined_sample:
        with patch.object(bdv, "ALLOWLIST_V3", tuple(ext_allowlist + [quarantined_sample])):
            try:
                bdv.preflight_sources([quarantined_sample], reg_loaded, unified_ext, quarantine_index=qi_for_preflight)
            except BuilderError as exc:
                neg_quarantine = exc.code
            except Exception as exc:  # noqa: BLE001
                neg_quarantine = f"{type(exc).__name__}: {exc}"
        check(neg_quarantine in ("QUARANTINE_SOURCE", "SOURCE_NOT_ALLOWED"),
              f"quarantined source {quarantined_sample} was not rejected: {neg_quarantine!r}")

    # Canonical preflight still passes unchanged.
    canon_reg_loaded = bdv.load_registry(CANON_REG)
    canon_preflight_error = None
    canon_preflight: Dict[str, Any] = {}
    try:
        canon_preflight = bdv.preflight_sources(
            list(orig_allowlist), canon_reg_loaded, canon_unified, quarantine_index=qi_for_preflight,
        )
    except Exception as exc:  # noqa: BLE001
        canon_preflight_error = f"{type(exc).__name__}: {exc}"
    check(canon_preflight_error is None, f"canonical preflight failed: {canon_preflight_error}")

    # --- report -------------------------------------------------------------
    def fsha(path: Path) -> Dict[str, Any]:
        if not path.is_file():
            return {"exists": False}
        data = path.read_bytes()
        return {"exists": True, "bytes": len(data), "sha256": sha256_bytes(data)}

    files_report = {
        p.name: fsha(p) for p in sorted(EXT_DIR.iterdir()) if p.is_file()
    }

    report: Dict[str, Any] = {
        "status": "EXTENSION_VALIDATION_OK" if not errors else "EXTENSION_VALIDATION_FAILED",
        "errors": errors,
        "registry": {
            "path": str(REG_PATH),
            "rel_path": REG_REL,
            "bytes": len(reg_bytes),
            "sha256": reg_sha,
            "sources_total": len(sources),
            "added_task04_sources": len(task04_ids),
            "augmented_existing_sources": [INT_PERSONA_V2],
            "counts": reg.get("counts"),
            "int_persona_v2": {
                "synthetic": ip.get("synthetic") if isinstance(ip, dict) else None,
                "attribution_required": ip.get("attribution_required") if isinstance(ip, dict) else None,
                "share_alike": ip.get("share_alike") if isinstance(ip, dict) else None,
                "license_id": ip.get("license_id") if isinstance(ip, dict) else None,
                "source_kind": ip.get("source_kind") if isinstance(ip, dict) else None,
                "owner_decision_ref": ip.get("owner_decision_ref") if isinstance(ip, dict) else None,
            },
            "task04_entries_checked": len(task04_ids),
            "task04_local_evidence_checked": len(clean_sources) - len(task04_local_errors),
        },
        "manifest": {
            "path": str(MAN_PATH),
            "bytes": len(man_bytes),
            "sha256": man_sha,
            "refs_source_registry": (man.get("refs") or {}).get("source_registry"),
            "materials_total": len(man.get("materials", [])),
            "only_refs_source_registry_and_extension_differ": man_cmp == canon_man,
        },
        "quarantine_and_share_alike": {
            "quarantine_index_sha256": qi_sha,
            "quarantine_source_ids_count": len(q_ids),
            "new_sources_in_quarantine": in_quarantine,
            "new_sources_share_alike_bad": sa_flags,
            "int_persona_v2_in_quarantine": INT_PERSONA_V2 in q_ids,
        },
        "preflight": {
            "patched_allowlist_len": len(ext_allowlist),
            "note_34_vs_35": (
                "34 = 6 canonical + 28 Task04 (without int-persona-v2); 35 adds int-persona-v2 "
                "which is required because SFT_SOURCES_V3 includes it and preflight_sources "
                "rejects any source not in ALLOWLIST_V3."
            ),
            "patched_in_memory_only": True,
            "allowlist_restored": tuple(bdv.ALLOWLIST_V3) == orig_allowlist,
            "full_extended_allowlist": {
                "passed": preflight_error is None and bool(preflight_full),
                "error": preflight_error,
                "sources_count": len(preflight_full.get("sources", [])) if isinstance(preflight_full, dict) else 0,
                "allowlist": preflight_full.get("allowlist") if isinstance(preflight_full, dict) else None,
                "quarantine_guard": preflight_full.get("quarantine_guard") if isinstance(preflight_full, dict) else None,
            },
            "new_sources_only": {
                "passed": preflight_new_error is None and bool(preflight_new),
                "error": preflight_new_error,
                "sources_count": len(preflight_new.get("sources", [])) if isinstance(preflight_new, dict) else 0,
                "allowlist": preflight_new.get("allowlist") if isinstance(preflight_new, dict) else None,
            },
            "negative_checks": {
                "canonical_allowlist_rejects_task04_source": neg_canon_reject,
                "mixed_new_registry_canonical_manifest": neg_sha_mismatch,
                "quarantined_source_rejected": {"source_id": quarantined_sample, "result": neg_quarantine},
            },
            "canonical_preflight_unchanged": {
                "passed": canon_preflight_error is None and bool(canon_preflight),
                "error": canon_preflight_error,
                "sources_count": len(canon_preflight.get("sources", [])) if isinstance(canon_preflight, dict) else 0,
            },
        },
        "files_sha256": files_report,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
