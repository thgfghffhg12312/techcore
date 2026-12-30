#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build versioned V3-extension source registry and unified manifest.

Read-only on canonical files: writes only into v3_extension_50m_v3_v1/.
Deterministic given the input files and CREATED_UTC.

Inputs:
  - techcore_unified_dataset/source_registry.json (canonical, 97 sources)
  - techcore_unified_dataset/manifest.json (canonical unified manifest, 44 materials)
  - D:/coding/LLM_task04/clean_corpus_manifest.json (28 Task04 clean_corpus_v1 sources)
  - candidate_merged_dataset_v1/manifest.json (token_est for Task04 sources)
  - owner_decision_session_50m_v3_v1/TECHCORE_OWNER_DECISIONS_50M_V3_V1.json (Q-SCOPE-01, int-persona-v2)
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

EXT_DIR = Path(__file__).resolve().parent
ROOT = EXT_DIR.parent
TASK04_ROOT = Path(r"D:\coding\LLM_task04")
CREATED_UTC = "2026-12-30T11:41:27Z"

CANON_REGISTRY = ROOT / "techcore_unified_dataset" / "source_registry.json"
CANON_MANIFEST = ROOT / "techcore_unified_dataset" / "manifest.json"
QUARANTINE_INDEX = ROOT / "techcore_unified_dataset" / "quarantine" / "INDEX.json"
CANDIDATE_MANIFEST = ROOT / "candidate_merged_dataset_v1" / "manifest.json"
OWNER_DECISIONS = ROOT / "owner_decision_session_50m_v3_v1" / "TECHCORE_OWNER_DECISIONS_50M_V3_V1.json"
CLEAN_MANIFEST = TASK04_ROOT / "clean_corpus_manifest.json"
STAGING_LICENSE_MAP = TASK04_ROOT / "staging_license_map.json"

OUT_REGISTRY = EXT_DIR / "TECHCORE_UNIFIED_SOURCE_REGISTRY_V3_EXT.json"
OUT_MANIFEST = EXT_DIR / "TECHCORE_UNIFIED_MANIFEST_V3_EXT.json"
REG_REL = "v3_extension_50m_v3_v1/TECHCORE_UNIFIED_SOURCE_REGISTRY_V3_EXT.json"
MAN_REL = "v3_extension_50m_v3_v1/TECHCORE_UNIFIED_MANIFEST_V3_EXT.json"

# Task-specified license string for QuiltMC/quilt-template-mod (extends the clean
# metadata string "CC0-1.0 (API; raw LICENSE not found)" with the LICENSE-TEMPLATE.md
# evidence present in the clean corpus; raw clean value is preserved separately).
TASK04_LICENSE_OVERRIDES = {
    "QuiltMC__quilt-template-mod": "CC0-1.0 (API; raw LICENSE not found, LICENSE-TEMPLATE.md)",
}

OWNER_SCOPE_NOTE = (
    "Q-SCOPE-01 (owner_decision_session_50m_v3_v1/TECHCORE_OWNER_DECISIONS_50M_V3_V1.json, "
    "2026-12-30): scope только 50M V3; 5 PASS docs + qa-oasst2 + 28 источников Task04 "
    "clean_corpus_v1 + int-persona-v2 (synthetic=true, письменное подтверждение владельца). "
    "600M запрещён; Habr V1/V2 остаются в карантине; 71 non-PASS, 8 исторических Task04 "
    "quarantine-записей, 11 необучающих и 8 PASS-не-собранных исключены. Это версионная "
    "копия реестра/манифеста: канонические файлы не изменяются. legal_clean_claim=false."
)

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


def file_ref(path: Path, rel: str) -> Dict[str, Any]:
    data = path.read_bytes()
    return {"path": rel, "bytes": len(data), "sha256": sha256_bytes(data)}


def pretty_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def license_family(text: str) -> str:
    t = (text or "").strip()
    for fam in ("Apache-2.0", "MIT", "CC0-1.0", "Unlicense"):
        if t.startswith(fam):
            return fam
    raise ValueError(f"unsupported Task04 license string: {text!r}")


def license_texts(source_id: str, license_value: str) -> Dict[str, str]:
    fam = license_family(license_value)
    tail = (
        "Task04 clean_corpus_v1: локальный очищенный срез "
        f"(D:/coding/LLM_task04/clean_corpus_v1/{source_id}); production_inclusion=false в "
        "clean_corpus_manifest, legal_clean_claim=false; включение в 50M V3 одобрено "
        "владельцем Q-SCOPE-01 (2026-12-30)."
    )
    if fam == "Apache-2.0":
        restrictions = (
            "Сохранять copyright/NOTICE и текст лицензии Apache-2.0; при модификации указать "
            "изменения; товарные знаки не предоставляются. " + tail
        )
        admissibility = (
            "Обучение ИИ разрешено (Apache-2.0), включая коммерческое, при сохранении "
            "уведомлений и текста лицензии; NOTICE/атрибуция обязательны (Q-LEG-03)."
        )
    elif fam == "MIT":
        restrictions = (
            "Сохранять copyright и permission notice (MIT); товарные знаки не предоставляются. "
            + tail
        )
        admissibility = (
            "Обучение ИИ разрешено (MIT), включая коммерческое, при сохранении copyright и "
            "текста лицензии; NOTICE/атрибуция обязательны (Q-LEG-03)."
        )
    elif fam == "CC0-1.0":
        if source_id == "QuiltMC__quilt-template-mod":
            restrictions = (
                "CC0-1.0 по GitHub API; raw LICENSE в корне репозитория не найден, в clean-срезе "
                "присутствует LICENSE-TEMPLATE.md (6 962 байт) — доказательство требует "
                "юридического подтверждения; legal_clean_claim=false. " + tail
            )
            admissibility = (
                "Обучение ИИ разрешено (CC0-1.0 по GitHub API) с оговоркой об отсутствии raw "
                "LICENSE; NOTICE/атрибуция включены по Q-LEG-03; юридическая очистка не заявлена."
            )
        else:
            restrictions = (
                "CC0-1.0: правовые ограничения минимальны; атрибуция сохранена в NOTICE по "
                "решению Q-LEG-03. " + tail
            )
            admissibility = (
                "Обучение ИИ разрешено (CC0-1.0); NOTICE/атрибуция включены по решению "
                "Q-LEG-03."
            )
    else:  # Unlicense
        restrictions = (
            "Unlicense (public domain dedication): сохранять текст Unlicense в NOTICE/атрибуции. "
            + tail
        )
        admissibility = (
            "Обучение ИИ разрешено (Unlicense); NOTICE/атрибуция включены по решению Q-LEG-03."
        )
    return {"restrictions": restrictions, "training_admissibility": admissibility}


def task04_license_id(source_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", source_id).strip("-").upper()
    return f"LIC-TASK04-{slug}"


def compute_counts(sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_kind: Dict[str, int] = {}
    by_category: Dict[str, int] = {}
    by_verification: Dict[str, int] = {}
    collected = 0
    with_sha = 0
    for s in sources:
        k = str(s.get("source_kind"))
        c = str(s.get("unified_category"))
        v = str(s.get("verification_status"))
        by_kind[k] = by_kind.get(k, 0) + 1
        by_category[c] = by_category.get(c, 0) + 1
        by_verification[v] = by_verification.get(v, 0) + 1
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


def main() -> int:
    canon_reg_bytes = CANON_REGISTRY.read_bytes()
    canon_manifest_bytes = CANON_MANIFEST.read_bytes()
    canon_reg = json.loads(canon_reg_bytes.decode("utf-8"))
    canon_manifest = json.loads(canon_manifest_bytes.decode("utf-8"))
    clean_manifest = json.loads(CLEAN_MANIFEST.read_text(encoding="utf-8"))
    candidate_manifest = json.loads(CANDIDATE_MANIFEST.read_text(encoding="utf-8"))
    owner_decisions = json.loads(OWNER_DECISIONS.read_text(encoding="utf-8"))
    staging_map = json.loads(STAGING_LICENSE_MAP.read_text(encoding="utf-8"))

    assert isinstance(clean_manifest.get("sources_list"), list) and len(clean_manifest["sources_list"]) == 28
    assert "int-persona-v2" in owner_decisions["decisions"]
    assert owner_decisions["decisions"]["int-persona-v2"]["synthetic_required"] is True
    assert owner_decisions["decisions"]["int-persona-v2"]["include_in_50m_v3"] is True

    token_est_by_id: Dict[str, int] = {}
    for ent in candidate_manifest["components"]["pretrain_task04_clean"]["source_metadata"]:
        token_est_by_id[ent["source_id"]] = ent.get("token_est")

    registry = copy.deepcopy(canon_reg)
    sources: List[Dict[str, Any]] = registry["sources"]
    before_counts = copy.deepcopy(registry["counts"])
    ids_before = [s["source_id"] for s in sources]
    assert len(ids_before) == len(set(ids_before)) == 97

    # --- int-persona-v2: augment the existing canonical entry in place ---------
    ip = next((s for s in sources if s["source_id"] == "int-persona-v2"), None)
    if ip is None:
        raise RuntimeError("canonical registry unexpectedly lacks int-persona-v2")
    ip_before_share = ip.get("share_alike")
    ip["source_kind"] = "internal"
    ip["source_type"] = "internal_synthetic_dataset"
    ip["license_id"] = "LIC-INT-PERSONA-V2"
    ip["attribution_required"] = False
    ip["share_alike"] = False
    ip["synthetic"] = True
    ip["synthetic_note"] = (
        "Внутренняя синтетика TechCore: 414 записей; владелец письменно подтвердил "
        "происхождение/права и включение в 50M V3 с synthetic=true "
        "(Q-DATA-02=A; int-persona-v2, 2026-12-30)."
    )
    ip["owner_decision_ref"] = (
        "owner_decision_session_50m_v3_v1/TECHCORE_OWNER_DECISIONS_50M_V3_V1.json#int-persona-v2"
    )
    ip["extension_membership"] = "v3_extension_50m_v3_v1"
    ip["extension_checked_at"] = "2026-12-30"

    # --- 28 Task04 clean_corpus_v1 sources -------------------------------------
    added_ids: List[str] = []
    for src in clean_manifest["sources_list"]:
        sid = src["source_id"]
        if sid in ids_before:
            raise RuntimeError(f"Task04 source already in canonical registry: {sid}")
        repo = src["repo"]
        commit = src["commit"]
        repo_url = f"https://github.com/{repo}"
        clean_license = src["license"]
        license_value = TASK04_LICENSE_OVERRIDES.get(sid, clean_license)
        texts = license_texts(sid, license_value)
        tree_path = f"D:/coding/LLM_task04/clean_corpus_v1/{sid}"
        manifest_rel = src["manifest_path"]
        manifest_abs = f"D:/coding/LLM_task04/{manifest_rel}"
        entry: Dict[str, Any] = {
            "source_id": sid,
            "name": repo,
            "repo": repo,
            "source_kind": "upstream",
            "primary_url": repo_url,
            "repo_url": repo_url,
            "urls": [repo_url],
            "version_or_date": commit,
            "commit": commit,
            "source_type": "code_git",
            "origin_acquisition": (
                "Task04 clean_corpus_v1: локальный очищенный корпус "
                f"{tree_path} (без скачивания; clean_corpus_manifest schema "
                "techcore.task08.clean_corpus.v1, production_inclusion=false там; включение в "
                "50M V3 одобрено владельцем Q-SCOPE-01 2026-12-30)."
            ),
            "license_id": task04_license_id(sid),
            "license": license_value,
            "license_raw_clean_metadata": clean_license,
            "license_status": "PASS",
            "ai_training": "allowed",
            "attribution_required": True,
            "share_alike": "unknown",
            "restrictions": texts["restrictions"],
            "training_admissibility": texts["training_admissibility"],
            "verification_status": "PASS",
            "checked_at": "2026-12-30",
            "local_material_sha256": src["tree_sha256"],
            "local_material_tree": {
                "path": tree_path,
                "type": "directory_tree",
                "hash_algorithm": 'sha256 over sorted lines "relpath\\0bytes\\0sha256_file\\n"',
                "files": src["file_count"],
                "bytes": src["total_bytes"],
                "tree_sha256": src["tree_sha256"],
                "unreadable_entries": [],
                "commit": commit,
                "manifest_path": manifest_abs,
                "manifest_sha256": src.get("manifest_sha256"),
                "role": "task04_clean_corpus_v1",
            },
            "local_material_paths": [tree_path],
            "collected_locally": True,
            "unified_category": "PRETRAINING",
            "category_rationale": (
                "Task04 clean_corpus_v1: локально очищенный код/документация (28 источников); "
                "включён в 50M V3 pretraining по Q-SCOPE-01 (2026-12-30); не входит в активный "
                "V2 и не оформлен материалом каталога в этом расширении."
            ),
            "task04_group": src["group"],
            "task04_excluded": src.get("excluded", {}),
            "task04_manifest_path": manifest_rel,
            "task04_manifest_sha256": src.get("manifest_sha256"),
            "token_est": token_est_by_id.get(sid),
            "synthetic": False,
            "owner_decision_ref": (
                "owner_decision_session_50m_v3_v1/TECHCORE_OWNER_DECISIONS_50M_V3_V1.json#Q-SCOPE-01"
            ),
            "extension_membership": "v3_extension_50m_v3_v1",
            "registered_in": (
                "Task04 clean_corpus_manifest.json (techcore.task08.clean_corpus.v1) + "
                "owner_decision_session_50m_v3_v1 (Q-SCOPE-01, 2026-12-30)"
            ),
            "upstream_ref": (
                f"D:/coding/LLM_task04/clean_corpus_manifest.json#sources_list[source_id={sid}]"
            ),
            "notes": (
                f"Task04 clean_corpus_v1, group={src['group']}, commit={commit}; files="
                f"{src['file_count']}, bytes={src['total_bytes']}. Source manifest: "
                f"{manifest_rel} (sha256={src.get('manifest_sha256')}). Staging license map: "
                + (
                    "есть запись"
                    if any(x.get("source_id") == sid for x in staging_map.get("sources", []))
                    else "записи нет (лицензия из clean_corpus_manifest/source_manifest)"
                )
                + ". legal_clean_claim=false."
            ),
            "processed_corpus_materials": [],
            "materials": [],
        }
        for field in REQUIRED_TASK04_FIELDS:
            if field not in entry:
                raise RuntimeError(f"internal: missing required field {field} for {sid}")
        sources.append(entry)
        added_ids.append(sid)
    assert len(added_ids) == 28

    new_counts = compute_counts(sources)
    registry["counts"] = new_counts

    task04_inputs = {
        "clean_corpus_manifest": {
            "path": "D:/coding/LLM_task04/clean_corpus_manifest.json",
            "bytes": len(CLEAN_MANIFEST.read_bytes()),
            "sha256": sha256_file(CLEAN_MANIFEST),
        },
        "staging_license_map": {
            "path": "D:/coding/LLM_task04/staging_license_map.json",
            "bytes": len(STAGING_LICENSE_MAP.read_bytes()),
            "sha256": sha256_file(STAGING_LICENSE_MAP),
        },
        "candidate_merged_manifest": file_ref(
            CANDIDATE_MANIFEST, "candidate_merged_dataset_v1/manifest.json"
        ),
        "owner_decisions": file_ref(
            OWNER_DECISIONS,
            "owner_decision_session_50m_v3_v1/TECHCORE_OWNER_DECISIONS_50M_V3_V1.json",
        ),
        "clean_corpus_dir": {
            "path": "D:/coding/LLM_task04/clean_corpus_v1",
            "files": clean_manifest["total_files"],
            "bytes": clean_manifest["total_bytes"],
            "source_count": clean_manifest["sources"],
        },
    }

    registry["extension"] = {
        "extension_id": "v3_extension_50m_v3_v1",
        "schema": "techcore.unified.source_registry.v3_extension/1",
        "status": "EXTENSION_CANDIDATE_NOT_CANONICAL",
        "created_utc": CREATED_UTC,
        "owner_scope_note": OWNER_SCOPE_NOTE,
        "based_on": {
            "path": "techcore_unified_dataset/source_registry.json",
            "bytes": len(canon_reg_bytes),
            "sha256": sha256_bytes(canon_reg_bytes),
        },
        "canonical_files_modified": False,
        "added_task04_sources": 28,
        "augmented_existing_sources": ["int-persona-v2"],
        "total_sources_before": 97,
        "total_sources_after": len(sources),
        "counts_before": before_counts,
        "ext_added_by_kind": {"upstream": 28},
        "ext_added_by_category": {"PRETRAINING": 28},
        "ext_added_by_verification": {"PASS": 28},
        "int_persona_v2_update": {
            "action": "augmented_existing_entry_in_place",
            "reason": (
                "Canonical registry already contains int-persona-v2; a second entry would "
                "duplicate source_id and fail load_registry()."
            ),
            "synthetic": True,
            "attribution_required": False,
            "share_alike": False,
            "previous_share_alike": ip_before_share,
            "license_id": "LIC-INT-PERSONA-V2",
            "source_kind": "internal",
            "owner_decision_ref": ip["owner_decision_ref"],
        },
        "task04_inputs": task04_inputs,
        "notes": [
            "28 Task04 sources appended in clean_corpus_manifest sources_list order.",
            "int-persona-v2 existed in canonical registry (97 sources); its entry was augmented, not duplicated (total 97 + 28 = 125).",
            "counts.by_kind/by_category/by_verification/collected_locally/with_local_material_sha256 recomputed from final sources list.",
            "Only this new directory is written; canonical registry/manifest/V3 code are untouched.",
        ],
    }

    reg_bytes = pretty_bytes(registry)
    OUT_REGISTRY.write_bytes(reg_bytes)
    reg_sha = sha256_bytes(reg_bytes)

    # --- unified manifest: redirect refs.source_registry to the new registry --
    manifest = copy.deepcopy(canon_manifest)
    manifest["refs"]["source_registry"] = {
        "path": REG_REL,
        "bytes": len(reg_bytes),
        "sha256": reg_sha,
    }
    manifest["extension"] = {
        "extension_id": "v3_extension_50m_v3_v1",
        "schema": "techcore.unified.manifest.v3_extension/1",
        "status": "EXTENSION_CANDIDATE_NOT_CANONICAL",
        "created_utc": CREATED_UTC,
        "owner_scope_note": OWNER_SCOPE_NOTE,
        "based_on": {
            "path": "techcore_unified_dataset/manifest.json",
            "bytes": len(canon_manifest_bytes),
            "sha256": sha256_bytes(canon_manifest_bytes),
        },
        "canonical_files_modified": False,
        "source_registry_override": {
            "path": REG_REL,
            "bytes": len(reg_bytes),
            "sha256": reg_sha,
            "canonical_path": "techcore_unified_dataset/source_registry.json",
            "canonical_sha256": sha256_bytes(canon_reg_bytes),
            "added_task04_sources": 28,
            "augmented_existing_sources": ["int-persona-v2"],
            "sources_total": len(sources),
            "counts": new_counts,
        },
        "materials_catalog_unchanged": True,
        "materials_total": len(manifest["materials"]),
        "quarantine_unchanged": True,
        "quarantine_index_ref": file_ref(
            QUARANTINE_INDEX, "techcore_unified_dataset/quarantine/INDEX.json"
        ),
        "new_sources_not_yet_catalogued_as_materials": added_ids,
        "note": (
            "Изменён только refs.source_registry (path/bytes/sha256) и добавлен блок extension; "
            "materials, counts, categories, blockers, known_defects, policy и quarantine "
            "идентичны каноническому manifest. 28 Task04 источников пока не оформлены "
            "материалами каталога (materials_total остаётся 44); это отдельный шаг "
            "каталогизации, не выполняемый здесь."
        ),
    }
    man_bytes = pretty_bytes(manifest)
    OUT_MANIFEST.write_bytes(man_bytes)
    man_sha = sha256_bytes(man_bytes)

    summary = {
        "status": "EXTENSION_BUILT",
        "created_utc": CREATED_UTC,
        "registry": {
            "path": str(OUT_REGISTRY),
            "rel_path": REG_REL,
            "bytes": len(reg_bytes),
            "sha256": reg_sha,
            "sources_total": len(sources),
            "counts": new_counts,
            "license_ids_added": [task04_license_id(x) for x in added_ids],
            "int_persona_v2": {
                "synthetic": ip["synthetic"],
                "attribution_required": ip["attribution_required"],
                "share_alike": ip["share_alike"],
                "license_id": ip["license_id"],
                "source_kind": ip["source_kind"],
                "owner_decision_ref": ip["owner_decision_ref"],
            },
        },
        "manifest": {
            "path": str(OUT_MANIFEST),
            "rel_path": MAN_REL,
            "bytes": len(man_bytes),
            "sha256": man_sha,
            "refs_source_registry": manifest["refs"]["source_registry"],
            "materials_total": len(manifest["materials"]),
        },
        "based_on": {
            "canonical_registry": {
                "path": str(CANON_REGISTRY),
                "bytes": len(canon_reg_bytes),
                "sha256": sha256_bytes(canon_reg_bytes),
            },
            "canonical_manifest": {
                "path": str(CANON_MANIFEST),
                "bytes": len(canon_manifest_bytes),
                "sha256": sha256_bytes(canon_manifest_bytes),
            },
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
