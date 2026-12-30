# -*- coding: utf-8 -*-
"""Tests for v3/build_dataset_v3.py (fail-closed V3 dataset builder; no training).

All tests work on synthetic temporary project roots with a read-only copy of
the real tokenizer; legacy V2 directories in the real project are never
touched.  The tests cover allowlist/quarantine/licence gates, corrupted inputs,
role-contract rejections, conversation-aware packing, overflow policy,
exact/near duplicates, component-based split disjointness, reproducibility,
tamper detection in ``check_split``, protected output paths and CLI exit codes.
"""

import contextlib
import copy
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from v3.build_dataset_v3 import (  # noqa: E402
    ALGORITHM_NAME,
    ALGORITHM_VERSION,
    ALLOWLIST_V3,
    ASSISTANT_ID,
    BUILDER_REL_PATH,
    DEFAULT_SEQ_LEN,
    EOS_ID,
    FORMAT_VERSION,
    LEDGER_VERSION,
    OUTPUT_FILENAMES,
    OWNER_APPROVAL_SCHEMA,
    PRETRAIN_SOURCES_V3,
    PROCESSED_FILENAMES,
    PROTECTED_RELATIVE_PATHS,
    REQUIRED_OWNER_DECISIONS,
    SFT_DIRECTION,
    SFT_OVERFLOW_POLICIES,
    SFT_SOURCES_V3,
    SPLIT_VERSION,
    USER_ID,
    VOCAB_SIZE,
    BuilderError,
    build_v3_dataset,
    builder_fingerprint,
    canonical_json_bytes,
    check_split,
    json_line,
    load_owner_approval,
    load_registry,
    main,
    preflight_sources,
    pretty_json_bytes,
    sha256_bytes,
    sha256_json,
    split_components,
)

TOKENIZER_SRC = os.path.join(ROOT, "data", "tokenizer.json")

TINY_TEXTS = [
    "Rust ownership and borrowing rules explained simply for beginners.",
    "Cargo builds and tests packages inside a deterministic workspace.",
    "Pattern matching with enums and options in the Rust language.",
    "Traits and generics provide zero cost abstraction in Rust code.",
]


def _u(text):
    return {"role": "user", "content": text}


def _a(text):
    return {"role": "assistant", "content": text}


def _default_pretrain():
    return [
        _pre("1", TINY_TEXTS[0], "docs-rust-book", "en"),
        _pre("2", TINY_TEXTS[1], "docs-rust-book", "en"),
        _pre("3", TINY_TEXTS[2], "docs-rust-book", "en"),
        _pre("1", TINY_TEXTS[3], "docs-cpython", "en"),
        _pre("1", "Excluded documentation record that must never be read.", "docs-mdn-en", "en",
             license="CC-BY-SA-4.0"),
    ]


def _default_sft():
    return [
        _sft("1", [_u("Что такое владение?"), _a("Владение гарантирует безопасность памяти.")], lang="ru"),
        _sft("2", [_u("Explain borrowing."), _a("Borrowing allows references without taking ownership.")], lang="en"),
        _sft("3", [_u("Как собрать проект?"), _a("Используйте Cargo build.")], lang="ru"),
        _sft("4", [_u("Что такое trait?"), _a("Trait описывает общее поведение типов.")], lang="ru"),
        _sft("5", [_u("Привет"), _a("Здравствуйте")], lang="ru", messages=[
            {"role": "system", "content": "sys"},
            _u("Привет"),
            _a("Здравствуйте"),
        ]),
        _sft("6", [_u("Что такое владение?"), _a("Владение гарантирует безопасность памяти.")], lang="ru"),
        _sft("7", [_u("long"), _a("слово " * 120)], lang="ru"),
        {
            "id": "qa-ru-stackoverflow:1", "source": "qa-ru-stackoverflow",
            "source_url": "https://example.org/qa-ru-stackoverflow",
            "license": "CC-BY-SA-4.0", "license_verified": True, "retrieved_at": "2026-12-23",
            "stage": "sft", "lang": "ru",
            "messages": [_u("q"), _a("a")], "sha256": "2" * 64,
            "token_count": None, "token_est": 2, "filter_flags": [],
        },
    ]


def _reg_source(sid, **over):
    ent = {
        "source_id": sid,
        "name": f"Source {sid}",
        "primary_url": f"https://example.org/{sid}",
        "urls": [f"https://example.org/{sid}"],
        "license_id": "LIC-" + sid.upper().replace("-", "_"),
        "license": "MIT OR Apache-2.0",
        "license_status": "PASS",
        "ai_training": "allowed",
        "attribution_required": True,
        "share_alike": "unknown",
        "verification_status": "PASS",
    }
    ent.update(over)
    return ent


def _base_registry_sources():
    srcs = [_reg_source(s) for s in ALLOWLIST_V3]
    srcs.extend([
        _reg_source("docs-mdn-en", license="CC-BY-SA-4.0", license_status="PARTIAL",
                    ai_training="allowed_with_conditions", share_alike="conditional",
                    verification_status="PARTIAL"),
        _reg_source("qa-ru-stackoverflow", license="CC-BY-SA-4.0", share_alike="required"),
        _reg_source("wiki-en-ru", license="CC-BY-SA-4.0", share_alike="required"),
        _reg_source("qa-habr-its5q", license_status="UNKNOWN", ai_training="unknown",
                    verification_status="PENDING", share_alike="unknown"),
    ])
    return srcs


def _default_materials():
    mats = []
    for sid in ALLOWLIST_V3:
        cat = "SFT" if sid in SFT_SOURCES_V3 else "PRETRAINING"
        mats.append({
            "material_id": "MAT-" + sid.upper(),
            "category": cat,
            "status": "INCLUDED_ACTIVE_V2",
            "source_ids": [sid],
        })
    mats.append({
        "material_id": "QUAR-HABR-V2",
        "category": "QUARANTINE",
        "status": "QUARANTINED",
        "source_ids": ["qa-habr-its5q"],
    })
    return mats


def _default_quarantine():
    return {
        "source_ids": ["docs-archwiki", "wiki-en-ru", "se-unix"],
        "material_ids": ["QUAR-HABR-V1"],
        "quarantined_sources": [{"source_id": "qa-habr-its5q"}],
    }


def _pre(rid, body, source="docs-rust-book", lang="en", **over):
    rec = {
        "id": f"{source}:{rid}",
        "source": source,
        "source_url": f"https://example.org/{source}",
        "license": "MIT OR Apache-2.0",
        "license_verified": True,
        "retrieved_at": "2026-12-23",
        "stage": "pretrain",
        "lang": lang,
        "text": body,
        "sha256": "0" * 64,
        "token_count": None,
        "token_est": max(1, len(body) // 4),
        "filter_flags": [],
    }
    rec.update(over)
    return rec


def _sft(rid, msgs, source="qa-oasst2", lang="ru", **over):
    rec = {
        "id": f"{source}:{rid}",
        "source": source,
        "source_url": f"https://example.org/{source}",
        "license": "Apache-2.0",
        "license_verified": True,
        "retrieved_at": "2026-12-23",
        "stage": "sft",
        "lang": lang,
        "messages": msgs,
        "sha256": "1" * 64,
        "token_count": None,
        "token_est": 5,
        "filter_flags": [],
    }
    rec.update(over)
    return rec


def _dump_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _dump_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _default_approval():
    return {
        "schema": OWNER_APPROVAL_SCHEMA,
        "decisions": {
            d: {"status": "APPROVED", "ref": f"TEST-ONLY:{d}"} for d in REQUIRED_OWNER_DECISIONS
        },
    }


def _expect_error(tc, code, fn, *args, **kwargs):
    with tc.assertRaises(BuilderError) as cm:
        fn(*args, **kwargs)
    tc.assertEqual(cm.exception.code, code, msg=str(cm.exception))
    return cm.exception


class _Fixture:
    """Synthetic project root with V2-style inputs, registries and approval."""

    def __init__(
        self,
        tmpdir,
        *,
        pretrain=None,
        sft=None,
        registry_sources=None,
        materials=None,
        quarantine="default",
        quarantine_index_present=True,
        approval="default",
        notice="TEST ONLY NOTICE\n",
        write_processed_v2=None,
    ):
        self.root = Path(tmpdir)
        self.pretrain = _default_pretrain() if pretrain is None else list(pretrain)
        self.sft = _default_sft() if sft is None else list(sft)
        self.registry_sources = _base_registry_sources() if registry_sources is None else list(registry_sources)
        self.materials = _default_materials() if materials is None else list(materials)
        self.quarantine = _default_quarantine() if quarantine == "default" else quarantine
        self.quarantine_index_present = quarantine_index_present
        self.approval = _default_approval() if approval == "default" else approval
        self.notice = notice
        self.write_processed_v2 = write_processed_v2
        self._materialize()

    def _materialize(self):
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "data").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TOKENIZER_SRC, self.root / "data" / "tokenizer.json")
        uni = self.root / "techcore_unified_dataset"
        uni.mkdir(parents=True, exist_ok=True)
        _dump_json(uni / "source_registry.json", {"sources": self.registry_sources})
        reg_sha = hashlib.sha256((uni / "source_registry.json").read_bytes()).hexdigest()
        _dump_json(uni / "manifest.json", {
            "materials": self.materials,
            "refs": {
                "source_registry": {
                    "path": "techcore_unified_dataset/source_registry.json",
                    "sha256": reg_sha,
                }
            },
        })
        if self.quarantine_index_present and self.quarantine is not None:
            _dump_json(uni / "quarantine" / "INDEX.json", self.quarantine)
        p2 = self.root / "data" / "processed_v2"
        p2.mkdir(parents=True, exist_ok=True)
        _dump_jsonl(p2 / "pretrain.jsonl", self.pretrain)
        _dump_jsonl(p2 / "sft_raw.jsonl", self.sft)
        if self.approval is not None:
            _dump_json(self.root / "approval.json", self.approval)
        if self.notice is not None:
            (self.root / "NOTICE.txt").write_text(self.notice, encoding="utf-8", newline="\n")
        if self.write_processed_v2:
            for name, content in self.write_processed_v2.items():
                p = p2 / name
                p.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, str):
                    p.write_text(content, encoding="utf-8", newline="\n")
                else:
                    p.write_bytes(content)

    def args(self, **over):
        a = {
            "root": str(self.root),
            "sources": ",".join(ALLOWLIST_V3),
            "seq_len": 64,
            "overflow_policy": "reject",
            "val_fraction": 0.25,
            "seed": 1,
            "pretrain_input": "data/processed_v2/pretrain.jsonl",
            "sft_input": "data/processed_v2/sft_raw.jsonl",
            "registry": "techcore_unified_dataset/source_registry.json",
            "unified_manifest": "techcore_unified_dataset/manifest.json",
            "tokenizer": "data/tokenizer.json",
            "out_processed": "data/processed_v3",
            "out_split": "data/splits/v3",
            "notice": "NOTICE.txt",
            "owner_approval": "approval.json",
            "dry_run": False,
        }
        a.update(over)
        return a

    @property
    def split_dir(self):
        return self.root / "data" / "splits" / "v3"

    @property
    def proc_dir(self):
        return self.root / "data" / "processed_v3"


def _tree_hashes(base):
    out = {}
    if not base.exists():
        return out
    for p in sorted(base.rglob("*")):
        if p.is_file():
            out[p.relative_to(base).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _clone_built_root(src_root, dst_root):
    shutil.copytree(src_root, dst_root)
    return Path(dst_root)


class TestDryRunAndRealBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_builder_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fx(self, name="p", **kw):
        return _Fixture(self.tmp / name, **kw)

    def test_dry_run_writes_nothing_and_reports_contract(self):
        fx = self._fx(approval=None, notice=None)
        res = build_v3_dataset(fx.args(dry_run=True), now_utc="2026-01-01T00:00:00Z")
        self.assertEqual(res["status"], "DRY_RUN_OK")
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["written"], [])
        self.assertTrue(res["no_files_written"])
        self.assertEqual(res["split_version"], SPLIT_VERSION)
        self.assertEqual(res["seq_len"], 64)
        self.assertEqual(res["overflow_policy"], "reject")
        self.assertEqual(res["sources"], list(ALLOWLIST_V3))
        self.assertFalse(fx.proc_dir.exists())
        self.assertFalse(fx.split_dir.exists())
        self.assertEqual(list(fx.root.rglob("*.bin")), [])
        self.assertEqual(list(fx.root.rglob("*.tmp-v3build")), [])

        led = res["th01_ledger"]
        self.assertEqual(led["ledger_version"], LEDGER_VERSION)
        self.assertEqual(led["seq_len"], 64)
        self.assertEqual(led["overflow_policy"], "reject")
        self.assertEqual(led["docs_total"], 7)
        self.assertEqual(led["docs_accepted"], 4)
        self.assertEqual(led["docs_rejected"], 3)
        self.assertEqual(
            led["rejected_by_reason"],
            {"DIALOG_EXCEEDS_SEQ_LEN": 1, "EXACT_DUPLICATE": 1, "ROLE_NOT_ALLOWED": 1},
        )
        self.assertAlmostEqual(led["document_coverage"], 4 / 7)
        self.assertEqual(led["full_dialog_units"], 4)
        self.assertEqual(led["turn_pair_units"], 0)
        # Corpus-level denominators (non-tautological): rejected assistant
        # turns (role-invalid :5, exact duplicate :6, overflow :7) contribute
        # 3 expected EOS targets on top of the 4 accepted units.
        self.assertEqual(led["eos_targets_total"], 7)
        self.assertEqual(led["eos_targets_in_windows"], 4)
        self.assertEqual(led["eos_targets_in_rejected_docs"], 3)
        self.assertEqual(led["eos_targets_in_accepted_units"], 4)
        self.assertAlmostEqual(led["eos_coverage"], 4 / 7)
        # Token-weighted prompt+response share over role-valid full dialogs
        # (accepted + exact duplicate + overflow), strictly below 1.0 here.
        self.assertEqual(
            led["full_prompt_response_tokens_total"],
            led["full_prompt_response_tokens_in_windows"]
            + sum(
                r["expected_canonical_tokens"] for r in res["rejected"]
                if isinstance(r.get("expected_canonical_tokens"), int)
            ),
        )
        self.assertGreater(led["full_prompt_response_tokens_in_windows"], 0)
        self.assertGreater(led["full_prompt_response_tokens_total"], led["full_prompt_response_tokens_in_windows"])
        self.assertAlmostEqual(
            led["full_prompt_response_share"],
            led["full_prompt_response_tokens_in_windows"] / led["full_prompt_response_tokens_total"],
        )
        self.assertLess(led["full_prompt_response_share"], 1.0)
        self.assertEqual(led["role_marker_preservation"], 1.0)
        self.assertEqual(led["status"], "CANDIDATE")
        self.assertEqual(led["mode"], "DRY_RUN")
        # Explicit fail-closed threshold evaluation; never an approval/PASS.
        te = led["threshold_evaluation"]
        self.assertEqual(te["schema"], "techcore.v3.th01_threshold_evaluation/1")
        self.assertEqual(te["thresholds_ref"], "TH-01")
        self.assertEqual(te["technical_verification"], "NOT_VERIFIED")
        self.assertIs(te["threshold_evaluation_does_not_authorize_training"], True)
        self.assertEqual(te["mode"], "DRY_RUN")
        self.assertEqual(te["thresholds"]["document_coverage"], 0.95)
        self.assertEqual(te["thresholds"]["eos_coverage"], 0.95)
        self.assertEqual(te["thresholds"]["full_prompt_response_share"], 0.90)
        self.assertEqual(te["thresholds"]["role_marker_preservation"], 0.95)
        self.assertEqual(te["thresholds"]["min_epochs"], 1.0)
        self.assertEqual(te["checks"]["document_coverage"]["status"], "FAIL")
        self.assertEqual(te["checks"]["eos_coverage"]["status"], "FAIL")
        self.assertEqual(te["checks"]["full_prompt_response_share"]["status"], "FAIL")
        self.assertEqual(te["checks"]["role_marker_preservation"]["status"], "PASS")
        self.assertEqual(te["checks"]["epochs"]["status"], "NOT_EVALUATED")
        self.assertEqual(te["checks"]["epochs"]["reason"], "PENDING_TH-09")
        self.assertEqual(te["dry_run"]["status"], "EXECUTED_CANDIDATE_DRY_RUN_NOT_FROZEN_CORPUS")
        self.assertEqual(te["status"], "THRESHOLDS_NOT_MET")
        self.assertEqual(len(te["residual_open_items"]), 3)
        self.assertEqual(led["thresholds_ref"], "TH-01")
        self.assertIsNone(led["split_manifest_sha256"])
        self.assertEqual(led["epoch_plan"]["status"], "PENDING_TH-09")
        self.assertEqual(led["by_source"]["qa-oasst2"]["docs_total"], 7)
        self.assertEqual(led["by_source"]["qa-oasst2"]["docs_accepted"], 4)
        self.assertEqual(led["by_source"]["qa-oasst2"]["label_tokens"], led["assistant_target_tokens"])
        self.assertEqual(sum(v["docs_total"] for v in led["by_lang"].values()), 7)
        self.assertEqual(sum(v["label_tokens"] for v in led["by_lang"].values()), led["assistant_target_tokens"])
        self.assertEqual(set(led["by_lang"]), {"ru", "en"})
        self.assertEqual(
            res["excluded_sources"],
            {"docs-mdn-en": 1, "qa-ru-stackoverflow": 1},
        )
        self.assertEqual(res["dedup"]["pretrain_exact_duplicates_linked"], 0)
        self.assertEqual(res["dedup"]["sft_exact_duplicates_dropped"], 1)
        # dry-run does not require approval or notice files at all
        res2 = build_v3_dataset(
            fx.args(dry_run=True, owner_approval="nope.json", notice="nope.txt"),
            now_utc="2026-01-01T00:00:00Z",
        )
        self.assertEqual(res2["status"], "DRY_RUN_OK")
        self.assertEqual(res, res2)

    def test_real_build_fail_closed_without_owner_approval(self):
        # default dry-run flag omitted -> real build; no approval file exists
        fx = self._fx("noapproval", approval=None)
        _expect_error(self, "OWNER_APPROVAL_MISSING", build_v3_dataset, fx.args(), now_utc="2026-01-01T00:00:00Z")
        self.assertFalse(fx.proc_dir.exists())
        self.assertFalse(fx.split_dir.exists())

        # explicit None approval
        _expect_error(self, "OWNER_APPROVAL_MISSING", build_v3_dataset,
                      fx.args(owner_approval=None), now_utc="2026-01-01T00:00:00Z")

        # invalid approval file
        (fx.root / "bad.json").write_text("{broken", encoding="utf-8")
        _expect_error(self, "OWNER_APPROVAL_INVALID_JSON", build_v3_dataset,
                      fx.args(owner_approval="bad.json"), now_utc="2026-01-01T00:00:00Z")
        (fx.root / "bad.json").write_text(json.dumps({"schema": "wrong", "decisions": {}}), encoding="utf-8")
        _expect_error(self, "OWNER_APPROVAL_INVALID", build_v3_dataset,
                      fx.args(owner_approval="bad.json"), now_utc="2026-01-01T00:00:00Z")
        (fx.root / "bad.json").write_text(json.dumps({"schema": OWNER_APPROVAL_SCHEMA, "decisions": []}), encoding="utf-8")
        _expect_error(self, "OWNER_APPROVAL_INVALID", build_v3_dataset,
                      fx.args(owner_approval="bad.json"), now_utc="2026-01-01T00:00:00Z")

        # pending decision
        appr = _default_approval()
        appr["decisions"]["Q-TH-01"]["status"] = "PENDING"
        _dump_json(fx.root / "pending.json", appr)
        exc = _expect_error(self, "OWNER_DECISIONS_NOT_APPROVED", build_v3_dataset,
                            fx.args(owner_approval="pending.json"), now_utc="2026-01-01T00:00:00Z")
        self.assertEqual(exc.details["missing"], ["Q-TH-01"])

        # missing decision entirely
        appr = _default_approval()
        del appr["decisions"]["TH-09"]
        _dump_json(fx.root / "missing_dec.json", appr)
        exc = _expect_error(self, "OWNER_DECISIONS_NOT_APPROVED", build_v3_dataset,
                            fx.args(owner_approval="missing_dec.json"), now_utc="2026-01-01T00:00:00Z")
        self.assertEqual(exc.details["missing"], ["TH-09"])

        # empty ref is not a decision
        appr = _default_approval()
        appr["decisions"]["Q-LEG-03"]["ref"] = "   "
        _dump_json(fx.root / "emptyref.json", appr)
        exc = _expect_error(self, "OWNER_DECISIONS_NOT_APPROVED", build_v3_dataset,
                            fx.args(owner_approval="emptyref.json"), now_utc="2026-01-01T00:00:00Z")
        self.assertEqual(exc.details["missing"], ["Q-LEG-03"])
        self.assertFalse(fx.proc_dir.exists() or fx.split_dir.exists())

    def test_real_build_requires_notice(self):
        fx = self._fx("notice", notice=None)
        _expect_error(self, "NOTICE_MISSING", build_v3_dataset, fx.args(notice=None), now_utc="2026-01-01T00:00:00Z")
        _expect_error(self, "NOTICE_MISSING", build_v3_dataset, fx.args(notice="missing_notice.txt"), now_utc="2026-01-01T00:00:00Z")
        (fx.root / "empty_notice.txt").write_text("   \n\n", encoding="utf-8")
        _expect_error(self, "NOTICE_EMPTY", build_v3_dataset, fx.args(notice="empty_notice.txt"), now_utc="2026-01-01T00:00:00Z")
        outside = self.tmp / "outside_notice.txt"
        outside.write_text("NOTICE outside root\n", encoding="utf-8")
        _expect_error(self, "NOTICE_OUTSIDE_ROOT", build_v3_dataset, fx.args(notice=str(outside)), now_utc="2026-01-01T00:00:00Z")
        self.assertFalse(fx.proc_dir.exists() or fx.split_dir.exists())
        # valid approval + notice builds
        fx2 = self._fx("notice_ok")
        res = build_v3_dataset(fx2.args(), now_utc="2026-01-01T00:00:00Z")
        self.assertEqual(res["status"], "BUILT")

    def test_owner_approval_loader_unit(self):
        fx = self._fx("loader", approval=None)
        _expect_error(self, "OWNER_APPROVAL_MISSING", load_owner_approval, fx.root / "nope.json")
        (fx.root / "a.json").write_text(json.dumps(_default_approval()), encoding="utf-8")
        loaded = load_owner_approval(fx.root / "a.json")
        self.assertEqual(loaded["schema"], OWNER_APPROVAL_SCHEMA)
        self.assertEqual(loaded["refs"], {d: f"TEST-ONLY:{d}" for d in REQUIRED_OWNER_DECISIONS})
        self.assertEqual(loaded["sha256"], hashlib.sha256((fx.root / "a.json").read_bytes()).hexdigest())
        # status normalisation accepts lower-case approved
        appr = _default_approval()
        for d in appr["decisions"].values():
            d["status"] = "approved"
        _dump_json(fx.root / "b.json", appr)
        self.assertEqual(load_owner_approval(fx.root / "b.json")["refs"]["Q-SCOPE-01"], "TEST-ONLY:Q-SCOPE-01")
        # non-object decisions entry rejected
        appr = _default_approval()
        appr["decisions"]["Q-DATA-06"] = "APPROVED"
        _dump_json(fx.root / "c.json", appr)
        _expect_error(self, "OWNER_DECISIONS_NOT_APPROVED", load_owner_approval, fx.root / "c.json")

    def test_build_check_and_reproducibility(self):
        fx = self._fx("main")
        res = build_v3_dataset(fx.args(), now_utc="2026-01-01T00:00:00Z")
        self.assertEqual(res["status"], "BUILT")
        self.assertFalse(res["dry_run"])
        self.assertEqual(len(res["written"]), 13)
        self.assertEqual(list(fx.root.rglob("*.tmp-v3build")), [])
        for name in list(OUTPUT_FILENAMES.values()) + ["manifest.json"]:
            self.assertTrue((fx.split_dir / name).is_file(), name)
        for name in PROCESSED_FILENAMES.values():
            self.assertTrue((fx.proc_dir / name).is_file(), name)
        split_entries = sorted(p.name for p in fx.split_dir.iterdir())
        self.assertEqual(split_entries, sorted(list(OUTPUT_FILENAMES.values()) + ["manifest.json"]))
        proc_entries = sorted(p.name for p in fx.proc_dir.iterdir())
        self.assertEqual(proc_entries, sorted(PROCESSED_FILENAMES.values()))

        manifest = json.loads((fx.split_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["format_version"], FORMAT_VERSION)
        self.assertEqual(manifest["split_version"], "v3")
        self.assertEqual(manifest["status"], "CANDIDATE")
        self.assertEqual(manifest["algorithm"]["name"], ALGORITHM_NAME)
        self.assertEqual(manifest["algorithm"]["version"], ALGORITHM_VERSION)
        self.assertEqual(manifest["required_owner_decisions"], list(REQUIRED_OWNER_DECISIONS))
        self.assertEqual(sorted(manifest["approval_refs"]), sorted(REQUIRED_OWNER_DECISIONS))
        for d in REQUIRED_OWNER_DECISIONS:
            self.assertEqual(manifest["approval_refs"][d], f"TEST-ONLY:{d}")
        self.assertEqual(manifest["builder"], builder_fingerprint())
        self.assertEqual(manifest["builder"]["path"], BUILDER_REL_PATH)
        self.assertEqual(manifest["created_utc"], "2026-01-01T00:00:00Z")
        self.assertEqual(manifest["params"]["seq_len"], 64)
        self.assertEqual(manifest["params"]["overflow_policy"], "reject")
        self.assertEqual(manifest["params"]["val_fraction"], 0.25)
        self.assertEqual(manifest["seed"], 1)
        self.assertEqual(manifest["tokenizer"]["vocab_size"], VOCAB_SIZE)
        self.assertEqual(manifest["tokenizer"]["eos_id"], EOS_ID)
        self.assertEqual(manifest["tokenizer"]["user_id"], USER_ID)
        self.assertEqual(manifest["tokenizer"]["assistant_id"], ASSISTANT_ID)
        self.assertEqual(set(manifest["outputs"]), set(OUTPUT_FILENAMES))
        self.assertEqual(set(manifest["processed_outputs"]), set(PROCESSED_FILENAMES))
        self.assertEqual(manifest["notice"]["path"], "NOTICE.txt")
        self.assertEqual(manifest["quarantine_guard"]["hits"], [])
        self.assertEqual(manifest["integrity"]["excluded_sources_present"], [])
        self.assertTrue(manifest["integrity"]["train_val_disjoint"])
        self.assertEqual(manifest["integrity"]["sft_turn_pair_units"], 0)

        # output fingerprints match files on disk
        for k, ent in manifest["outputs"].items():
            p = fx.root / ent["path"]
            data = p.read_bytes()
            self.assertEqual(ent["path"], f"data/splits/v3/{OUTPUT_FILENAMES[k]}")
            self.assertEqual(ent["bytes"], len(data), k)
            self.assertEqual(ent["sha256"], hashlib.sha256(data).hexdigest(), k)
        for k, ent in manifest["processed_outputs"].items():
            p = fx.root / ent["path"]
            data = p.read_bytes()
            self.assertEqual(ent["path"], f"data/processed_v3/{PROCESSED_FILENAMES[k]}")
            self.assertEqual(ent["bytes"], len(data), k)
            self.assertEqual(ent["sha256"], hashlib.sha256(data).hexdigest(), k)

        # self-hash contract
        m_no_id = {k: v for k, v in manifest.items() if k != "manifest_id"}
        self.assertEqual(sha256_json(m_no_id), manifest["manifest_id"])
        core_view = {
            k: v for k, v in m_no_id.items()
            if k not in {"manifest_core_sha256", "outputs", "processed_outputs", "created_utc"}
        }
        self.assertEqual(sha256_json(core_view), manifest["manifest_core_sha256"])
        self.assertEqual(canonical_json_bytes({"b": 1, "a": 2}), b'{"a":2,"b":1}')

        # ledger binding and metrics
        ledger = json.loads((fx.split_dir / "sft_th01_ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(ledger["split_manifest_sha256"], manifest["manifest_core_sha256"])
        self.assertEqual(ledger["docs_total"], 7)
        self.assertEqual(ledger["docs_accepted"], 4)
        self.assertEqual(ledger["docs_rejected"], 3)
        # Non-tautological corpus denominators: 4 accepted EOS targets +
        # 3 rejected assistant turns (role-invalid :5, exact dup :6, overflow :7).
        self.assertEqual(ledger["eos_targets_total"], 7)
        self.assertEqual(ledger["eos_targets_in_windows"], 4)
        self.assertEqual(ledger["eos_targets_in_accepted_units"], 4)
        self.assertEqual(ledger["eos_targets_in_rejected_docs"], 3)
        self.assertAlmostEqual(ledger["eos_coverage"], 4 / 7)
        rejected_for_ledger = [
            json.loads(line)
            for line in (fx.split_dir / "sft_rejected.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rejected_token_sum = sum(
            r["expected_canonical_tokens"] for r in rejected_for_ledger
            if isinstance(r.get("expected_canonical_tokens"), int)
        )
        self.assertEqual(
            ledger["full_prompt_response_tokens_total"],
            ledger["full_prompt_response_tokens_in_windows"] + rejected_token_sum,
        )
        self.assertGreater(rejected_token_sum, 0)
        self.assertAlmostEqual(
            ledger["full_prompt_response_share"],
            ledger["full_prompt_response_tokens_in_windows"] / ledger["full_prompt_response_tokens_total"],
        )
        self.assertLess(ledger["full_prompt_response_share"], 1.0)
        self.assertEqual(ledger["mode"], "BUILT")
        self.assertEqual(
            ledger["threshold_evaluation"]["status"],
            "THRESHOLDS_NOT_MET",
        )
        self.assertIsNone(ledger["threshold_evaluation"]["checks"]["epochs"]["value"])
        self.assertEqual(ledger["threshold_evaluation"]["dry_run"]["status"], "NOT_VERIFIED")
        self.assertEqual(ledger["role_marker_preserved_tokens"], ledger["assistant_target_tokens"])
        self.assertEqual(ledger["label_tokens_total"], ledger["assistant_target_tokens"])
        self.assertEqual(
            ledger["rejected_dialogs_ref"]["sha256"],
            manifest["outputs"]["sft_rejected_jsonl"]["sha256"],
        )
        self.assertEqual(ledger["rejected_dialogs_ref"]["count"], 3)

        # SFT bins/ masks contract
        seq_len = 64
        tokens = {}
        masks = {}
        for split in ("train", "val"):
            tb = (fx.split_dir / OUTPUT_FILENAMES[f"sft_{split}_tokens_bin"]).read_bytes()
            mb = (fx.split_dir / OUTPUT_FILENAMES[f"sft_{split}_mask_bin"]).read_bytes()
            windows = manifest["stats"]["sft"][split]["windows"]
            self.assertEqual(len(tb), windows * seq_len * 2)
            self.assertEqual(len(mb), windows * seq_len)
            tarr = np.frombuffer(tb, dtype="<u2")
            marr = np.frombuffer(mb, dtype="u1")
            self.assertLess(int(tarr.max()), VOCAB_SIZE)
            self.assertLessEqual(int(marr.max()), 1)
            tokens[split], masks[split] = tarr, marr
            for w in range(windows):
                off = w * seq_len
                wt = tarr[off:off + seq_len]
                wm = marr[off:off + seq_len]
                self.assertEqual(int(wm[0]), 0)
                ones = np.nonzero(wm == 1)[0]
                self.assertGreater(len(ones), 0)
                last = int(ones[-1])
                if last + 1 < seq_len:
                    self.assertTrue(np.all(wt[last + 1:] == EOS_ID))
                    self.assertTrue(np.all(wm[last + 1:] == 0))
        total_windows = sum(manifest["stats"]["sft"][s]["windows"] for s in ("train", "val"))
        self.assertEqual(total_windows, ledger["windows_train"] + ledger["windows_val"])
        self.assertEqual(sum(int(m.sum()) for m in masks.values()), ledger["assistant_target_tokens"])
        total_eos = sum(int(np.sum((m == 1) & (t == EOS_ID))) for t, m in zip(tokens.values(), masks.values()))
        self.assertEqual(total_eos, 4)
        self.assertEqual(total_eos, ledger["eos_targets_in_windows"])
        # padding recomputed from the index
        index_rows = [
            json.loads(line)
            for line in (fx.split_dir / "sft_windows_index.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(index_rows), total_windows)
        pad_sum = 0
        for row in index_rows:
            pad_sum += row["pad_tokens"]
            cursor = 0
            for u in row["units"]:
                self.assertEqual(u["start"], cursor)
                self.assertEqual(u["kind"], "full_dialog")
                self.assertTrue(u["complete"])
                self.assertEqual(u["direction"], SFT_DIRECTION)
                self.assertEqual(u["source"], "qa-oasst2")
                cursor = u["end"]
            self.assertEqual(row["pad_tokens"], seq_len - cursor)
        self.assertEqual(pad_sum, ledger["padding_tokens"])
        self.assertEqual(manifest["stats"]["sft"]["train"]["pad_tokens"] + manifest["stats"]["sft"]["val"]["pad_tokens"], pad_sum)

        # index also reflects the full record set: exactly the 4 accepted dialogs
        index_doc_ids = [u["doc_id"] for row in index_rows for u in row["units"]]
        self.assertEqual(sorted(index_doc_ids), ["qa-oasst2:1", "qa-oasst2:2", "qa-oasst2:3", "qa-oasst2:4"])

        # rejected rows
        rejected = [
            json.loads(line)
            for line in (fx.split_dir / "sft_rejected.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(rejected), 3)
        by_id = {r["doc_id"]: r for r in rejected}
        self.assertEqual(by_id["qa-oasst2:5"]["reason"], "ROLE_NOT_ALLOWED")
        self.assertEqual(by_id["qa-oasst2:6"]["reason"], "EXACT_DUPLICATE")
        self.assertIn("qa-oasst2:1", by_id["qa-oasst2:6"]["error"])
        self.assertEqual(by_id["qa-oasst2:7"]["reason"], "DIALOG_EXCEEDS_SEQ_LEN")
        self.assertEqual(by_id["qa-oasst2:7"]["stage"], "packing")
        for r in rejected:
            self.assertEqual(r["source"], "qa-oasst2")

        # pretrain bins and processed records
        pre = {}
        for split in ("train", "val"):
            data = (fx.split_dir / OUTPUT_FILENAMES[f"pretrain_{split}_bin"]).read_bytes()
            st = manifest["stats"]["pretrain"][split]
            self.assertEqual(len(data), st["bytes"])
            self.assertEqual(len(data) % 2, 0)
            arr = np.frombuffer(data, dtype="<u2")
            self.assertEqual(len(arr), st["tokens"])
            self.assertLess(int(arr.max()), VOCAB_SIZE)
            self.assertEqual(int(arr[-1]), EOS_ID)
            pre[split] = arr
        self.assertEqual(sum(len(v) for v in pre.values()), manifest["stats"]["pretrain"]["train"]["tokens"] + manifest["stats"]["pretrain"]["val"]["tokens"])
        pre_rows = [
            json.loads(line)
            for line in (fx.proc_dir / PROCESSED_FILENAMES["pretrain_jsonl"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(pre_rows), 4)
        for r in pre_rows:
            self.assertEqual(r["dataset_version"], "v3")
            self.assertEqual(r["split_version"], "v3")
            self.assertIn(r["source"], PRETRAIN_SOURCES_V3)
            self.assertIn(r["split"], ("train", "val"))
            self.assertIsInstance(r["provenance"], dict)
            self.assertIn("registry_sha256", r["provenance"])
        self.assertEqual(
            sorted(r["id"] for r in pre_rows),
            ["docs-cpython:1", "docs-rust-book:1", "docs-rust-book:2", "docs-rust-book:3"],
        )
        # train/val doc-id disjoint in processed records
        tr_ids = {r["id"] for r in pre_rows if r["split"] == "train"}
        va_ids = {r["id"] for r in pre_rows if r["split"] == "val"}
        self.assertFalse(tr_ids & va_ids)
        sft_rows = [
            json.loads(line)
            for line in (fx.proc_dir / PROCESSED_FILENAMES["sft_v3_jsonl"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(sorted(r["id"] for r in sft_rows), ["qa-oasst2:1", "qa-oasst2:2", "qa-oasst2:3", "qa-oasst2:4"])
        for r in sft_rows:
            self.assertEqual(r["direction"], SFT_DIRECTION)
            self.assertIs(r["synthetic"], False)
            self.assertEqual(r["source"], "qa-oasst2")
        excl = json.loads((fx.proc_dir / PROCESSED_FILENAMES["excluded_by_allowlist_json"]).read_text(encoding="utf-8"))
        self.assertEqual(excl["schema"], "techcore.v3.excluded_by_allowlist/1")
        self.assertEqual(excl["allowlist"], list(ALLOWLIST_V3))
        self.assertEqual(excl["excluded_sources"], {"docs-mdn-en": 1, "qa-ru-stackoverflow": 1})
        for k in excl["excluded_sources"]:
            self.assertNotIn(k, excl["allowlist"])
        for k in ALLOWLIST_V3:
            self.assertNotIn(k, excl["excluded_sources"])
        # no excluded source text leaks into processed outputs or bins
        all_processed = (
            (fx.proc_dir / PROCESSED_FILENAMES["pretrain_jsonl"]).read_text(encoding="utf-8")
            + (fx.proc_dir / PROCESSED_FILENAMES["sft_v3_jsonl"]).read_text(encoding="utf-8")
        )
        self.assertNotIn("qa-ru-stackoverflow", all_processed)
        self.assertNotIn("docs-mdn-en", all_processed)

        # check_split round-trip
        chk = check_split(fx.split_dir, root=fx.root)
        self.assertEqual(chk["status"], "CHECK_OK")
        self.assertEqual(chk["manifest_id"], res["manifest_id"])
        self.assertEqual(chk["manifest_core_sha256"], manifest["manifest_core_sha256"])
        self.assertEqual(chk["outputs_checked"], 9)
        self.assertEqual(chk["processed_outputs_checked"], 3)
        self.assertEqual(chk["docs_total"], 7)
        self.assertEqual(chk["docs_accepted"], 4)
        self.assertEqual(chk["docs_rejected"], 3)
        self.assertEqual(chk["windows"], {"train": manifest["stats"]["sft"]["train"]["windows"], "val": manifest["stats"]["sft"]["val"]["windows"]})
        self.assertEqual(chk["pretrain"], {
            "train": {"docs": manifest["stats"]["pretrain"]["train"]["docs"], "tokens": manifest["stats"]["pretrain"]["train"]["tokens"]},
            "val": {"docs": manifest["stats"]["pretrain"]["val"]["docs"], "tokens": manifest["stats"]["pretrain"]["val"]["tokens"]},
        })
        self.assertEqual(chk["th01"]["thresholds_ref"], "TH-01")
        self.assertAlmostEqual(chk["th01"]["eos_coverage"], 4 / 7)
        self.assertEqual(chk["th01"]["eos_targets_total"], 7)
        self.assertEqual(chk["th01"]["eos_targets_in_windows"], 4)
        self.assertEqual(chk["th01"]["role_marker_preservation"], 1.0)
        self.assertEqual(chk["th01"]["threshold_evaluation"]["status"], "THRESHOLDS_NOT_MET")
        self.assertAlmostEqual(
            chk["th01"]["full_prompt_response_share"],
            ledger["full_prompt_response_share"],
        )
        # check accepts manifest path directly too
        chk_m = check_split(fx.split_dir / "manifest.json", root=fx.root)
        self.assertEqual(chk_m["status"], "CHECK_OK")

        # Reproducibility: identical inputs + fixed created_utc -> byte-identical outputs
        root2 = self.tmp / "repro2"
        for rel in (
            "data/tokenizer.json", "data/processed_v2/pretrain.jsonl", "data/processed_v2/sft_raw.jsonl",
            "techcore_unified_dataset/source_registry.json", "techcore_unified_dataset/manifest.json",
            "techcore_unified_dataset/quarantine/INDEX.json", "approval.json", "NOTICE.txt",
        ):
            dst = root2 / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fx.root / rel, dst)
        res2 = build_v3_dataset(
            dict(fx.args(), root=str(root2)), now_utc="2026-01-01T00:00:00Z",
        )
        self.assertEqual(res2["manifest_id"], res["manifest_id"])
        h1, h2 = _tree_hashes(fx.proc_dir), _tree_hashes(root2 / "data" / "processed_v3")
        s1, s2 = _tree_hashes(fx.split_dir), _tree_hashes(root2 / "data" / "splits" / "v3")
        self.assertEqual(h1, h2)
        self.assertEqual(s1, s2)
        self.assertEqual(len(h1), 3)
        self.assertEqual(len(s1), 10)
        self.assertEqual(check_split(root2 / "data" / "splits" / "v3", root=root2)["manifest_id"], res["manifest_id"])

        # Different created_utc: outputs stay byte-identical, core stays identical, manifest_id changes
        root3 = self.tmp / "repro3"
        shutil.copytree(root2, root3)
        shutil.rmtree(root3 / "data" / "processed_v3", ignore_errors=True)
        shutil.rmtree(root3 / "data" / "splits" / "v3", ignore_errors=True)
        res3 = build_v3_dataset(dict(fx.args(), root=str(root3)), now_utc="2026-02-02T03:04:05Z")
        self.assertNotEqual(res3["manifest_id"], res["manifest_id"])
        self.assertEqual(res3["manifest_core_sha256"], res["manifest_core_sha256"])
        self.assertEqual(_tree_hashes(root3 / "data" / "splits" / "v3")["sft_th01_ledger.json"], s1["sft_th01_ledger.json"])
        self.assertEqual(_tree_hashes(root3 / "data" / "processed_v3"), h1)
        m3 = json.loads((root3 / "data" / "splits" / "v3" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m3["created_utc"], "2026-02-02T03:04:05Z")
        self.assertEqual(m3["manifest_id"], res3["manifest_id"])


TS = "2026-01-01T00:00:00Z"


def _mini_registry(sources=None, *, sha="r" * 64):
    srcs = {s["source_id"]: s for s in (_base_registry_sources() if sources is None else sources)}
    return {"sources": srcs, "sha256": sha}


def _mini_unified(materials=None, *, reg_sha="r" * 64):
    if materials is None:
        materials = [{
            "material_id": "M1", "category": "PRETRAINING",
            "status": "INCLUDED_ACTIVE_V2", "source_ids": ["docs-rust-book"],
        }]
    return {
        "materials": list(materials),
        "refs": {"source_registry": {"sha256": reg_sha}},
        "sha256": "u" * 64,
    }


class TestPreflightGuards(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_pre_"))
        self.reg = _mini_registry()
        self.um = _mini_unified()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _pf(self, allow, reg=None, um=None, qi=None):
        return preflight_sources(
            allow,
            self.reg if reg is None else reg,
            self.um if um is None else um,
            quarantine_index=qi,
        )

    def test_preflight_accepts_allowlisted_sources(self):
        res = self._pf(ALLOWLIST_V3)
        self.assertEqual(res["allowlist"], list(ALLOWLIST_V3))
        self.assertEqual([s["source_id"] for s in res["sources"]], list(ALLOWLIST_V3))
        for s in res["sources"]:
            self.assertEqual(s["registry_sha256"], "r" * 64)
            self.assertEqual(s["license_status"], "PASS")
            self.assertEqual(s["ai_training"], "allowed")
            self.assertEqual(s["verification_status"], "PASS")
            self.assertEqual(s["source_url"], f"https://example.org/{s['source_id']}")
            self.assertTrue(s["attribution_required"])
            self.assertEqual(s["share_alike"], "unknown")
        qg = res["quarantine_guard"]
        self.assertEqual(qg["allowlist"], list(ALLOWLIST_V3))
        self.assertEqual(qg["fixed_allowlist"], list(ALLOWLIST_V3))
        self.assertEqual(qg["hits"], [])
        self.assertEqual(qg["unified_manifest_sha256"], "u" * 64)
        self.assertEqual(qg["registry_sha256"], "r" * 64)
        res2 = self._pf("docs-rust-book, qa-oasst2")
        self.assertEqual(res2["allowlist"], ["docs-rust-book", "qa-oasst2"])
        self.assertEqual([s["source_id"] for s in res2["sources"]], ["docs-rust-book", "qa-oasst2"])

    def test_allowlist_errors(self):
        _expect_error(self, "ALLOWLIST_EMPTY", self._pf, [])
        _expect_error(self, "ALLOWLIST_DUPLICATE", self._pf, ["docs-rust-book", "docs-rust-book"])
        for bad in (
            "docs-mdn-en", "qa-ru-stackoverflow", "wiki-en-ru", "qa-habr-its5q",
            "se-unix", "se-softwareengineering", "qa-habr-vikhrmodels", "unknown-source",
        ):
            with self.subTest(bad=bad):
                _expect_error(self, "SOURCE_NOT_ALLOWED", self._pf, [bad])
        reg = _mini_registry([s for s in _base_registry_sources() if s["source_id"] != "qa-oasst2"])
        _expect_error(self, "SOURCE_NOT_ALLOWED", self._pf, ["qa-oasst2"], reg=reg)
        reg = {"sources": {"docs-rust-book": "oops"}, "sha256": "r" * 64}
        _expect_error(self, "SOURCE_NOT_ALLOWED", self._pf, ["docs-rust-book"], reg=reg)
        _expect_error(self, "REGISTRY_INVALID", self._pf, ["docs-rust-book"], reg={"nope": 1})
        _expect_error(self, "UNIFIED_MANIFEST_INVALID", self._pf, ["docs-rust-book"], um={"materials": "bad"})

    def test_quarantine_guards(self):
        _expect_error(self, "QUARANTINE_SOURCE", self._pf, ["docs-rust-book"],
                      qi={"source_ids": ["docs-rust-book"]})
        _expect_error(self, "QUARANTINE_SOURCE", self._pf, ["docs-rust-book"],
                      qi={"quarantined_sources": [{"source_id": "docs-rust-book"}]})
        mats = [{"material_id": "Q1", "category": "QUARANTINE", "status": "QUARANTINED",
                 "source_ids": ["docs-rust-book"]}]
        _expect_error(self, "QUARANTINE_SOURCE", self._pf, ["docs-rust-book"],
                      um=_mini_unified(materials=mats))
        mats = [{"material_id": "Q2", "category": "PRETRAINING", "status": "QUARANTINED_BY_AUDIT",
                 "source_ids": ["docs-rust-book"]}]
        _expect_error(self, "QUARANTINE_SOURCE", self._pf, ["docs-rust-book"],
                      um=_mini_unified(materials=mats))
        srcs = _base_registry_sources()
        for s in srcs:
            if s["source_id"] == "docs-rust-book":
                s["unified_category"] = "QUARANTINE"
        _expect_error(self, "QUARANTINE_SOURCE", self._pf, ["docs-rust-book"],
                      reg=_mini_registry(srcs))
        # quarantine of unrelated sources does not block
        res = self._pf(["docs-rust-book"], qi={"source_ids": ["wiki-en-ru"],
                                               "quarantined_sources": [{"source_id": "se-unix"}]})
        self.assertEqual(res["quarantine_guard"]["hits"], [])

    def test_licence_and_status_guards(self):
        base = _base_registry_sources()

        def mutate(sid="docs-rust-book", **over):
            srcs = copy.deepcopy(base)
            for s in srcs:
                if s["source_id"] == sid:
                    s.update(over)
            return _mini_registry(srcs)

        _expect_error(self, "LICENSE_NOT_PASS", self._pf, ["docs-rust-book"],
                      reg=mutate(license_status="PARTIAL"))
        _expect_error(self, "LICENSE_NOT_PASS", self._pf, ["docs-rust-book"],
                      reg=mutate(license_status="UNKNOWN"))
        _expect_error(self, "AI_TRAINING_NOT_ALLOWED", self._pf, ["docs-rust-book"],
                      reg=mutate(ai_training="allowed_with_conditions"))
        _expect_error(self, "AI_TRAINING_NOT_ALLOWED", self._pf, ["docs-rust-book"],
                      reg=mutate(ai_training="prohibited"))
        _expect_error(self, "VERIFICATION_NOT_PASS", self._pf, ["docs-rust-book"],
                      reg=mutate(verification_status="PARTIAL"))
        for sa in (True, "conditional", "required", "yes", "ShareAlike", "sa", "share-alike"):
            with self.subTest(sa=sa):
                _expect_error(self, "SHARE_ALIKE_NOT_ALLOWED", self._pf, ["docs-rust-book"],
                              reg=mutate(share_alike=sa))
        _expect_error(self, "SOURCE_NOT_ALLOWED", self._pf, ["docs-rust-book"],
                      reg=mutate(unified_category="REFERENCE_ONLY"))
        _expect_error(self, "SOURCE_NOT_ALLOWED", self._pf, ["docs-rust-book"],
                      reg=mutate(unified_category="EVALUATION"))
        _expect_error(self, "REGISTRY_SHA_MISMATCH", self._pf, ["docs-rust-book"],
                      reg=_mini_registry(sha="r" * 64), um=_mini_unified(reg_sha="s" * 64))
        ok = self._pf(["docs-rust-book"], reg=mutate(share_alike="unknown"))
        self.assertEqual(ok["allowlist"], ["docs-rust-book"])
        ok_false = self._pf(["docs-rust-book"], reg=mutate(share_alike=False))
        self.assertEqual(ok_false["allowlist"], ["docs-rust-book"])


class TestRecordIntegrityAndRoleRejections(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_rec_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fx(self, name="p", **kw):
        return _Fixture(self.tmp / name, **kw)

    def test_pretrain_corruption_fails_closed(self):
        def case(name, content):
            fx = self._fx(name)
            (fx.root / "data" / "processed_v2" / "pretrain.jsonl").write_text(content, encoding="utf-8")
            return fx

        fx = case("badjson", '{"id": "docs-rust-book:1", "source": "docs-rust-book"\n')
        _expect_error(self, "INPUT_INVALID_JSON", build_v3_dataset, fx.args(dry_run=True), now_utc=TS)
        fx = case("notobj", "[1, 2, 3]\n")
        _expect_error(self, "RECORD_NOT_OBJECT", build_v3_dataset, fx.args(dry_run=True), now_utc=TS)
        fx = case("nosource", '{"id": "docs-rust-book:1", "text": "hi"}\n')
        _expect_error(self, "RECORD_MISSING_SOURCE", build_v3_dataset, fx.args(dry_run=True), now_utc=TS)

        bad_variants = [
            ("noid", _pre("1", TINY_TEXTS[0], id=None), "RECORD_MISSING_ID"),
            ("idint", _pre("1", TINY_TEXTS[0], id=123), "RECORD_MISSING_ID"),
            ("prefix", _pre("1", TINY_TEXTS[0], id="docs-cpython:999"), "ID_PREFIX_MISMATCH"),
            ("licfalse", _pre("1", TINY_TEXTS[0], license_verified=False), "LICENSE_NOT_VERIFIED"),
            ("licmissing", _pre("1", TINY_TEXTS[0], license_verified=None), "LICENSE_NOT_VERIFIED"),
            ("flags", _pre("1", TINY_TEXTS[0], filter_flags=["LOW_QUALITY"]), "RECORD_HAS_FILTER_FLAGS"),
            ("empty", _pre("1", "   "), "EMPTY_TEXT"),
            ("nulltext", _pre("1", TINY_TEXTS[0], text=None), "EMPTY_TEXT"),
            ("inttext", _pre("1", TINY_TEXTS[0], text=42), "EMPTY_TEXT"),
        ]
        for name, rec, code in bad_variants:
            with self.subTest(name=name):
                fx = self._fx("pre_" + name, pretrain=[rec])
                _expect_error(self, code, build_v3_dataset, fx.args(dry_run=True), now_utc=TS)

        fx = self._fx("pre_dupid", pretrain=[
            _pre("1", TINY_TEXTS[0]), _pre("1", TINY_TEXTS[1]),
        ])
        _expect_error(self, "DUPLICATE_DOC_ID", build_v3_dataset, fx.args(dry_run=True), now_utc=TS)

        fx = self._fx("pre_missing_file")
        _expect_error(self, "PRETRAIN_INPUT_MISSING", build_v3_dataset,
                      fx.args(dry_run=True, pretrain_input="data/processed_v2/nope.jsonl"), now_utc=TS)
        _expect_error(self, "SFT_INPUT_MISSING", build_v3_dataset,
                      fx.args(dry_run=True, sft_input="data/processed_v2/nope.jsonl"), now_utc=TS)
        _expect_error(self, "TOKENIZER_MISSING", build_v3_dataset,
                      fx.args(dry_run=True, tokenizer="data/nope.json"), now_utc=TS)
        (fx.root / "data" / "broken_tok.json").write_text("not a tokenizer", encoding="utf-8")
        _expect_error(self, "TOKENIZER_LOAD_FAILED", build_v3_dataset,
                      fx.args(dry_run=True, tokenizer="data/broken_tok.json"), now_utc=TS)

    def test_sft_corruption_fails_closed(self):
        def case(name, content):
            fx = self._fx(name)
            (fx.root / "data" / "processed_v2" / "sft_raw.jsonl").write_text(content, encoding="utf-8")
            return fx

        fx = case("badjson", '{"id": "qa-oasst2:1", "source": "qa-oasst2"\n')
        _expect_error(self, "INPUT_INVALID_JSON", build_v3_dataset, fx.args(dry_run=True), now_utc=TS)
        fx = case("notobj", '"just a string"\n')
        _expect_error(self, "RECORD_NOT_OBJECT", build_v3_dataset, fx.args(dry_run=True), now_utc=TS)
        fx = case("nosource", '{"id": "qa-oasst2:1", "messages": []}\n')
        _expect_error(self, "RECORD_MISSING_SOURCE", build_v3_dataset, fx.args(dry_run=True), now_utc=TS)

        base_msgs = [_u("hi"), _a("hello")]
        bad = [
            ("prefix", _sft("1", base_msgs, id="qa-oasst2x:1"), "ID_PREFIX_MISMATCH"),
            ("licfalse", _sft("1", base_msgs, license_verified=False), "LICENSE_NOT_VERIFIED"),
            ("flags", _sft("1", base_msgs, filter_flags=["X"]), "RECORD_HAS_FILTER_FLAGS"),
        ]
        for name, rec, code in bad:
            with self.subTest(name=name):
                fx = self._fx("sft_" + name, sft=[rec])
                _expect_error(self, code, build_v3_dataset, fx.args(dry_run=True), now_utc=TS)
        fx = self._fx("sft_dupid", sft=[_sft("1", base_msgs), _sft("1", [_u("other"), _a("reply")])])
        _expect_error(self, "DUPLICATE_DOC_ID", build_v3_dataset, fx.args(dry_run=True), now_utc=TS)

    def test_role_contract_rejections_are_recorded_not_fatal(self):
        cases = [
            ("ROLE_NOT_ALLOWED", [_u("hi"), {"role": "system", "content": "s"}, _a("ok")]),
            ("ROLE_NOT_ALLOWED", [_u("hi"), {"role": "tool", "content": "x"}, _a("ok")]),
            ("FIRST_ROLE_MUST_BE_USER", [_a("hello")]),
            ("ROLES_MUST_ALTERNATE", [_u("a"), _u("b"), _a("c")]),
            ("LAST_ROLE_MUST_BE_ASSISTANT", [_u("only question")]),
            ("LITERAL_SPECIAL_TOKEN", [_u("hi <|eos|>"), _a("ok")]),
            ("EMPTY_CONTENT", [_u("   "), _a("ok")]),
            ("MESSAGE_UNKNOWN_FIELDS", [_u("hi"), {"role": "assistant", "content": "ok", "name": "x"}]),
            ("MESSAGE_MISSING_FIELDS", [_u("hi"), {"role": "assistant"}]),
            ("MESSAGES_NOT_NONEMPTY_LIST", []),
            ("CONTENT_NOT_STRING", [_u("hi"), {"role": "assistant", "content": 123}]),
            ("MESSAGE_NOT_OBJECT", [_u("hi"), "assistant"]),
            ("MESSAGE_UNKNOWN_FIELDS", [_u("hi"), {"role": "assistant", "content": "ok", "extra": 1}]),
        ]
        for i, (code, msgs) in enumerate(cases):
            with self.subTest(code=code, i=i):
                fx = self._fx(f"role{i}", sft=[_sft("bad", msgs, lang="ru")])
                res = build_v3_dataset(fx.args(dry_run=True), now_utc=TS)
                led = res["th01_ledger"]
                self.assertEqual(led["docs_total"], 1)
                self.assertEqual(led["docs_accepted"], 0)
                self.assertEqual(led["docs_rejected"], 1)
                self.assertEqual(led["rejected_by_reason"], {code: 1}, msg=str(msgs))
                self.assertEqual(led["windows_train"], 0)
                self.assertEqual(led["windows_val"], 0)
                self.assertEqual(led["assistant_target_tokens"], 0)
                # Corpus-level expected EOS targets include raw assistant
                # messages from role-invalid records (when present) instead
                # of being tautologically 0/0 -> 0.0.
                expected_raw_assistant = sum(
                    1 for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"
                )
                self.assertEqual(led["eos_targets_total"], expected_raw_assistant)
                self.assertEqual(led["eos_targets_in_rejected_docs"], expected_raw_assistant)
                self.assertEqual(led["eos_targets_in_windows"], 0)
                self.assertEqual(led["eos_coverage"], 0.0)
                self.assertEqual(led["full_prompt_response_share"], 0.0)
                self.assertEqual(led["full_prompt_response_tokens_total"], 0)
                self.assertEqual(led["document_coverage"], 0.0)
                self.assertEqual(led["threshold_evaluation"]["status"], "THRESHOLDS_NOT_MET")
                self.assertEqual(res["excluded_sources"], {"docs-mdn-en": 1})

    def test_non_allowlisted_sources_are_excluded_and_never_tokenized(self):
        fx = self._fx("excl_sft", sft=[
            _sft("1", [_u("q"), _a("a")], source="se-softwareengineering", lang="en"),
            _sft("2", [_u("q"), _a("a")], source="qa-habr-its5q", lang="ru"),
        ])
        res = build_v3_dataset(fx.args(dry_run=True), now_utc=TS)
        led = res["th01_ledger"]
        self.assertEqual(led["docs_total"], 0)
        self.assertEqual(led["docs_accepted"], 0)
        self.assertEqual(led["docs_rejected"], 0)
        self.assertEqual(res["excluded_sources"]["se-softwareengineering"], 1)
        self.assertEqual(res["excluded_sources"]["qa-habr-its5q"], 1)
        self.assertEqual(led["by_source"], {})
        self.assertEqual(led["by_lang"], {})

    def test_integration_quarantine_and_licence_guards(self):
        fx = self._fx("q_hit", quarantine={"source_ids": ["qa-oasst2"]})
        _expect_error(self, "QUARANTINE_SOURCE", build_v3_dataset, fx.args(dry_run=True), now_utc=TS)
        _expect_error(self, "QUARANTINE_SOURCE", build_v3_dataset, fx.args(), now_utc=TS)
        self.assertFalse(fx.proc_dir.exists() or fx.split_dir.exists())

        srcs = copy.deepcopy(_base_registry_sources())
        for s in srcs:
            if s["source_id"] == "qa-oasst2":
                s["license_status"] = "PARTIAL"
        fx = self._fx("lic_bad", registry_sources=srcs)
        _expect_error(self, "LICENSE_NOT_PASS", build_v3_dataset, fx.args(dry_run=True), now_utc=TS)

        fx = self._fx("bad_src_arg")
        _expect_error(self, "SOURCE_NOT_ALLOWED", build_v3_dataset,
                      fx.args(dry_run=True, sources="docs-rust-book,docs-mdn-en"), now_utc=TS)
        _expect_error(self, "ALLOWLIST_DUPLICATE", build_v3_dataset,
                      fx.args(dry_run=True, sources="docs-rust-book,docs-rust-book"), now_utc=TS)
        _expect_error(self, "ALLOWLIST_EMPTY", build_v3_dataset,
                      fx.args(dry_run=True, sources=" , "), now_utc=TS)

        fx = self._fx("sha_bad")
        um_p = fx.root / "techcore_unified_dataset" / "manifest.json"
        um = json.loads(um_p.read_text(encoding="utf-8"))
        um["refs"]["source_registry"]["sha256"] = "0" * 64
        _dump_json(um_p, um)
        _expect_error(self, "REGISTRY_SHA_MISMATCH", build_v3_dataset, fx.args(dry_run=True), now_utc=TS)

    def test_load_registry_errors(self):
        fx = self._fx("loadreg")
        _expect_error(self, "REGISTRY_MISSING", load_registry, fx.root / "missing.json")
        p = fx.root / "bad.json"
        p.write_text("{oops", encoding="utf-8")
        _expect_error(self, "REGISTRY_INVALID_JSON", load_registry, p)
        p.write_text(json.dumps({"sources": []}), encoding="utf-8")
        _expect_error(self, "REGISTRY_INVALID", load_registry, p)
        p.write_text(json.dumps({"sources": "nope"}), encoding="utf-8")
        _expect_error(self, "REGISTRY_INVALID", load_registry, p)
        dup = _reg_source("docs-rust-book")
        p.write_text(json.dumps({"sources": [dup, dup]}), encoding="utf-8")
        _expect_error(self, "REGISTRY_INVALID", load_registry, p)
        p.write_text(json.dumps({"sources": [dup]}), encoding="utf-8")
        reg = load_registry(p)
        self.assertEqual(reg["sources"]["docs-rust-book"]["source_id"], "docs-rust-book")
        self.assertEqual(reg["sha256"], hashlib.sha256(p.read_bytes()).hexdigest())
        self.assertEqual(reg["bytes"], p.stat().st_size)


class TestOverflowPackingAndDuplicates(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_pack_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fx(self, name="p", **kw):
        return _Fixture(self.tmp / name, **kw)

    def test_parameters_fail_closed(self):
        fx = self._fx("params")
        for pol in ("truncate", "split", "drop", "", None, "REJECT"):
            with self.subTest(pol=pol):
                _expect_error(self, "OVERFLOW_POLICY_NOT_APPROVED", build_v3_dataset,
                              fx.args(dry_run=True, overflow_policy=pol), now_utc=TS)
        for sl in (0, 7, -1, True, "64", 64.0, None):
            with self.subTest(seq_len=sl):
                _expect_error(self, "INVALID_SEQ_LEN", build_v3_dataset,
                              fx.args(dry_run=True, seq_len=sl), now_utc=TS)
        for vf in (-0.01, 1.01, "abc", None):
            with self.subTest(val_fraction=vf):
                _expect_error(self, "INVALID_VAL_FRACTION", build_v3_dataset,
                              fx.args(dry_run=True, val_fraction=vf), now_utc=TS)
        for sd in (True, "1", 1.5, None):
            with self.subTest(seed=sd):
                _expect_error(self, "INVALID_SEED", build_v3_dataset,
                              fx.args(dry_run=True, seed=sd), now_utc=TS)
        # rejected before touching outputs or needing approval
        self.assertFalse(fx.proc_dir.exists() or fx.split_dir.exists())

    def test_overflow_multiturn_dialog_rejected_not_truncated(self):
        long_dialog = []
        for i in range(4):
            long_dialog.extend([_u(f"hi {i}"), _a(f"ok {i}")])
        short_dialog = [_u("hi"), _a("ok")]
        fx = self._fx("overflow", sft=[
            _sft("long", long_dialog, lang="en"),
            _sft("short", short_dialog, lang="en"),
        ], pretrain=_default_pretrain())
        a = fx.args(seq_len=16, val_fraction=0.25, seed=1)
        res = build_v3_dataset(a, now_utc=TS)
        self.assertEqual(res["status"], "BUILT")
        ledger = json.loads((fx.split_dir / "sft_th01_ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(ledger["docs_total"], 2)
        self.assertEqual(ledger["docs_accepted"], 1)
        self.assertEqual(ledger["docs_rejected"], 1)
        self.assertEqual(ledger["rejected_by_reason"], {"DIALOG_EXCEEDS_SEQ_LEN": 1})
        rejected = [
            json.loads(line) for line in
            (fx.split_dir / "sft_rejected.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["doc_id"], "qa-oasst2:long")
        self.assertEqual(rejected[0]["reason"], "DIALOG_EXCEEDS_SEQ_LEN")
        self.assertEqual(rejected[0]["stage"], "packing")
        # 4 assistant turns in the rejected 4-turn dialog are part of the
        # corpus denominator; only the short dialog's 1 EOS is in windows.
        self.assertEqual(rejected[0]["expected_eos_targets"], 4)
        self.assertIsInstance(rejected[0]["expected_canonical_tokens"], int)
        self.assertGreater(rejected[0]["expected_canonical_tokens"], 16)
        self.assertEqual(ledger["eos_targets_total"], 5)
        self.assertEqual(ledger["eos_targets_in_windows"], 1)
        self.assertEqual(ledger["eos_targets_in_rejected_docs"], 4)
        self.assertAlmostEqual(ledger["eos_coverage"], 1 / 5)
        self.assertEqual(ledger["full_dialog_units_total"], 2)
        self.assertLess(ledger["full_prompt_response_share"], 1.0)
        self.assertGreater(ledger["full_prompt_response_share"], 0.0)
        index_rows = [
            json.loads(line) for line in
            (fx.split_dir / "sft_windows_index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        ids = [u["doc_id"] for row in index_rows for u in row["units"]]
        self.assertEqual(ids, ["qa-oasst2:short"])
        for row in index_rows:
            for u in row["units"]:
                self.assertTrue(u["complete"])
                self.assertLessEqual(u["end"], 16)
        chk = check_split(fx.split_dir, root=fx.root)
        self.assertEqual(chk["status"], "CHECK_OK")
        self.assertEqual(chk["docs_accepted"], 1)

    def test_multiturn_full_dialog_unit_and_window_packing(self):
        multi = [_u("Привет"), _a("Здравствуйте"), _u("Как дела?"), _a("Хорошо.")]
        sft = [
            _sft("multi", multi, lang="ru"),
            _sft("t1", [_u("Hi"), _a("Hello")], lang="en"),
            _sft("t2", [_u("Bye"), _a("Goodbye")], lang="en"),
            _sft("t3", [_u("Yes"), _a("No")], lang="en"),
        ]
        fx = self._fx("pack", sft=sft)
        res = build_v3_dataset(fx.args(seq_len=64, val_fraction=0.5), now_utc=TS)
        self.assertEqual(res["status"], "BUILT")
        chk = check_split(fx.split_dir, root=fx.root)
        self.assertEqual(chk["status"], "CHECK_OK")
        self.assertEqual(chk["docs_accepted"], 4)
        self.assertEqual(chk["docs_rejected"], 0)
        index_rows = [
            json.loads(line) for line in
            (fx.split_dir / "sft_windows_index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        units = [u for row in index_rows for u in row["units"]]
        self.assertEqual(sorted(u["doc_id"] for u in units), ["qa-oasst2:multi", "qa-oasst2:t1", "qa-oasst2:t2", "qa-oasst2:t3"])
        for u in units:
            self.assertEqual(u["kind"], "full_dialog")
            self.assertTrue(u["complete"])
            self.assertEqual(u["direction"], SFT_DIRECTION)
        self.assertGreaterEqual(max(len(row["units"]) for row in index_rows), 2)
        self.assertEqual(res["th01_ledger"]["turn_pair_units"], 0)
        self.assertEqual(res["th01_ledger"]["full_dialog_units"], 4)
        # Inspect bins: every unit starts with a user marker (mask 0), assistant
        # targets are only after assistant markers, and multi-turn dialog has
        # two separated assistant target runs inside one unit.
        seq_len = 64
        for split in ("train", "val"):
            tb = (fx.split_dir / OUTPUT_FILENAMES[f"sft_{split}_tokens_bin"]).read_bytes()
            mb = (fx.split_dir / OUTPUT_FILENAMES[f"sft_{split}_mask_bin"]).read_bytes()
            tarr = np.frombuffer(tb, dtype="<u2")
            marr = np.frombuffer(mb, dtype="u1")
            for row in index_rows:
                if row["split"] != split:
                    continue
                off = row["window_index"] * seq_len
                for u in row["units"]:
                    s, e = u["start"], u["end"]
                    wt = tarr[off + s:off + e]
                    wm = marr[off + s:off + e]
                    self.assertEqual(int(wt[0]), USER_ID)
                    self.assertEqual(int(wm[0]), 0)
                    self.assertEqual(int(wt[-1]), EOS_ID)
                    self.assertEqual(int(wm[-1]), 1)
                    self.assertEqual(int(np.sum(wt == ASSISTANT_ID)), len([m for m in multi]) // 2 if u["doc_id"] == "qa-oasst2:multi" else 1)
                    # mask ones must form runs; the multi-turn dialog has 2 runs
                    runs = int(np.sum((wm[1:] == 1) & (wm[:-1] == 0)))
                    self.assertEqual(runs, 2 if u["doc_id"] == "qa-oasst2:multi" else 1)
                    # role marker precedes each target run (assistant marker has mask 0)
                    for t, m in zip(wt.tolist(), wm.tolist()):
                        if t == ASSISTANT_ID:
                            self.assertEqual(m, 0)

    def test_sft_exact_duplicate_dropped(self):
        fx = self._fx("sftdup", sft=[
            _sft("1", [_u("Hi there"), _a("General Kenobi")], lang="en"),
            _sft("2", [_u("  HI   THERE "), _a("general   kenobi  ")], lang="en"),
            _sft("3", [_u("Other"), _a("Dialog")], lang="en"),
        ])
        res = build_v3_dataset(fx.args(dry_run=True), now_utc=TS)
        led = res["th01_ledger"]
        self.assertEqual(led["docs_total"], 3)
        self.assertEqual(led["docs_accepted"], 2)
        self.assertEqual(led["docs_rejected"], 1)
        self.assertEqual(led["rejected_by_reason"], {"EXACT_DUPLICATE": 1})
        self.assertEqual(res["dedup"]["sft_exact_duplicates_dropped"], 1)
        self.assertEqual(led["by_source"]["qa-oasst2"]["docs_accepted"], 2)
        # duplicate's canonical tokens and assistant turn count in denominator
        dup_rows = [r for r in res["rejected"] if r["reason"] == "EXACT_DUPLICATE"]
        self.assertEqual(len(dup_rows), 1)
        self.assertEqual(dup_rows[0]["expected_eos_targets"], 1)
        self.assertIsInstance(dup_rows[0]["expected_canonical_tokens"], int)
        self.assertEqual(led["eos_targets_total"], 3)
        self.assertEqual(led["eos_targets_in_windows"], 2)
        self.assertEqual(led["eos_targets_in_rejected_docs"], 1)
        self.assertAlmostEqual(led["eos_coverage"], 2 / 3)
        self.assertEqual(
            led["full_prompt_response_tokens_total"],
            led["full_prompt_response_tokens_in_windows"] + dup_rows[0]["expected_canonical_tokens"],
        )
        self.assertAlmostEqual(
            led["full_prompt_response_share"],
            led["full_prompt_response_tokens_in_windows"] / led["full_prompt_response_tokens_total"],
        )
        # real build: only :1 and :3 accepted, rejected row references :1
        fx2 = self._fx("sftdup2", sft=fx.sft)
        res2 = build_v3_dataset(fx2.args(), now_utc=TS)
        self.assertEqual(res2["status"], "BUILT")
        rejected = [
            json.loads(line) for line in
            (fx2.split_dir / "sft_rejected.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["doc_id"], "qa-oasst2:2")
        self.assertEqual(rejected[0]["reason"], "EXACT_DUPLICATE")
        self.assertIn("qa-oasst2:1", rejected[0]["error"])
        index_rows = [
            json.loads(line) for line in
            (fx2.split_dir / "sft_windows_index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        ids = sorted(u["doc_id"] for row in index_rows for u in row["units"])
        self.assertEqual(ids, ["qa-oasst2:1", "qa-oasst2:3"])
        self.assertEqual(check_split(fx2.split_dir, root=fx2.root)["status"], "CHECK_OK")

    def test_pretrain_exact_duplicates_linked_same_split(self):
        text_a = TINY_TEXTS[0]
        dup_a = "  " + text_a.upper() + "   "
        pre = [
            _pre("1", text_a),
            _pre("2", TINY_TEXTS[1]),
            _pre("3", TINY_TEXTS[2]),
            _pre("4", TINY_TEXTS[3]),
            _pre("5", dup_a),
        ]
        fx = self._fx("predup", pretrain=pre)
        res = build_v3_dataset(fx.args(seq_len=64, val_fraction=0.5, seed=7), now_utc=TS)
        self.assertEqual(res["status"], "BUILT")
        self.assertEqual(res["dedup"]["pretrain_exact_duplicates_linked"], 1)
        manifest = json.loads((fx.split_dir / "manifest.json").read_text(encoding="utf-8"))
        st = manifest["stats"]["pretrain"]
        self.assertEqual(st["train"]["docs"] + st["val"]["docs"], 5)
        stratum = manifest["strata"]["pretrain|docs-rust-book|en"]
        self.assertEqual(stratum["components"], 4)
        self.assertGreaterEqual(stratum["val_components"], 1)
        rows = [
            json.loads(line) for line in
            (fx.proc_dir / "pretrain.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        by_id = {r["id"]: r for r in rows}
        self.assertEqual(len(rows), 5)
        self.assertEqual(by_id["docs-rust-book:1"]["split"], by_id["docs-rust-book:5"]["split"])
        self.assertEqual(check_split(fx.split_dir, root=fx.root)["status"], "CHECK_OK")

    def test_pretrain_near_duplicates_unioned_and_split_disjoint(self):
        words = [f"token{i:03d}" for i in range(80)]
        near_a = " ".join(words)
        near_b = " ".join(words[:-1] + ["changed"])
        pre = [
            _pre("1", near_a),
            _pre("2", near_b),
            _pre("3", TINY_TEXTS[0]),
            _pre("4", TINY_TEXTS[1]),
        ]
        fx = self._fx("prenear", pretrain=pre)
        res = build_v3_dataset(fx.args(seq_len=64, val_fraction=0.5, seed=3), now_utc=TS)
        self.assertEqual(res["status"], "BUILT")
        self.assertGreaterEqual(res["dedup"]["near_pairs"], 1)
        self.assertGreaterEqual(res["dedup"]["candidate_pairs"], 1)
        manifest = json.loads((fx.split_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["strata"]["pretrain|docs-rust-book|en"]["components"], 3)
        rows = [
            json.loads(line) for line in
            (fx.proc_dir / "pretrain.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        by_id = {r["id"]: r for r in rows}
        self.assertEqual(by_id["docs-rust-book:1"]["split"], by_id["docs-rust-book:2"]["split"])
        self.assertEqual(check_split(fx.split_dir, root=fx.root)["status"], "CHECK_OK")

    def test_sft_near_duplicates_unioned_same_split(self):
        words = [f"word{i:02d}" for i in range(70)]
        reply_a = " ".join(words)
        reply_b = " ".join(words[:-1] + ["different"])
        sft = [
            _sft("n1", [_u("Explain the topic please."), _a(reply_a)], lang="en"),
            _sft("n2", [_u("Explain the topic please."), _a(reply_b)], lang="en"),
            _sft("x1", [_u("Hi"), _a("Hello")], lang="en"),
        ]
        fx = self._fx("sftnear", sft=sft)
        res = build_v3_dataset(fx.args(seq_len=512, val_fraction=0.5, seed=5), now_utc=TS)
        self.assertEqual(res["status"], "BUILT")
        self.assertEqual(res["th01_ledger"]["docs_accepted"], 3)
        self.assertGreaterEqual(res["dedup"]["near_pairs"], 1)
        manifest = json.loads((fx.split_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["strata"]["sft|qa-oasst2|en"]["components"], 2)
        rows = [
            json.loads(line) for line in
            (fx.proc_dir / "sft_v3.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        by_id = {r["id"]: r for r in rows}
        self.assertEqual(by_id["qa-oasst2:n1"]["split"], by_id["qa-oasst2:n2"]["split"])
        self.assertEqual(check_split(fx.split_dir, root=fx.root)["status"], "CHECK_OK")

    def test_split_components_helper(self):
        docs = [
            {"idx": i, "corpus": "pretrain", "source": "docs-rust-book", "lang": "en",
             "id": f"d{i}", "keep": True, "est_tokens": 10, "exact_hash": "h" if i in (0, 1) else f"h{i}"}
            for i in range(6)
        ]
        a1, rep1 = split_components(docs, seed=11, val_fraction=0.4)
        a2, rep2 = split_components(docs, seed=11, val_fraction=0.4)
        self.assertEqual(a1, a2)
        self.assertEqual(rep1, rep2)
        self.assertEqual(a1[0], a1[1])  # exact duplicate pair in one component/split
        self.assertIn("val", set(a1))
        self.assertIn("train", set(a1))
        a3, _ = split_components(docs, seed=11, val_fraction=0.0)
        self.assertEqual(set(a3), {"train"})
        # dropped document receives no assignment
        docs2 = copy.deepcopy(docs)
        docs2[4]["keep"] = False
        a4, _ = split_components(docs2, seed=11, val_fraction=0.4)
        self.assertIsNone(a4[4])


def _write_pretty_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path, rows):
    Path(path).write_text(
        "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows),
        encoding="utf-8",
    )


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _edit_json(path, fn):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    fn(obj)
    _write_pretty_json(path, obj)


def _edit_jsonl(path, fn):
    rows = _read_jsonl(path)
    res = fn(rows)
    if res is not None:
        rows = res
    _write_jsonl(path, rows)


def _rewrite_manifest_id(split_dir):
    p = Path(split_dir) / "manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m.pop("manifest_id", None)
    m["manifest_id"] = sha256_json(m)
    _write_pretty_json(p, m)


def _reseal_split(root, split_dir, *, bind_ledger=True):
    """Recompute output/processed fingerprints, core hash, ledger binding and manifest_id."""
    split_dir = Path(split_dir)
    root = Path(root)
    mp = split_dir / "manifest.json"
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if bind_ledger:
        core_view = {
            k: v for k, v in manifest.items()
            if k not in {"manifest_id", "manifest_core_sha256", "outputs", "processed_outputs", "created_utc"}
        }
        core = sha256_json(core_view)
        manifest["manifest_core_sha256"] = core
        lp = split_dir / "sft_th01_ledger.json"
        led = json.loads(lp.read_text(encoding="utf-8"))
        led["split_manifest_sha256"] = core
        _write_pretty_json(lp, led)
    for group in ("outputs", "processed_outputs"):
        for k, ent in manifest[group].items():
            data = (root / ent["path"]).read_bytes()
            ent["bytes"] = len(data)
            ent["sha256"] = hashlib.sha256(data).hexdigest()
    manifest.pop("manifest_id", None)
    manifest["manifest_id"] = sha256_json(manifest)
    _write_pretty_json(mp, manifest)
    return manifest


class TestCheckTamperDetection(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_tamper_"))
        self.base = _Fixture(self.tmp / "base")
        res = build_v3_dataset(self.base.args(), now_utc=TS)
        self.assertEqual(res["status"], "BUILT")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _clone(self, name):
        dst = self.tmp / ("c_" + name)
        shutil.copytree(self.base.root, dst)
        return dst, dst / "data" / "splits" / "v3", dst / "data" / "processed_v3"

    def _expect_check_error(self, root, split_dir, code):
        return _expect_error(self, code, check_split, split_dir, root=root)

    def test_binary_and_processed_tamper(self):
        # flip byte in SFT tokens bin
        root, sd, pd = self._clone("bin_sft")
        p = sd / "sft_train_tokens.bin"
        self.assertGreater(p.stat().st_size, 0)
        b = bytearray(p.read_bytes())
        b[0] ^= 0xFF
        p.write_bytes(bytes(b))
        self._expect_check_error(root, sd, "OUTPUT_SHA_MISMATCH")

        # append byte to pretrain val bin
        root, sd, pd = self._clone("bin_pre")
        with open(sd / "pretrain_val.bin", "ab") as f:
            f.write(b"\x00")
        self._expect_check_error(root, sd, "OUTPUT_SHA_MISMATCH")

        # delete output bin
        root, sd, pd = self._clone("bin_missing")
        (sd / "sft_val_mask.bin").unlink()
        self._expect_check_error(root, sd, "OUTPUT_SHA_MISMATCH")

        # append newline to processed pretrain file -> sha mismatch
        root, sd, pd = self._clone("proc_sha")
        with open(pd / "pretrain.jsonl", "ab") as f:
            f.write(b"\n")
        self._expect_check_error(root, sd, "PROCESSED_SHA_MISMATCH")

        # modified excluded source list with allowlisted source, re-sealed -> schema violation
        root, sd, pd = self._clone("proc_excl")
        def bad_excl(obj):
            obj["excluded_sources"]["qa-oasst2"] = 1
        _edit_json(pd / "excluded_by_allowlist.json", bad_excl)
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "PROCESSED_SCHEMA")

        # move one pretrain row train -> val, re-sealed -> stats mismatch
        root, sd, pd = self._clone("proc_split")
        def move_split(rows):
            for r in rows:
                if r["split"] == "train":
                    r["split"] = "val"
                    break
        _edit_jsonl(pd / "pretrain.jsonl", move_split)
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "PROCESSED_STATS_MISMATCH")

        # SFT processed row breaking role contract, re-sealed
        root, sd, pd = self._clone("proc_role")
        def bad_role(rows):
            rows[0]["messages"][1]["role"] = "system"
        _edit_jsonl(pd / "sft_v3.jsonl", bad_role)
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "PROCESSED_ROLE_CONTRACT")

        # SFT processed row with non-allowlisted source, re-sealed
        root, sd, pd = self._clone("proc_src")
        def bad_src(rows):
            rows[0]["source"] = "docs-mdn-en"
        _edit_jsonl(pd / "sft_v3.jsonl", bad_src)
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "PROCESSED_SOURCE")

        # SFT processed row duplicate id, re-sealed
        root, sd, pd = self._clone("proc_dupid")
        def dup_id(rows):
            rows[1]["id"] = rows[0]["id"]
        _edit_jsonl(pd / "sft_v3.jsonl", dup_id)
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "PROCESSED_SCHEMA")

        # extra files in split / processed dirs
        root, sd, pd = self._clone("extra_split")
        (sd / "extra.txt").write_text("x", encoding="utf-8")
        self._expect_check_error(root, sd, "UNEXPECTED_SPLIT_FILES")
        root, sd, pd = self._clone("extra_proc")
        (pd / "extra.txt").write_text("x", encoding="utf-8")
        self._expect_check_error(root, sd, "UNEXPECTED_PROCESSED_FILES")

    def test_inputs_tokenizer_notice_tamper(self):
        root, sd, pd = self._clone("in_pre")
        with open(root / "data" / "processed_v2" / "pretrain.jsonl", "ab") as f:
            f.write(b"\n")
        self._expect_check_error(root, sd, "INPUT_MISMATCH")
        # skipping input verification accepts the drift (escape hatch is explicit)
        chk = check_split(sd, root=root, verify_inputs=False)
        self.assertEqual(chk["status"], "CHECK_OK")

        root, sd, pd = self._clone("tok")
        tokp = root / "data" / "tokenizer.json"
        tokp.write_bytes(tokp.read_bytes() + b" ")
        self._expect_check_error(root, sd, "TOKENIZER_FINGERPRINT_MISMATCH")

        root, sd, pd = self._clone("notice")
        (root / "NOTICE.txt").write_text("CHANGED NOTICE\n", encoding="utf-8")
        self._expect_check_error(root, sd, "NOTICE_MISMATCH")

        root, sd, pd = self._clone("notice_empty")
        (root / "NOTICE.txt").write_text("   \n", encoding="utf-8")
        _edit_json(sd / "manifest.json", lambda m: m["notice"].update({
            "bytes": (root / "NOTICE.txt").stat().st_size,
            "sha256": hashlib.sha256((root / "NOTICE.txt").read_bytes()).hexdigest(),
        }))
        # without re-sealing the core hash no longer matches (notice is in core)
        self._expect_check_error(root, sd, "MANIFEST_CORE_MISMATCH")
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "NOTICE_EMPTY")

    def test_manifest_metadata_tamper(self):
        cases = [
            ("status", lambda m: m.update({"status": "FROZEN"}), "STATUS_INVALID"),
            ("format", lambda m: m.update({"format_version": 2}), "MANIFEST_FORMAT_MISMATCH"),
            ("splitver", lambda m: m.update({"split_version": "v2"}), "SPLIT_VERSION_MISMATCH"),
            ("alg", lambda m: m["algorithm"].update({"version": "x"}), "ALGORITHM_MISMATCH"),
            ("builder", lambda m: m["builder"].update({"sha256": "0" * 64}), "BUILDER_SHA_MISMATCH"),
            ("overflow", lambda m: m["params"].update({"overflow_policy": "truncate"}), "OVERFLOW_POLICY_NOT_APPROVED"),
            ("seqlen", lambda m: m["params"].update({"seq_len": 4}), "PARAMS_INVALID"),
            ("vocab", lambda m: m["tokenizer"].update({"vocab_size": 100}), "TOKENIZER_CONTRACT_MISMATCH"),
            ("tokids", lambda m: m["tokenizer"].update({"eos_id": 5}), "TOKENIZER_CONTRACT_MISMATCH"),
            ("allow_bad", lambda m: (m["quarantine_guard"].update({"allowlist": ["docs-mdn-en"]})), "ALLOWLIST_INVALID"),
            ("sources_mismatch", lambda m: m["quarantine_guard"].update({"allowlist": ["docs-rust-book"]}), "SOURCES_MISMATCH"),
            ("hits", lambda m: m["quarantine_guard"].update({"hits": ["qa-oasst2"]}), "QUARANTINE_HITS"),
            ("excluded_present", lambda m: m["integrity"].update({"excluded_sources_present": ["docs-mdn-en"]}), "EXCLUDED_SOURCE_PRESENT"),
            ("source_status", lambda m: m["sources"][0].update({"license_status": "PARTIAL"}), "SOURCE_STATUS_INVALID"),
            ("source_ai", lambda m: m["sources"][0].update({"ai_training": "prohibited"}), "SOURCE_STATUS_INVALID"),
            ("sources_order", lambda m: m["sources"].reverse(), "SOURCES_MISMATCH"),
            ("approval", lambda m: m["approval_refs"].pop("TH-09"), "APPROVAL_REFS_MISSING"),
            ("approval_empty", lambda m: m["approval_refs"].update({"TH-09": "  "}), "APPROVAL_REFS_MISSING"),
            ("stats_sft", lambda m: m["stats"]["sft"]["train"].update({"windows": m["stats"]["sft"]["train"]["windows"] + 1}), "SFT_STATS_MISMATCH"),
            ("stats_pre", lambda m: m["stats"]["pretrain"]["train"].update({"tokens": m["stats"]["pretrain"]["train"]["tokens"] + 1}), "PRETRAIN_STATS_MISMATCH"),
        ]
        for name, fn, code in cases:
            with self.subTest(case=name):
                root, sd, pd = self._clone("m_" + name)
                _edit_json(sd / "manifest.json", fn)
                _reseal_split(root, sd)
                self._expect_check_error(root, sd, code)

        # core mismatch without re-sealing
        root, sd, pd = self._clone("m_core")
        _edit_json(sd / "manifest.json", lambda m: m["params"].update({"seed": 999}))
        self._expect_check_error(root, sd, "MANIFEST_CORE_MISMATCH")
        # manifest_id mismatch without re-sealing
        root, sd, pd = self._clone("m_id")
        _edit_json(sd / "manifest.json", lambda m: m.update({"manifest_id": "0" * 64}))
        self._expect_check_error(root, sd, "MANIFEST_ID_MISMATCH")
        # missing required field
        root, sd, pd = self._clone("m_field")
        _edit_json(sd / "manifest.json", lambda m: m.pop("dedup"))
        _rewrite_manifest_id(sd)
        self._expect_check_error(root, sd, "MANIFEST_FIELD_MISSING")
        # output path outside split dir (re-sealed: core excludes outputs)
        root, sd, pd = self._clone("m_outpath")
        _edit_json(sd / "manifest.json", lambda m: m["outputs"]["pretrain_train_bin"].update({
            "path": "data/processed_v3/excluded_by_allowlist.json",
        }))
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "OUTPUT_OUTSIDE_SPLIT_DIR")
        # path traversal in declared path
        root, sd, pd = self._clone("m_traverse")
        _edit_json(sd / "manifest.json", lambda m: m["outputs"]["pretrain_train_bin"].update({"path": "../escape.bin"}))
        _rewrite_manifest_id(sd)
        self._expect_check_error(root, sd, "MANIFEST_PATH_INVALID")
        # absolute path in declared path
        root, sd, pd = self._clone("m_abs")
        _edit_json(sd / "manifest.json", lambda m: m["outputs"]["pretrain_val_bin"].update({"path": "/etc/evil.bin"}))
        _rewrite_manifest_id(sd)
        self._expect_check_error(root, sd, "MANIFEST_PATH_INVALID")
        # missing manifest / outside root
        root, sd, pd = self._clone("m_missing")
        self._expect_check_error(root, sd / "nope.json", "MANIFEST_MISSING")
        other_root = self.tmp / "other_root"
        other_root.mkdir()
        _expect_error(self, "SPLIT_OUTSIDE_ROOT", check_split, sd, root=other_root)

    def test_ledger_tamper(self):
        cases = [
            ("windows", lambda l: l.update({"windows_train": l["windows_train"] + 1}), "LEDGER_WINDOWS_MISMATCH"),
            ("eos", lambda l: l.update({"eos_targets_total": l["eos_targets_total"] + 1,
                                        "eos_targets_in_windows": l["eos_targets_in_windows"] + 1}), "LEDGER_EOS_MISMATCH"),
            ("role", lambda l: l.update({"role_marker_preserved_tokens": 0}), "LEDGER_ROLE_MARKER_MISMATCH"),
            ("coverage", lambda l: l.update({"document_coverage": 0.5}), "LEDGER_COVERAGE_MISMATCH"),
            ("pad", lambda l: l.update({"padding_tokens": l["padding_tokens"] + 1}), "LEDGER_PADDING_MISMATCH"),
            ("reasons", lambda l: l.update({"rejected_by_reason": {"ROLE_NOT_ALLOWED": 3}}), "LEDGER_REJECTED_REASONS"),
            ("epoch", lambda l: l["epoch_plan"].update({"status": "APPROVED"}), "LEDGER_EPOCH_PLAN"),
            ("overflow", lambda l: l.update({"overflow_policy": "truncate"}), "LEDGER_PARAMS_MISMATCH"),
            ("status", lambda l: l.update({"status": "FROZEN"}), "LEDGER_STATUS"),
            ("version", lambda l: l.update({"ledger_version": "x"}), "LEDGER_INVALID"),
            ("docs", lambda l: l.update({"docs_accepted": l["docs_accepted"] + 1}), "LEDGER_DOC_ACCOUNTING"),
            ("units", lambda l: l.update({"full_dialog_units": 1}), "LEDGER_UNITS_MISMATCH"),
            ("thresholds", lambda l: l.update({"thresholds_ref": "TH-99"}), "LEDGER_THRESHOLDS_REF"),
            ("by_source_foreign", lambda l: l["by_source"].update({"docs-mdn-en": {
                "docs_total": 0, "docs_accepted": 0, "docs_rejected": 0, "label_tokens": 0}}), "LEDGER_GROUP_SOURCE"),
            ("by_source_lang", lambda l: l["by_lang"].update({"": {
                "docs_total": 0, "docs_accepted": 0, "docs_rejected": 0, "label_tokens": 0}}), "LEDGER_GROUP_LANG"),
            ("rejected_ref", lambda l: l["rejected_dialogs_ref"].update({"count": 99}), "LEDGER_REJECTED_REF"),
            ("label_total", lambda l: l.update({"label_tokens_total": l["label_tokens_total"] + 1}), "LEDGER_MASK_MISMATCH"),
            ("threshold_eval_status", lambda l: l["threshold_evaluation"].update({
                "status": "THRESHOLDS_MET_NOT_APPROVAL",
                "technical_verification": "VERIFIED",
            }), "LEDGER_THRESHOLD_EVALUATION_MISMATCH"),
            ("threshold_eval_pass", lambda l: l["threshold_evaluation"]["checks"]["eos_coverage"].update({
                "status": "PASS", "value": 1.0,
            }), "LEDGER_THRESHOLD_EVALUATION_MISMATCH"),
            ("threshold_eval_removed", lambda l: l.pop("threshold_evaluation"), "LEDGER_THRESHOLD_EVALUATION_MISMATCH"),
            ("threshold_eval_dry", lambda l: l["threshold_evaluation"]["dry_run"].update({
                "status": "PASS", "value": True,
            }), "LEDGER_THRESHOLD_EVALUATION_MISMATCH"),
            ("mode", lambda l: l.update({"mode": "DRY_RUN"}), "LEDGER_MODE"),
            ("rejected_eos", lambda l: l.update({
                "eos_targets_in_rejected_docs": l["eos_targets_in_rejected_docs"] + 1,
            }), "LEDGER_EOS_MISMATCH"),
            ("prompt_tokens", lambda l: l.update({
                "full_prompt_response_tokens_total": l["full_prompt_response_tokens_total"] + 1,
            }), "LEDGER_TOKENS_MISMATCH"),
            ("prompt_share", lambda l: l.update({
                "full_prompt_response_share": 0.99,
            }), "LEDGER_COVERAGE_MISMATCH"),
            ("eos_share", lambda l: l.update({"eos_coverage": 1.0}), "LEDGER_COVERAGE_MISMATCH"),
            ("assistant_turns", lambda l: l.update({
                "assistant_turns_in_windows": l["assistant_turns_in_windows"] + 1,
            }), "LEDGER_TURNS_MISMATCH"),
            ("user_eos", lambda l: l.update({
                "user_eos_tokens_in_windows": l["user_eos_tokens_in_windows"] + 1,
            }), "LEDGER_EOS_MISMATCH"),
        ]
        for name, fn, code in cases:
            with self.subTest(case=name):
                root, sd, pd = self._clone("l_" + name)
                _edit_json(sd / "sft_th01_ledger.json", fn)
                _reseal_split(root, sd)
                self._expect_check_error(root, sd, code)

        # ledger binding mismatch: ledger rewritten + outputs re-hashed, but core binding not updated
        root, sd, pd = self._clone("l_binding")
        _edit_json(sd / "sft_th01_ledger.json", lambda l: l.update({"split_manifest_sha256": "0" * 64}))
        _reseal_split(root, sd, bind_ledger=False)
        self._expect_check_error(root, sd, "LEDGER_MANIFEST_BINDING")

    def test_index_and_rejected_tamper(self):
        cases = [
            ("sha", lambda rows: rows[0].update({"window_sha256": "0" * 64}), "INDEX_WINDOW_SHA_MISMATCH"),
            ("complete", lambda rows: rows[0]["units"][0].update({"complete": False}), "INDEX_UNITS_INVALID"),
            ("kind", lambda rows: rows[0]["units"][0].update({"kind": "turn_pair"}), "INDEX_UNITS_INVALID"),
            ("direction", lambda rows: rows[0]["units"][0].update({"direction": "code"}), "INDEX_UNITS_INVALID"),
            ("source", lambda rows: rows[0]["units"][0].update({"source": "docs-mdn-en"}), "INDEX_UNIT_SOURCE"),
            ("docid", lambda rows: rows[0]["units"][0].update({"doc_id": ""}), "INDEX_UNIT_DOC_ID"),
            ("pad", lambda rows: rows[0].update({"pad_tokens": rows[0]["pad_tokens"] + 1}), "INDEX_PAD_MISMATCH"),
            ("start", lambda rows: rows[0]["units"][0].update({"start": 1}), "INDEX_UNITS_INVALID"),
            ("split", lambda rows: rows[0].update({"split": "val" if rows[0]["split"] == "train" else "train"}), "INDEX_ORDER_MISMATCH"),
            ("winidx", lambda rows: rows[0].update({"window_index": 99}), "INDEX_ORDER_MISMATCH"),
            ("metric", lambda rows: rows[0].update({"assistant_target_tokens": rows[0]["assistant_target_tokens"] + 1}), "INDEX_METRICS_MISMATCH"),
            ("rows_drop", lambda rows: rows[:-1], "INDEX_ROWS_MISMATCH"),
            ("units_empty", lambda rows: rows[0].update({"units": []}), "INDEX_UNITS_INVALID"),
        ]
        for name, fn, code in cases:
            with self.subTest(case=name):
                root, sd, pd = self._clone("i_" + name)
                _edit_jsonl(sd / "sft_windows_index.jsonl", fn)
                _reseal_split(root, sd)
                self._expect_check_error(root, sd, code)

        # rejected jsonl tamper (row removed) -> count mismatch
        root, sd, pd = self._clone("rej_drop")
        _edit_jsonl(sd / "sft_rejected.jsonl", lambda rows: rows[:-1])
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "REJECTED_ROWS_MISMATCH")

        # rejected reason changed -> ledger rejected_by_reason mismatch
        root, sd, pd = self._clone("rej_reason")
        _edit_jsonl(sd / "sft_rejected.jsonl", lambda rows: rows[0].update({"reason": "HACKED"}))
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "LEDGER_REJECTED_REASONS")

        # rejected row missing expected_eos_targets -> invalid (no auto-fill)
        root, sd, pd = self._clone("rej_no_eos")
        def drop_expected_eos(rows):
            rows[0].pop("expected_eos_targets")
        _edit_jsonl(sd / "sft_rejected.jsonl", drop_expected_eos)
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "REJECTED_ROW_INVALID")

        # negative expected_eos_targets / bool rejected
        root, sd, pd = self._clone("rej_bad_eos")
        _edit_jsonl(sd / "sft_rejected.jsonl", lambda rows: rows[0].update({"expected_eos_targets": -1}))
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "REJECTED_ROW_INVALID")
        root, sd, pd = self._clone("rej_bool_eos")
        _edit_jsonl(sd / "sft_rejected.jsonl", lambda rows: rows[0].update({"expected_eos_targets": True}))
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "REJECTED_ROW_INVALID")

        # rejected row bad expected_canonical_tokens type
        root, sd, pd = self._clone("rej_bad_tok")
        def bad_tok(rows):
            for r in rows:
                if r.get("expected_canonical_tokens") is not None:
                    r["expected_canonical_tokens"] = "12"
                    break
        _edit_jsonl(sd / "sft_rejected.jsonl", bad_tok)
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "REJECTED_ROW_INVALID")

        # index row missing per-turn metric -> INDEX_METRICS_MISMATCH
        root, sd, pd = self._clone("idx_turns")
        _edit_jsonl(sd / "sft_windows_index.jsonl", lambda rows: rows[0].update({
            "assistant_turns": rows[0]["assistant_turns"] + 1,
        }))
        _reseal_split(root, sd)
        self._expect_check_error(root, sd, "INDEX_METRICS_MISMATCH")

    def test_second_assistant_turn_without_marker_detected(self):
        """Regression for TH-01 defect: one seen-marker bool per window missed later turns."""
        sys.path.insert(0, ROOT)
        from v3.role_contract import ASSISTANT_ID, EOS_ID, USER_ID
        from v3.sft_packing import PackingStructureError, Unit, pack_units, parse_unit_turns

        # Canonical 2-turn dialog: U <u1> EOS A <a1> EOS U <u2> EOS A <a2> EOS
        ids = [USER_ID, 10, EOS_ID, ASSISTANT_ID, 11, EOS_ID,
               USER_ID, 12, EOS_ID, ASSISTANT_ID, 13, EOS_ID]
        mask = [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1]
        unit = Unit(doc_id="d1", unit_index=0, kind="full_dialog",
                    token_ids=ids, mask=mask, two_turns=False, n_messages=4)
        # valid structure parses two assistant turns with 2 EOS targets
        parsed = parse_unit_turns(ids, mask, 0, len(ids))
        self.assertEqual(parsed["assistant_turns"], 2)
        self.assertEqual(parsed["user_turns"], 2)
        self.assertEqual(parsed["assistant_eos_tokens"], 2)
        self.assertEqual(parsed["user_eos_tokens"], 2)
        self.assertEqual(parsed["role_marker_preserved_tokens"], 4)
        packed = pack_units([unit], 16)
        self.assertEqual(packed["ledger"]["assistant_turns"], 2)
        self.assertEqual(packed["ledger"]["eos_target_tokens"], 2)

        # Drop the SECOND assistant marker (replace with ordinary token):
        # the old single-bool check missed this; per-turn parser must fail.
        bad_ids = list(ids)
        bad_ids[9] = 14  # second assistant marker replaced
        bad = Unit(doc_id="d2", unit_index=0, kind="full_dialog",
                   token_ids=bad_ids, mask=mask, two_turns=False, n_messages=4)
        with self.assertRaises(PackingStructureError) as cm:
            pack_units([bad], 16)
        self.assertEqual(cm.exception.code, "ROLE_MARKER_MISSING")
        with self.assertRaises(PackingStructureError) as cm2:
            parse_unit_turns(bad_ids, mask, 0, len(bad_ids))
        self.assertEqual(cm2.exception.code, "ROLE_MARKER_MISSING")

        # Remove EOS from second assistant turn -> MESSAGE_NOT_EOS_TERMINATED
        # (turn runs into the next turn's marker or unit end).
        no_eos = list(ids)
        no_eos[11] = 15  # second assistant EOS replaced by content token
        bad2 = Unit(doc_id="d3", unit_index=0, kind="full_dialog",
                    token_ids=no_eos, mask=mask, two_turns=False, n_messages=4)
        with self.assertRaises(PackingStructureError) as cm3:
            pack_units([bad2], 16)
        self.assertEqual(cm3.exception.code, "MESSAGE_NOT_EOS_TERMINATED")

        # Wrong EOS mask on second assistant EOS -> ROLE_EOS_MASK_MISMATCH
        bad_mask = list(mask)
        bad_mask[11] = 0
        with self.assertRaises(PackingStructureError) as cm4:
            parse_unit_turns(ids, bad_mask, 0, len(ids))
        self.assertEqual(cm4.exception.code, "ROLE_EOS_MASK_MISMATCH")

        # Assistant content with mask 0 -> MASK_ROLE_MISMATCH
        bad_mask2 = list(mask)
        bad_mask2[10] = 0
        with self.assertRaises(PackingStructureError) as cm5:
            parse_unit_turns(ids, bad_mask2, 0, len(ids))
        self.assertEqual(cm5.exception.code, "MASK_ROLE_MISMATCH")

        # Dialog ending with user turn -> LAST_ROLE_MUST_BE_ASSISTANT
        with self.assertRaises(PackingStructureError) as cm6:
            parse_unit_turns(ids[:3], mask[:3], 0, 3)
        self.assertEqual(cm6.exception.code, "LAST_ROLE_MUST_BE_ASSISTANT")


class TestProtectedPathsAndLegacyIsolation(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_paths_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_protected_output_paths_refused(self):
        fx = _Fixture(self.tmp / "prot")
        self.assertNotIn("data/splits", PROTECTED_RELATIVE_PATHS)
        self.assertNotIn("data/processed_v3", PROTECTED_RELATIVE_PATHS)
        self.assertNotIn("data/splits/v3", PROTECTED_RELATIVE_PATHS)
        for rel in (
            "data/processed", "data/processed/sub", "data/processed_v2", "data/processed_v2/sub",
            "data/splits/v1", "data/splits/v2", "data/splits/v2/x", "data/sft_strict",
            "data/agent_skills", "kaggle_bundle", "kaggle_bundle_v3", "eval",
            "eval_post_train_50m_v2", "techcore_unified_dataset", "trainer", "v3",
            "v3/out", "tests", "tests/out",
        ):
            for which in ("out_processed", "out_split"):
                with self.subTest(rel=rel, which=which):
                    other = "data/splits/v3" if which == "out_processed" else "data/processed_v3"
                    args = fx.args(dry_run=True, **{which: rel})
                    args["out_split" if which == "out_processed" else "out_processed"] = other
                    _expect_error(self, "PROTECTED_OUTPUT_PATH", build_v3_dataset, args, now_utc=TS)
        outside = self.tmp / "outside_out"
        _expect_error(self, "OUTPUT_OUTSIDE_ROOT", build_v3_dataset,
                      fx.args(dry_run=True, out_processed=str(outside)), now_utc=TS)
        _expect_error(self, "OUTPUT_OUTSIDE_ROOT", build_v3_dataset,
                      fx.args(dry_run=True, out_split="../escape"), now_utc=TS)
        for a_, b_ in (("out/a", "out/a"), ("out/a", "out/a/b"), ("out/a/b", "out/a")):
            with self.subTest(a=a_, b=b_):
                _expect_error(self, "OUTPUT_PATHS_OVERLAP", build_v3_dataset,
                              fx.args(dry_run=True, out_processed=a_, out_split=b_), now_utc=TS)
        self.assertFalse((fx.root / "out").exists())

    def test_nonempty_or_file_output_dir_refused(self):
        fx = _Fixture(self.tmp / "nonempty")
        pd = fx.root / "data" / "processed_v3"
        pd.mkdir(parents=True)
        (pd / "existing.txt").write_text("keep", encoding="utf-8")
        _expect_error(self, "OUTPUT_NOT_EMPTY", build_v3_dataset, fx.args(), now_utc=TS)
        self.assertEqual((pd / "existing.txt").read_text(encoding="utf-8"), "keep")
        self.assertFalse(fx.split_dir.exists())
        # dry-run tolerates pre-existing output dir and writes nothing into it
        res = build_v3_dataset(fx.args(dry_run=True), now_utc=TS)
        self.assertEqual(res["status"], "DRY_RUN_OK")
        self.assertEqual(sorted(p.name for p in pd.iterdir()), ["existing.txt"])
        # a file at the output path is rejected
        fx2 = _Fixture(self.tmp / "fileout")
        (fx2.root / "data" / "splits").mkdir(parents=True, exist_ok=True)
        (fx2.root / "data" / "splits" / "v3").write_text("file", encoding="utf-8")
        _expect_error(self, "OUTPUT_NOT_DIRECTORY", build_v3_dataset, fx2.args(), now_utc=TS)
        # existing empty output dirs are accepted
        fx3 = _Fixture(self.tmp / "emptydirs")
        (fx3.root / "data" / "processed_v3").mkdir(parents=True)
        (fx3.root / "data" / "splits" / "v3").mkdir(parents=True)
        res3 = build_v3_dataset(fx3.args(), now_utc=TS)
        self.assertEqual(res3["status"], "BUILT")

    def test_legacy_v2_tree_untouched_and_unused_files_never_read(self):
        fx = _Fixture(self.tmp / "legacy", write_processed_v2={
            "strict_persona.jsonl": "{this is not valid json at all\n",
            "tool_use_v2.jsonl": "{also not valid json\n",
            "other_unused.jsonl": "garbage\n",
        })
        legacy_files = {
            "data/splits/v2/manifest.json": '{"legacy": true, "split_version": "v2"}\n',
            "data/splits/v1/manifest.json": '{"legacy": true}\n',
            "data/processed/bins/pretrain_train.bin": b"\x01\x02\x03\x04",
            "data/sft_strict/sft.jsonl": "{}\n",
            "data/agent_skills/skill.json": "{}\n",
            "kaggle_bundle/manifest.json": '{"format_version": 2}\n',
            "eval/run_eval.py": "# legacy eval runner\n",
            "tests/test_eval_runner.py": "# legacy eval tests\n",
        }
        for rel, content in legacy_files.items():
            p = fx.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                p.write_bytes(content)
            else:
                p.write_text(content, encoding="utf-8")
        watched = list(legacy_files) + [
            "data/processed_v2/pretrain.jsonl", "data/processed_v2/sft_raw.jsonl",
            "data/processed_v2/strict_persona.jsonl", "data/processed_v2/tool_use_v2.jsonl",
            "data/processed_v2/other_unused.jsonl",
            "techcore_unified_dataset/source_registry.json", "techcore_unified_dataset/manifest.json",
            "techcore_unified_dataset/quarantine/INDEX.json", "data/tokenizer.json",
            "approval.json", "NOTICE.txt",
        ]
        before = {rel: hashlib.sha256((fx.root / rel).read_bytes()).hexdigest() for rel in watched}
        # dry-run reads only the expected files and writes nothing
        res_d = build_v3_dataset(fx.args(dry_run=True), now_utc=TS)
        self.assertEqual(res_d["status"], "DRY_RUN_OK")
        self.assertFalse(fx.proc_dir.exists() or fx.split_dir.exists())
        res = build_v3_dataset(fx.args(), now_utc=TS)
        self.assertEqual(res["status"], "BUILT")
        chk = check_split(fx.split_dir, root=fx.root)
        self.assertEqual(chk["status"], "CHECK_OK")
        after = {rel: hashlib.sha256((fx.root / rel).read_bytes()).hexdigest() for rel in watched}
        self.assertEqual(before, after)
        # no files were created in legacy V2 dirs
        v2_files = sorted(p.relative_to(fx.root).as_posix() for p in (fx.root / "data" / "splits" / "v2").rglob("*") if p.is_file())
        self.assertEqual(v2_files, ["data/splits/v2/manifest.json"])
        # V3 outputs exist only in the V3 directories (no bundle produced)
        self.assertTrue((fx.root / "data" / "splits" / "v3" / "manifest.json").is_file())
        self.assertTrue((fx.root / "data" / "processed_v3" / "pretrain.jsonl").is_file())
        self.assertFalse((fx.root / "kaggle_bundle_v3").exists())
        # manifest never claims production freeze
        manifest = json.loads((fx.split_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "CANDIDATE")
        self.assertEqual(manifest["integrity"]["excluded_sources_present"], [])


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_cli_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_build_dry_run_real_build_and_check_cli(self):
        fx = _Fixture(self.tmp / "cli")
        rc, out, err = self._run([
            "build", "--root", str(fx.root), "--dry-run",
            "--seq-len", "64", "--seed", "1", "--val-fraction", "0.25",
        ])
        self.assertEqual(rc, 0, err)
        obj = json.loads(out)
        self.assertEqual(obj["status"], "DRY_RUN_OK")
        self.assertEqual(obj["written"], [])
        self.assertFalse(fx.proc_dir.exists() or fx.split_dir.exists())

        # real build without approval -> exit code 2 + JSON error on stderr
        fx2 = _Fixture(self.tmp / "cli2", approval=None)
        rc, out, err = self._run(["build", "--root", str(fx2.root), "--seq-len", "64"])
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        eobj = json.loads(err)
        self.assertEqual(eobj["status"], "ERROR")
        self.assertEqual(eobj["code"], "OWNER_APPROVAL_MISSING")
        self.assertFalse(fx2.proc_dir.exists() or fx2.split_dir.exists())

        # real build with owner approval + notice
        rc, out, err = self._run([
            "build", "--root", str(fx.root), "--seq-len", "64", "--seed", "1", "--val-fraction", "0.25",
            "--notice", "NOTICE.txt", "--owner-approval", "approval.json",
        ])
        self.assertEqual(rc, 0, err)
        obj = json.loads(out)
        self.assertEqual(obj["status"], "BUILT")
        self.assertEqual(len(obj["written"]), 13)
        self.assertEqual(obj["manifest"], json.loads(
            (fx.split_dir / "manifest.json").read_text(encoding="utf-8"))["manifest_id"])

        # check CLI and build --check alias
        rc, out, err = self._run(["check", "--root", str(fx.root), "--manifest", "data/splits/v3/manifest.json"])
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["status"], "CHECK_OK")
        rc, out, err = self._run(["build", "--root", str(fx.root), "--check"])
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["status"], "CHECK_OK")
        rc, out, err = self._run(["check", "--root", str(fx.root), "--manifest", "data/splits/v3/nope.json"])
        self.assertEqual(rc, 2)
        self.assertEqual(json.loads(err)["code"], "MANIFEST_MISSING")

        # invalid allowlist source via CLI
        rc, out, err = self._run(["build", "--root", str(fx.root), "--dry-run", "--sources", "docs-mdn-en"])
        self.assertEqual(rc, 2)
        self.assertEqual(json.loads(err)["code"], "SOURCE_NOT_ALLOWED")
        # invalid overflow policy is refused by argparse choices
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stderr(io.StringIO()):
                main(["build", "--root", str(fx.root), "--dry-run", "--overflow-policy", "truncate"])
        self.assertEqual(cm.exception.code, 2)
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                main(["unknown-subcommand"])

    def test_source_date_epoch_determinism(self):
        fx = _Fixture(self.tmp / "sde")
        old = os.environ.get("SOURCE_DATE_EPOCH")
        try:
            os.environ["SOURCE_DATE_EPOCH"] = "1700000000"
            res = build_v3_dataset(fx.args())
            self.assertEqual(res["status"], "BUILT")
            m = json.loads((fx.split_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m["created_utc"], "2023-11-14T22:13:20Z")
            os.environ["SOURCE_DATE_EPOCH"] = "not-an-int"
            _expect_error(self, "INVALID_SOURCE_DATE_EPOCH", build_v3_dataset,
                          fx.args(out_processed="out_p2", out_split="out_s2"))
            _expect_error(self, "INVALID_CREATED_UTC", build_v3_dataset,
                          fx.args(out_processed="out_p3", out_split="out_s3"), now_utc="2026-01-01 00:00:00")
            self.assertFalse((fx.root / "out_p2").exists() or (fx.root / "out_p3").exists())
        finally:
            if old is None:
                os.environ.pop("SOURCE_DATE_EPOCH", None)
            else:
                os.environ["SOURCE_DATE_EPOCH"] = old


class TestTask05TH01Hardening(unittest.TestCase):
    """Task 05 regressions: corrupted JSON/tamper/group integrity/non-finite metrics."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_th01_t05_"))
        self.base = _Fixture(self.tmp / "base")
        res = build_v3_dataset(self.base.args(), now_utc=TS)
        self.assertEqual(res["status"], "BUILT")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _clone(self, name):
        dst = self.tmp / ("c_" + name)
        shutil.copytree(self.base.root, dst)
        return dst, dst / "data" / "splits" / "v3", dst / "data" / "processed_v3"

    def test_corrupted_json_outputs_fail_closed_with_builder_codes(self):
        root, sd, pd = self._clone("bad_ledger")
        (sd / "sft_th01_ledger.json").write_bytes(b"{not-json")
        _reseal_split(root, sd, bind_ledger=False)
        _expect_error(self, "LEDGER_INVALID", check_split, sd, root=root)

        root, sd, pd = self._clone("bad_excl")
        (pd / "excluded_by_allowlist.json").write_bytes(b"{not-json")
        _reseal_split(root, sd)
        _expect_error(self, "PROCESSED_SCHEMA", check_split, sd, root=root)

    def test_sum_preserving_group_and_processed_index_tamper_detected(self):
        root, sd, pd = self._clone("group_swap")
        def swap_langs(l):
            l["by_lang"]["ru"], l["by_lang"]["en"] = l["by_lang"]["en"], l["by_lang"]["ru"]
        _edit_json(sd / "sft_th01_ledger.json", swap_langs)
        _reseal_split(root, sd)
        _expect_error(self, "LEDGER_GROUP_MISMATCH", check_split, sd, root=root)

        root, sd, pd = self._clone("proc_index")
        def change_lang(rows):
            rows[0]["lang"] = "xx-mismatch"
        _edit_jsonl(pd / "sft_v3.jsonl", change_lang)
        _reseal_split(root, sd)
        _expect_error(self, "PROCESSED_INDEX_MISMATCH", check_split, sd, root=root)

        root, sd, pd = self._clone("rej_collide")
        def collide(rows):
            rows[1]["doc_id"] = rows[0]["doc_id"]
        _edit_jsonl(sd / "sft_rejected.jsonl", collide)
        _reseal_split(root, sd)
        _expect_error(self, "REJECTED_ROW_INVALID", check_split, sd, root=root)

    def test_threshold_eval_rejects_non_finite_values_and_never_approves(self):
        from v3.build_dataset_v3 import evaluate_th01_thresholds
        base = {
            "document_coverage": 1.0, "eos_coverage": 1.0,
            "full_prompt_response_share": 1.0, "role_marker_preservation": 1.0,
        }
        for bad in (float("nan"), float("inf"), float("-inf")):
            metrics = dict(base)
            metrics["eos_coverage"] = bad
            ev = evaluate_th01_thresholds(
                metrics, epoch_plan={"epochs": 1.0}, mode="BUILT",
            )
            self.assertEqual(ev["checks"]["eos_coverage"]["status"], "MISSING")
            self.assertEqual(ev["status"], "METRICS_UNAVAILABLE")
            self.assertEqual(ev["technical_verification"], "NOT_VERIFIED")
            self.assertTrue(ev["threshold_evaluation_does_not_authorize_training"])
        ev2 = evaluate_th01_thresholds(base, epoch_plan={"epochs": float("nan")}, mode="BUILT")
        self.assertEqual(ev2["checks"]["epochs"]["status"], "NOT_EVALUATED")
        self.assertNotIn(ev2["status"], ("PASS", "THRESHOLDS_MET_NOT_APPROVAL"))

    def test_all_rejected_real_build_checks_ok_and_fails_thresholds(self):
        fx = _Fixture(self.tmp / "allrej", sft=[
            _sft("bad", [{"role": "system", "content": "sys"}, _u("hi"), _a("ok")], lang="ru"),
        ])
        res = build_v3_dataset(fx.args(), now_utc=TS)
        self.assertEqual(res["status"], "BUILT")
        ledger = res["th01_ledger"]
        self.assertEqual(ledger["docs_total"], 1)
        self.assertEqual(ledger["docs_accepted"], 0)
        self.assertEqual(ledger["docs_rejected"], 1)
        self.assertEqual(ledger["windows_train"], 0)
        self.assertEqual(ledger["windows_val"], 0)
        self.assertEqual(ledger["threshold_evaluation"]["status"], "THRESHOLDS_NOT_MET")
        chk = check_split(fx.split_dir, root=fx.root)
        self.assertEqual(chk["status"], "CHECK_OK")
        self.assertEqual(chk["docs_accepted"], 0)


if __name__ == "__main__":
    unittest.main()
