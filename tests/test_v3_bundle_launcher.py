#!/usr/bin/env python3
"""Tests for the V3 relocatable Kaggle bundle, packer and launchers.

All tests build synthetic project roots via ``tests.test_v3_dataset_builder._Fixture``
and never touch real legacy V2 artifacts or production directories.
"""

import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.pack_kaggle_bundle_v3 import check_bundle_v3, pack_bundle_v3  # noqa: E402
from tests.test_v3_dataset_builder import _Fixture  # noqa: E402
from v3.build_dataset_v3 import (  # noqa: E402
    BuilderError,
    build_v3_dataset,
    check_split,
)
from v3.bundle_v3 import (  # noqa: E402
    BUNDLE_FILE_ROLES,
    BUNDLE_FORMAT_VERSION,
    BUNDLE_MANIFEST_FILENAME,
    BUNDLE_VERSION,
    LAUNCHER_FILES,
    LAUNCH_FIELDS,
    RUNTIME_REQUIRED,
    SPLIT_MANIFEST_DEFAULT,
    TRAINER_REL_PATH,
    BundleError,
    canonical_dataset_sha256,
    load_launch_config,
    validate_launch_config,
    validate_launch_for_bundle,
    verify_bundle_v3,
)
from v3.sft_batcher_v3 import load_v3_split  # noqa: E402

FIXED_NOW = "2026-01-01T00:00:00Z"
PROJECT_ROOT = Path(ROOT)
PRETRAIN_BIN = "data/splits/v3/pretrain_train.bin"
LEDGER = "data/splits/v3/sft_th01_ledger.json"
INDEX = "data/splits/v3/sft_windows_index.jsonl"
REJECTED = "data/splits/v3/sft_rejected.jsonl"


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_hashes(base):
    base = Path(base)
    out = {}
    for p in sorted(base.rglob("*")):
        if p.is_file():
            out[p.relative_to(base).as_posix()] = sha_file(p)
    return out


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_main(mod, argv):
    old = sys.argv
    sys.argv = argv
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                mod.main()
            except SystemExit as e:
                if isinstance(e.code, str):
                    buf.write(e.code)
                return e.code, buf.getvalue()
        return None, buf.getvalue()
    finally:
        sys.argv = old


def install_fake_subprocess(mod, calls, rc=0):
    class SP:
        @staticmethod
        def call(cmd):
            calls.append(list(cmd))
            return rc
    mod.subprocess = SP


def make_project(base, *, build=True):
    """Synthetic project root with V2 inputs, V3 runtime, trainer and launchers."""
    fx = _Fixture(base)
    root = fx.root
    for rel in list(RUNTIME_REQUIRED) + [TRAINER_REL_PATH]:
        src = PROJECT_ROOT / rel
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    ldir = root / "kaggle_bundle_v3"
    ldir.mkdir(parents=True, exist_ok=True)
    for name in LAUNCHER_FILES:
        shutil.copyfile(PROJECT_ROOT / "kaggle_bundle_v3" / name, ldir / name)
    if build:
        res = build_v3_dataset(fx.args(), now_utc=FIXED_NOW)
        if res.get("status") != "BUILT":
            raise RuntimeError(f"unexpected build status: {res.get('status')}")
    return fx


def valid_launch_config(**over):
    cfg = {
        "schema": "techcore.launch.v3/1",
        "approval_ref": "OWNER-APPROVAL-TEST-ONLY",
        "seq_len": 64,
        "pretrain": {
            "batch_size": 1,
            "grad_accum": 1,
            "max_steps": 1,
            "lr": 0.0001,
            "min_lr_ratio": 0.1,
            "weight_decay": 0.1,
            "warmup": 1,
            "grad_checkpoint": False,
            "save_every": 0,
            "eval_every": 0,
            "seed": 42,
        },
        "sft": {
            "batch_size": 1,
            "grad_accum": 1,
            "max_steps": 1,
            "lr": 0.0001,
            "min_lr_ratio": 0.1,
            "weight_decay": 0.1,
            "warmup": 1,
            "grad_checkpoint": False,
            "save_every": 0,
            "eval_every": 0,
            "seed": 42,
        },
    }
    for k, v in over.items():
        if k in ("pretrain", "sft") and isinstance(v, dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class _V3BundleBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cls_tmp = Path(tempfile.mkdtemp(prefix="v3_bundle_class_"))
        cls.proj_root = cls.cls_tmp / "proj"
        make_project(cls.proj_root, build=True)
        cls.bundle = cls.proj_root / "bundle_ok"
        cls.pack_res = pack_bundle_v3(
            cls.proj_root,
            split="data/splits/v3",
            bundle="bundle_ok",
            notice="NOTICE.txt",
            now_utc=FIXED_NOW,
        )
        cls.bundle_manifest = json.loads(
            (cls.bundle / BUNDLE_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.cls_tmp, ignore_errors=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_bundle_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def copy_bundle(self, name="bundle_copy"):
        dst = self.tmp / name
        shutil.copytree(self.bundle, dst)
        return dst

    def copy_project(self, name="proj_copy"):
        dst = self.tmp / name
        shutil.copytree(self.proj_root, dst)
        return dst

    def mutate_manifest(self, bundle, fn):
        p = bundle / BUNDLE_MANIFEST_FILENAME
        m = json.loads(p.read_text(encoding="utf-8"))
        fn(m)
        write_json(p, m)

    def assert_bundle_error(self, fn, expected_code, *args, **kwargs):
        with self.assertRaises(BundleError) as cm:
            fn(*args, **kwargs)
        self.assertEqual(cm.exception.code, expected_code, str(cm.exception))
        return cm.exception


class TestPackAndVerify(_V3BundleBase):
    def test_pack_bundle_contract_and_layout(self):
        res = self.pack_res
        self.assertEqual(res["status"], "BUNDLE_PACKED")
        self.assertEqual(res["manifest_id"], self.bundle_manifest["manifest_id"])
        self.assertEqual(res["dataset_sha256"], self.bundle_manifest["dataset_sha256"])
        self.assertEqual(res["bundle_files"], 32)
        self.assertEqual(res["runtime_files_checked"], len(RUNTIME_REQUIRED))

        m = self.bundle_manifest
        self.assertEqual(m["format_version"], BUNDLE_FORMAT_VERSION)
        self.assertEqual(m["bundle_version"], BUNDLE_VERSION)
        self.assertEqual(m["split_version"], "v3")
        self.assertEqual(m["created_utc"], FIXED_NOW)
        self.assertEqual(m["seq_len"], 64)
        self.assertEqual(m["overflow_policy"], "reject")
        self.assertEqual(sorted(m["files"]), sorted(BUNDLE_FILE_ROLES))
        self.assertEqual(m["dataset_sha256"], canonical_dataset_sha256(m["files"]))
        self.assertEqual(m["split_manifest"]["sha256"], m["split_manifest_sha256"])
        self.assertEqual(m["split_manifest"]["path"], SPLIT_MANIFEST_DEFAULT)
        self.assertEqual(m["split_manifest_sha256"], sha_file(self.bundle / SPLIT_MANIFEST_DEFAULT))
        self.assertEqual(m["trainer"]["path"], TRAINER_REL_PATH)
        self.assertEqual([x["path"] for x in m["runtime_files"]], list(RUNTIME_REQUIRED))
        self.assertEqual([x["path"] for x in m["launchers"]], list(LAUNCHER_FILES))
        for role in BUNDLE_FILE_ROLES:
            ent = m["files"][role]
            self.assertEqual(ent["role"], role)
            p = self.bundle / ent["path"]
            self.assertTrue(p.is_file(), ent["path"])
            self.assertEqual(p.stat().st_size, ent["bytes"])
            self.assertEqual(sha_file(p), ent["sha256"])

        # Required project-relative layout exists in the bundle.
        for rel in (
            "data/splits/v3/manifest.json",
            "data/processed_v3/pretrain.jsonl",
            "data/processed_v3/sft_v3.jsonl",
            "data/processed_v2/pretrain.jsonl",
            "data/processed_v2/sft_raw.jsonl",
            "data/tokenizer.json",
            "NOTICE.txt",
            "trainer/train.py",
            "run_pretrain.py",
            "run_sft.py",
            "launch_config_v3.template.json",
            "techcore_unified_dataset/source_registry.json",
            "techcore_unified_dataset/manifest.json",
            *RUNTIME_REQUIRED,
        ):
            self.assertTrue((self.bundle / rel).is_file(), rel)

        before = tree_hashes(self.bundle)
        summary = verify_bundle_v3(self.bundle)
        self.assertEqual(summary["status"], "BUNDLE_CHECK_OK")
        self.assertEqual(summary["files_checked"], sorted(BUNDLE_FILE_ROLES))
        self.assertEqual(summary["required_files_checked"], len(BUNDLE_FILE_ROLES))
        self.assertEqual(summary["runtime_files_checked"], len(RUNTIME_REQUIRED))
        self.assertEqual(summary["manifest_id"], m["manifest_id"])
        self.assertEqual(summary["dataset_sha256"], m["dataset_sha256"])
        self.assertEqual(summary["split_manifest_sha256"], m["split_manifest_sha256"])
        self.assertEqual(summary["root"], str(self.bundle.resolve()))
        self.assertEqual(tree_hashes(self.bundle), before, "verify must be read-only")

        chk = check_bundle_v3(
            self.proj_root, split="data/splits/v3", bundle="bundle_ok", notice="NOTICE.txt",
        )
        self.assertEqual(chk["status"], "BUNDLE_CHECK_OK")
        self.assertTrue(chk["external_split_checked"])
        self.assertEqual(tree_hashes(self.bundle), before, "check must be read-only")
        self.assertEqual(chk["launch_config"], None)

        # Direct check_split against bundle root with verify_inputs=True.
        sm = check_split(self.bundle / SPLIT_MANIFEST_DEFAULT, root=self.bundle, verify_inputs=True)
        self.assertEqual(sm["manifest_id"], m["manifest_id"])

    def test_check_writes_nothing_and_relocated_bundle_is_self_contained(self):
        relocated = self.tmp / "elsewhere" / "bundle_relocated"
        relocated.parent.mkdir(parents=True)
        shutil.copytree(self.bundle, relocated)
        before = tree_hashes(relocated)
        # verify with default external lookups only (no project root nearby).
        s1 = verify_bundle_v3(relocated)
        self.assertEqual(s1["status"], "BUNDLE_CHECK_OK")
        self.assertEqual(s1["root"], str(relocated.resolve()))
        # check_bundle_v3 with relocated bundle as its own root.
        s2 = check_bundle_v3(relocated, bundle=".", split="data/splits/v3")
        self.assertEqual(s2["status"], "BUNDLE_CHECK_OK")
        self.assertTrue(s2["external_split_checked"])
        self.assertEqual(tree_hashes(relocated), before)
        self.assertFalse(any(p.name.endswith(".tmp") for p in relocated.rglob("*")))

        # load_v3_split works against --v3-root <relocated bundle> with verify_inputs=True.
        mp = relocated / "data/splits/v3/manifest.json"
        loaded = load_v3_split(mp, root=relocated, mode="sft", seq_len=64, verify_inputs=True)
        self.assertEqual(loaded["manifest_id"], self.bundle_manifest["manifest_id"])
        self.assertEqual(loaded["stats"]["sft_windows"]["train"], 1)
        self.assertTrue(all(Path(v).is_file() for v in loaded["paths"].values()))
        pre = load_v3_split(mp, root=relocated, mode="pretrain", verify_inputs=True)
        self.assertEqual(pre["stats"]["pretrain"]["train"]["tokens"] > 0, True)

    def test_pack_refuses_clobber_invalid_notice_and_no_partial_output(self):
        proj = self.copy_project()
        bundle_dir = proj / "bundle_ok"
        # Non-empty destination refused.
        self.assert_bundle_error(
            pack_bundle_v3, "BUNDLE_ALREADY_EXISTS",
            proj, split="data/splits/v3", bundle="bundle_ok", notice="NOTICE.txt",
        )
        # Empty existing dir is allowed and replaced atomically.
        empty = proj / "empty_dest"
        empty.mkdir()
        r = pack_bundle_v3(proj, split="data/splits/v3", bundle="empty_dest",
                           notice="NOTICE.txt", now_utc=FIXED_NOW)
        self.assertEqual(r["status"], "BUNDLE_PACKED")
        # Missing/mismatched notice refused before writing.
        self.assert_bundle_error(
            pack_bundle_v3, "NOTICE_MISSING",
            proj, split="data/splits/v3", bundle="b2",
        )
        (proj / "OTHER_NOTICE.txt").write_text("different\n", encoding="utf-8")
        self.assert_bundle_error(
            pack_bundle_v3, "NOTICE_MISMATCH",
            proj, split="data/splits/v3", bundle="b2", notice="OTHER_NOTICE.txt",
        )
        self.assert_bundle_error(
            pack_bundle_v3, "NOTICE_MISSING",
            proj, split="data/splits/v3", bundle="b2", notice="no_such_notice.txt",
        )
        self.assertFalse((proj / "b2").exists())

        # Tampered source split fails pack and leaves no temp/bundle leftovers.
        bad = proj / PRETRAIN_BIN
        data = bytearray(bad.read_bytes())
        data[0] ^= 0xFF
        bad.write_bytes(bytes(data))
        with self.assertRaises((BundleError, BuilderError)) as cm:
            pack_bundle_v3(proj, split="data/splits/v3", bundle="b3",
                           notice="NOTICE.txt", now_utc=FIXED_NOW)
        self.assertTrue(getattr(cm.exception, "code", None))
        self.assertFalse((proj / "b3").exists())
        self.assertEqual(list(proj.glob("b3.tmp-*")), [])
        # The pre-existing bundle_ok from the copy is untouched by failed runs.
        self.assertTrue((bundle_dir / BUNDLE_MANIFEST_FILENAME).is_file())

    def test_pack_rejects_non_candidate_and_v2_split(self):
        proj = self.copy_project()
        sp = proj / SPLIT_MANIFEST_DEFAULT
        sm = json.loads(sp.read_text(encoding="utf-8"))
        sm["status"] = "APPROVED"
        write_json(sp, sm)
        with self.assertRaises((BundleError, BuilderError)) as cm:
            pack_bundle_v3(proj, split="data/splits/v3", bundle="b_fail",
                           notice="NOTICE.txt", now_utc=FIXED_NOW)
        self.assertTrue(getattr(cm.exception, "code", None))
        self.assertFalse((proj / "b_fail").exists())

        proj2 = self.copy_project("proj_v2")
        sp2 = proj2 / SPLIT_MANIFEST_DEFAULT
        sm2 = json.loads(sp2.read_text(encoding="utf-8"))
        sm2["split_version"] = "v2"
        write_json(sp2, sm2)
        with self.assertRaises((BundleError, BuilderError)) as cm2:
            pack_bundle_v3(proj2, split="data/splits/v3", bundle="b_v2",
                           notice="NOTICE.txt", now_utc=FIXED_NOW)
        self.assertFalse((proj2 / "b_v2").exists())
        self.assertTrue(getattr(cm2.exception, "code", None))

    def test_v2_bundle_manifest_rejected_by_v3_verifier(self):
        bundle = self.copy_bundle()
        def mut(m):
            m["format_version"] = 1
            m["bundle_version"] = "techcore-kaggle-bundle-v2"
            m["split_version"] = "v2"
        self.mutate_manifest(bundle, mut)
        self.assert_bundle_error(verify_bundle_v3, "BUNDLE_FORMAT_MISMATCH", bundle)

        bundle2 = self.copy_bundle("b2")
        self.mutate_manifest(bundle2, lambda m: m.update({"bundle_version": "techcore-kaggle-bundle-v2"}))
        self.assert_bundle_error(verify_bundle_v3, "BUNDLE_VERSION_MISMATCH", bundle2)

        bundle3 = self.copy_bundle("b3")
        self.mutate_manifest(bundle3, lambda m: m.update({"split_version": "v2"}))
        self.assert_bundle_error(verify_bundle_v3, "SPLIT_VERSION_MISMATCH", bundle3)

        bundle4 = self.copy_bundle("b4")
        self.mutate_manifest(bundle4, lambda m: m.pop("files"))
        self.assert_bundle_error(verify_bundle_v3, "BUNDLE_FIELD_MISSING", bundle4)


class TestTamperDetection(_V3BundleBase):
    def _tamper_file(self, rel, *, append=b"X", mutate=None, expected="BUNDLE_EXTRA_MISMATCH"):
        bundle = self.copy_bundle()
        p = bundle / rel
        if mutate is not None:
            p.write_bytes(mutate(p.read_bytes()))
        else:
            p.write_bytes(p.read_bytes() + append)
        err = self.assert_bundle_error(verify_bundle_v3, expected, bundle)
        self.assertTrue(err.message)
        return bundle

    def test_tamper_split_outputs_and_inputs(self):
        # All split outputs are also in bundle manifest split_outputs map, so
        # byte tampering is caught before check_split with BUNDLE_EXTRA_MISMATCH.
        for rel in (
            PRETRAIN_BIN,
            "data/splits/v3/pretrain_val.bin",
            "data/splits/v3/sft_train_tokens.bin",
            "data/splits/v3/sft_train_mask.bin",
            "data/splits/v3/sft_val_tokens.bin",
            "data/splits/v3/sft_val_mask.bin",
            INDEX,
            LEDGER,
            REJECTED,
            "data/processed_v3/pretrain.jsonl",
            "data/processed_v3/sft_v3.jsonl",
            "data/processed_v2/pretrain.jsonl",
            "data/processed_v2/sft_raw.jsonl",
            "techcore_unified_dataset/source_registry.json",
            "techcore_unified_dataset/manifest.json",
            "techcore_unified_dataset/quarantine/INDEX.json",
        ):
            with self.subTest(rel=rel):
                b = self._tamper_file(rel)
                shutil.rmtree(b)

    def test_tamper_tokenizer_notice_trainer_runtime_launchers(self):
        cases = (
            ("data/tokenizer.json", "TOKENIZER_FINGERPRINT_MISMATCH"),
            ("NOTICE.txt", "NOTICE_MISMATCH"),
            (TRAINER_REL_PATH, "TRAINER_FINGERPRINT_MISMATCH"),
            ("v3/sft_batcher_v3.py", "RUNTIME_FINGERPRINT_MISMATCH"),
            ("v3/build_dataset_v3.py", "RUNTIME_FINGERPRINT_MISMATCH"),
            ("v3/bundle_v3.py", "RUNTIME_FINGERPRINT_MISMATCH"),
            ("data/build_validation_split.py", "RUNTIME_FINGERPRINT_MISMATCH"),
            ("run_pretrain.py", "LAUNCHER_FINGERPRINT_MISMATCH"),
            ("run_sft.py", "LAUNCHER_FINGERPRINT_MISMATCH"),
            ("launch_config_v3.template.json", "LAUNCHER_FINGERPRINT_MISMATCH"),
        )
        for rel, expected in cases:
            with self.subTest(rel=rel):
                b = self._tamper_file(rel, expected=expected)
                shutil.rmtree(b)

    def test_tamper_missing_files_and_split_manifest(self):
        # Delete a required bin.
        b = self.copy_bundle()
        (b / "data/splits/v3/sft_val_mask.bin").unlink()
        err = self.assert_bundle_error(verify_bundle_v3, "BUNDLE_EXTRA_MISMATCH", b)
        self.assertTrue(err.message)
        # Delete trainer.
        b2 = self.copy_bundle("b2")
        (b2 / TRAINER_REL_PATH).unlink()
        self.assert_bundle_error(verify_bundle_v3, "TRAINER_FINGERPRINT_MISMATCH", b2)
        # Delete runtime.
        b3 = self.copy_bundle("b3")
        (b3 / "v3/sft_packing.py").unlink()
        self.assert_bundle_error(verify_bundle_v3, "RUNTIME_FINGERPRINT_MISMATCH", b3)
        # Modify bundled split manifest (status flip) -> sha mismatch.
        b4 = self.copy_bundle("b4")
        smp = b4 / SPLIT_MANIFEST_DEFAULT
        sm = json.loads(smp.read_text(encoding="utf-8"))
        sm["status"] = "APPROVED"
        write_json(smp, sm)
        self.assert_bundle_error(verify_bundle_v3, "SPLIT_MANIFEST_SHA_MISMATCH", b4)

    def test_tamper_bundle_manifest_files_and_metadata(self):
        b1 = self.copy_bundle("b1")
        def mut_sha(m):
            m["files"]["pretrain_train_bin"]["sha256"] = "0" * 64
        self.mutate_manifest(b1, mut_sha)
        self.assert_bundle_error(verify_bundle_v3, "BUNDLE_FILE_MISMATCH", b1)

        b2 = self.copy_bundle("b2")
        self.mutate_manifest(b2, lambda m: m["files"].pop("sft_th01_ledger_json"))
        self.assert_bundle_error(verify_bundle_v3, "BUNDLE_FILE_MISSING", b2)

        b3 = self.copy_bundle("b3")
        def add_extra(m):
            ent = copy.deepcopy(m["files"]["pretrain_train_bin"])
            ent["role"] = "extra_role"
            m["files"]["extra_role"] = ent
        self.mutate_manifest(b3, add_extra)
        self.assert_bundle_error(verify_bundle_v3, "BUNDLE_FILE_INVALID", b3)

        b4 = self.copy_bundle("b4")
        self.mutate_manifest(b4, lambda m: m.update({"dataset_sha256": "f" * 64}))
        self.assert_bundle_error(verify_bundle_v3, "DATASET_SHA_MISMATCH", b4)

        b5 = self.copy_bundle("b5")
        self.mutate_manifest(b5, lambda m: m.update({"manifest_id": "0" * 64}))
        self.assert_bundle_error(verify_bundle_v3, "MANIFEST_ID_MISMATCH", b5)

        b6 = self.copy_bundle("b6")
        self.mutate_manifest(b6, lambda m: m.update({"seq_len": 128}))
        self.assert_bundle_error(verify_bundle_v3, "SEQ_LEN_MISMATCH", b6)

        b7 = self.copy_bundle("b7")
        self.mutate_manifest(b7, lambda m: m.update({"overflow_policy": "truncate"}))
        self.assert_bundle_error(verify_bundle_v3, "OVERFLOW_POLICY_NOT_APPROVED", b7)

        b8 = self.copy_bundle("b8")
        self.mutate_manifest(b8, lambda m: m["tokenizer"].update({"vocab_size": 1000}))
        self.assert_bundle_error(verify_bundle_v3, "BUNDLE_TOKENIZER_MISMATCH", b8)

        b9 = self.copy_bundle("b9")
        self.mutate_manifest(b9, lambda m: m["notice"].update({"bytes": 1}))
        self.assert_bundle_error(verify_bundle_v3, "NOTICE_MISMATCH", b9)

        b10 = self.copy_bundle("b10")
        self.mutate_manifest(b10, lambda m: m["split_manifest"].update({"sha256": "1" * 64}))
        self.assert_bundle_error(verify_bundle_v3, "SPLIT_MANIFEST_SHA_MISMATCH", b10)

        b11 = self.copy_bundle("b11")
        self.mutate_manifest(b11, lambda m: m.update({"split_manifest": {"path": "../escape.json", "sha256": m["split_manifest_sha256"]}}))
        self.assert_bundle_error(verify_bundle_v3, "PATH_ESCAPE", b11)

    def test_tamper_quarantine_sources_and_external_registry(self):
        b1 = self.copy_bundle("b1")
        self.mutate_manifest(b1, lambda m: m["quarantine_guard"].update({"hits": ["x"]}))
        self.assert_bundle_error(verify_bundle_v3, "QUARANTINE_HITS", b1)

        b2 = self.copy_bundle("b2")
        self.mutate_manifest(b2, lambda m: m["quarantine_guard"].update({"allowlist": ["docs-mdn-en"]}))
        self.assert_bundle_error(verify_bundle_v3, "QUARANTINE_GUARD_INVALID", b2)

        b3 = self.copy_bundle("b3")
        self.mutate_manifest(b3, lambda m: m["sources"][0].update({"license_status": "CANDIDATE"}))
        self.assert_bundle_error(verify_bundle_v3, "SOURCE_STATUS_INVALID", b3)

        b4 = self.copy_bundle("b4")
        self.mutate_manifest(b4, lambda m: m["sources"][0].update({"license_id": "WRONG"}))
        self.assert_bundle_error(verify_bundle_v3, "SOURCES_INVALID", b4)

        # External repo registry drift detected by check_bundle_v3 and verify.
        proj = self.copy_project()
        reg = proj / "techcore_unified_dataset" / "source_registry.json"
        reg.write_text(reg.read_text(encoding="utf-8") + " ", encoding="utf-8")
        self.assert_bundle_error(
            check_bundle_v3, "REGISTRY_SHA_MISMATCH",
            proj, split="data/splits/v3", bundle="bundle_ok",
        )
        self.assert_bundle_error(
            verify_bundle_v3, "REGISTRY_SHA_MISMATCH",
            self.bundle, registry_path=reg,
        )
        uni = proj / "techcore_unified_dataset" / "manifest.json"
        uni.write_text(uni.read_text(encoding="utf-8") + " ", encoding="utf-8")
        self.assert_bundle_error(verify_bundle_v3, "UNIFIED_SHA_MISMATCH",
                                 self.bundle, unified_manifest_path=uni)

        # Tampered external split manifest passed explicitly.
        sp = proj / SPLIT_MANIFEST_DEFAULT
        sp.write_text(sp.read_text(encoding="utf-8") + " ", encoding="utf-8")
        self.assert_bundle_error(verify_bundle_v3, "SPLIT_MANIFEST_SHA_MISMATCH",
                                 self.bundle, split_dir=sp)


class TestLaunchConfig(_V3BundleBase):
    def test_template_is_rejected(self):
        tpl = PROJECT_ROOT / "kaggle_bundle_v3" / "launch_config_v3.template.json"
        with self.assertRaises(BundleError) as cm:
            load_launch_config(tpl)
        self.assertEqual(cm.exception.code, "LAUNCH_APPROVAL_REF_MISSING")
        raw = json.loads(tpl.read_text(encoding="utf-8"))
        self.assertEqual(raw["schema"], "techcore.launch.v3/1")
        self.assertEqual(raw["approval_ref"], "OWNER_APPROVAL_REQUIRED")
        self.assertEqual(raw["seq_len"], "TBD")
        self.assert_bundle_error(validate_launch_config, "LAUNCH_APPROVAL_REF_MISSING", raw)
        # Also verify the bundled template exists and fails identically.
        with self.assertRaises(BundleError) as cm2:
            load_launch_config(self.bundle / "launch_config_v3.template.json")
        self.assertEqual(cm2.exception.code, "LAUNCH_APPROVAL_REF_MISSING")

    def test_valid_config_and_placeholder_rejections(self):
        cfg = valid_launch_config()
        norm = validate_launch_config(cfg)
        self.assertEqual(norm["approval_ref"], "OWNER-APPROVAL-TEST-ONLY")
        self.assertEqual(norm["seq_len"], 64)
        self.assertEqual(norm["sft"]["batch_size"], 1)
        self.assertIs(norm["pretrain"]["grad_checkpoint"], False)

        for bad_ref in ("", "  ", None, "TBD", "OWNER_APPROVAL_REQUIRED", "<owner>"):
            c = valid_launch_config(approval_ref=bad_ref)
            self.assert_bundle_error(validate_launch_config, "LAUNCH_APPROVAL_REF_MISSING", c)

        # Top-level schema/field errors.
        self.assert_bundle_error(validate_launch_config, "LAUNCH_SCHEMA_MISMATCH",
                                 valid_launch_config(schema="techcore.launch.v2/1"))
        c = valid_launch_config(); c["extra"] = 1
        self.assert_bundle_error(validate_launch_config, "LAUNCH_FIELD_UNKNOWN", c)
        c = valid_launch_config(); c.pop("pretrain")
        self.assert_bundle_error(validate_launch_config, "LAUNCH_FIELD_MISSING", c)
        self.assert_bundle_error(validate_launch_config, "LAUNCH_CONFIG_INVALID", [])
        self.assert_bundle_error(validate_launch_config, "FIELD_INVALID", valid_launch_config(seq_len="TBD"))
        self.assert_bundle_error(validate_launch_config, "FIELD_INVALID", valid_launch_config(seq_len=7))
        self.assert_bundle_error(validate_launch_config, "FIELD_INVALID", valid_launch_config(seq_len=True))

        # Every mode field rejects null/TBD placeholders.
        for mode in ("pretrain", "sft"):
            for field in LAUNCH_FIELDS:
                for ph in ("TBD", "", None, "OWNER_APPROVAL_REQUIRED"):
                    c = valid_launch_config()
                    c[mode][field] = ph
                    with self.subTest(mode=mode, field=field, ph=ph):
                        self.assert_bundle_error(validate_launch_config, "LAUNCH_PLACEHOLDER", c)
            c = valid_launch_config(); c[mode]["unknown"] = 1
            self.assert_bundle_error(validate_launch_config, "LAUNCH_FIELD_UNKNOWN", c)
            c = valid_launch_config(); c[mode].pop("lr")
            self.assert_bundle_error(validate_launch_config, "LAUNCH_FIELD_MISSING", c)

            # Invalid numeric / bool types.
            for field, val in (
                ("batch_size", 0), ("batch_size", True), ("grad_accum", 0),
                ("max_steps", 0), ("lr", 0), ("lr", -1.0), ("lr", float("nan")),
                ("min_lr_ratio", -0.1), ("min_lr_ratio", 1.1),
                ("weight_decay", -0.1), ("warmup", -1), ("grad_checkpoint", "yes"),
                ("save_every", -1), ("eval_every", -1), ("seed", -1),
                ("seed", 2 ** 32), ("seed", True),
            ):
                c = valid_launch_config()
                c[mode][field] = val
                with self.subTest(mode=mode, field=field, val=val):
                    self.assert_bundle_error(validate_launch_config, "FIELD_INVALID", c)

    def test_load_launch_config_file_errors_and_valid_file(self):
        good = self.tmp / "launch.json"
        write_json(good, valid_launch_config())
        loaded = load_launch_config(good)
        self.assertEqual(loaded["seq_len"], 64)
        self.assert_bundle_error(load_launch_config, "LAUNCH_CONFIG_MISSING", self.tmp / "absent.json")
        bad = self.tmp / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        self.assert_bundle_error(load_launch_config, "LAUNCH_CONFIG_INVALID", bad)
        arr = self.tmp / "arr.json"
        arr.write_text("[]", encoding="utf-8")
        self.assert_bundle_error(load_launch_config, "LAUNCH_CONFIG_INVALID", arr)

    def test_validate_launch_for_bundle_and_sft_epoch_coverage(self):
        m = self.bundle_manifest
        cfg = valid_launch_config()
        p = validate_launch_for_bundle(cfg, m, "pretrain", world_size=1)
        self.assertEqual(p["mode"], "pretrain")
        self.assertEqual(p["seq_len"], 64)
        self.assertNotIn("planned_windows", p)
        s = validate_launch_for_bundle(cfg, m, "sft", world_size=1)
        self.assertEqual(s["sft_windows_train"], 1)
        self.assertEqual(s["planned_windows"], 1)
        s2 = validate_launch_for_bundle(cfg, m, "sft", world_size=2)
        self.assertEqual(s2["planned_windows"], 2)

        self.assert_bundle_error(validate_launch_for_bundle, "LAUNCH_MODE_INVALID", cfg, m, "eval")
        self.assert_bundle_error(validate_launch_for_bundle, "LAUNCH_SEQ_LEN_MISMATCH",
                                 valid_launch_config(seq_len=128), m, "pretrain")
        self.assert_bundle_error(validate_launch_for_bundle, "WORLD_SIZE_INVALID",
                                 cfg, m, "sft", world_size=0)

        # Manifest with 5 train windows: 1 planned window is insufficient.
        m5 = copy.deepcopy(m)
        m5["files"]["sft_train_tokens_bin"]["windows"] = 5
        self.assert_bundle_error(validate_launch_for_bundle, "SFT_STEPS_BELOW_ONE_EPOCH",
                                 cfg, m5, "sft", world_size=1)
        ok5 = valid_launch_config(sft={
            "batch_size": 5, "grad_accum": 1, "max_steps": 1,
        })
        r5 = validate_launch_for_bundle(ok5, m5, "sft", world_size=1)
        self.assertEqual(r5["planned_windows"], 5)
        okw = valid_launch_config(sft={"batch_size": 1, "grad_accum": 1, "max_steps": 1})
        rw = validate_launch_for_bundle(okw, m5, "sft", world_size=5)
        self.assertEqual(rw["planned_windows"], 5)

        m_bad = copy.deepcopy(m)
        del m_bad["files"]["sft_train_tokens_bin"]["windows"]
        self.assert_bundle_error(validate_launch_for_bundle, "BUNDLE_MANIFEST_INVALID",
                                 cfg, m_bad, "sft")


class TestLaunchers(_V3BundleBase):
    def _load_launchers(self, bundle=None):
        if bundle is None:
            base = PROJECT_ROOT / "kaggle_bundle_v3"
        else:
            base = Path(bundle)
        mods = {
            "pretrain": load_module(f"_v3_launch_pre_{abs(hash(str(base)))}", base / "run_pretrain.py"),
            "sft": load_module(f"_v3_launch_sft_{abs(hash(str(base)))}", base / "run_sft.py"),
        }
        return mods["pretrain"], mods["sft"]

    def test_find_impl_root_project_and_bundle(self):
        pre, sft = self._load_launchers()
        self.assertEqual(pre.IMPL_ROOT, PROJECT_ROOT.resolve())
        self.assertEqual(sft.IMPL_ROOT, PROJECT_ROOT.resolve())
        self.assertEqual(pre.TRAINER, PROJECT_ROOT.resolve() / TRAINER_REL_PATH)
        self.assertEqual(sft.TRAINER, PROJECT_ROOT.resolve() / TRAINER_REL_PATH)

        relocated = self.tmp / "elsewhere" / "bundle_l"
        relocated.parent.mkdir(parents=True)
        shutil.copytree(self.bundle, relocated)
        pre2, sft2 = self._load_launchers(relocated)
        self.assertEqual(pre2.IMPL_ROOT, relocated.resolve())
        self.assertEqual(sft2.IMPL_ROOT, relocated.resolve())
        self.assertEqual(pre2.TRAINER, relocated.resolve() / TRAINER_REL_PATH)
        self.assertEqual(sft2.TRAINER, relocated.resolve() / TRAINER_REL_PATH)

    def test_pretrain_build_command(self):
        pre, _sft = self._load_launchers()
        cfg = valid_launch_config()
        out = str(self.tmp / "pre_out")
        cmd, plan = pre.build_command(str(self.bundle), self.bundle_manifest, cfg, out,
                                      resume=False, world_size=1)
        self.assertEqual(plan["mode"], "pretrain")
        self.assertEqual(cmd[0], sys.executable)
        self.assertEqual(cmd[1], str(pre.TRAINER))
        self.assertIn("--mode", cmd); self.assertEqual(cmd[cmd.index("--mode") + 1], "pretrain")
        self.assertEqual(cmd[cmd.index("--config") + 1], "50m")
        self.assertEqual(cmd[cmd.index("--seq-len") + 1], "64")
        self.assertEqual(cmd[cmd.index("--batch-size") + 1], "1")
        self.assertEqual(cmd[cmd.index("--grad-accum") + 1], "1")
        self.assertEqual(cmd[cmd.index("--max-steps") + 1], "1")
        self.assertEqual(cmd[cmd.index("--v3-manifest") + 1],
                         str(Path(self.bundle) / "data/splits/v3/manifest.json"))
        self.assertEqual(cmd[cmd.index("--v3-root") + 1], str(self.bundle))
        self.assertEqual(cmd[cmd.index("--out") + 1], out)
        self.assertNotIn("--resume", cmd)
        for legacy in ("--train-bin", "--sft-tokens-bin", "--sft-mask-bin", "--data-dir", "--init-from"):
            self.assertNotIn(legacy, cmd)
        self.assertNotIn("--grad-checkpoint", cmd)

        cmd2, _ = pre.build_command(str(self.bundle), self.bundle_manifest, cfg, out,
                                    resume=True, world_size=1)
        self.assertEqual(cmd2[cmd2.index("--resume") + 1], out)

        cfg_gc = valid_launch_config(pretrain={"grad_checkpoint": True})
        cmd3, _ = pre.build_command(str(self.bundle), self.bundle_manifest, cfg_gc, out,
                                    resume=False, world_size=1)
        self.assertIn("--grad-checkpoint", cmd3)

    def test_sft_build_command_and_resume(self):
        _pre, sft = self._load_launchers()
        cfg = valid_launch_config()
        init_from = str(self.tmp / "pretrain_out")
        out = str(self.tmp / "sft_out")
        cmd, plan = sft.build_command(str(self.bundle), self.bundle_manifest, cfg, out,
                                      init_from, resume=False, world_size=1)
        self.assertEqual(plan["planned_windows"], 1)
        self.assertEqual(plan["sft_windows_train"], 1)
        self.assertEqual(cmd[cmd.index("--mode") + 1], "sft")
        self.assertEqual(cmd[cmd.index("--init-from") + 1], init_from)
        self.assertNotIn("--resume", cmd)
        self.assertEqual(cmd[cmd.index("--v3-manifest") + 1],
                         str(Path(self.bundle) / "data/splits/v3/manifest.json"))
        self.assertEqual(cmd[cmd.index("--v3-root") + 1], str(self.bundle))
        self.assertEqual(cmd[cmd.index("--out") + 1], out)
        for legacy in ("--train-bin", "--sft-tokens-bin", "--sft-mask-bin", "--data-dir"):
            self.assertNotIn(legacy, cmd)

        cmd_r, _ = sft.build_command(str(self.bundle), self.bundle_manifest, cfg, out,
                                     init_from, resume=True, world_size=1)
        self.assertEqual(cmd_r[cmd_r.index("--resume") + 1], out)
        self.assertNotIn("--init-from", cmd_r)

        # Coverage guard applies to SFT build too.
        cfg_short = valid_launch_config(sft={"max_steps": 1, "batch_size": 1, "grad_accum": 1})
        m5 = copy.deepcopy(self.bundle_manifest)
        m5["files"]["sft_train_tokens_bin"]["windows"] = 5
        self.assert_bundle_error(sft.build_command, "SFT_STEPS_BELOW_ONE_EPOCH",
                                 str(self.bundle), m5, cfg_short, out, init_from, resume=False)
        # Seq-len mismatch rejected for both.
        self.assert_bundle_error(sft.build_command, "LAUNCH_SEQ_LEN_MISMATCH",
                                 str(self.bundle), self.bundle_manifest,
                                 valid_launch_config(seq_len=128), out, init_from, resume=False)

    def test_pretrain_main_fresh_resume_archive_and_fail_closed(self):
        pre, _sft = self._load_launchers()
        cfg_path = self.tmp / "launch.json"
        write_json(cfg_path, valid_launch_config())
        out = self.tmp / "runs" / "pre"

        # 1) fresh run -> subprocess called, no --resume.
        calls = []
        install_fake_subprocess(pre, calls)
        code, text = run_main(pre, [
            "run_pretrain.py", "--data-dir", str(self.bundle),
            "--launch-config", str(cfg_path), "--out", str(out),
        ])
        self.assertEqual(code, 0, text)
        self.assertEqual(len(calls), 1)
        self.assertNotIn("--resume", calls[0])
        self.assertIn("approval_ref=OWNER-APPROVAL-TEST-ONLY", text)
        self.assertTrue(out.is_dir())

        # 2) existing checkpoint -> --resume out.
        (out / "checkpoint.pt").write_bytes(b"dummy")
        calls.clear()
        code, text = run_main(pre, [
            "run_pretrain.py", "--data-dir", str(self.bundle),
            "--launch-config", str(cfg_path), "--out", str(out),
        ])
        self.assertEqual(code, 0, text)
        self.assertEqual(calls[0][calls[0].index("--resume") + 1], str(out))
        self.assertIn("resuming", text)

        # 3) --fresh archives old artifacts and does not resume.
        (out / "model.safetensors").write_bytes(b"weights")
        calls.clear()
        code, text = run_main(pre, [
            "run_pretrain.py", "--data-dir", str(self.bundle),
            "--launch-config", str(cfg_path), "--out", str(out), "--fresh",
        ])
        self.assertEqual(code, 0, text)
        self.assertNotIn("--resume", calls[0])
        archives = list((out / "archive").glob("fresh_pretrain_*"))
        self.assertEqual(len(archives), 1)
        self.assertTrue((archives[0] / "checkpoint.pt").is_file())
        self.assertTrue((archives[0] / "model.safetensors").is_file())
        self.assertFalse((out / "checkpoint.pt").exists())

        # 4) template config fails closed before creating out dir.
        out_bad = self.tmp / "runs" / "should_not_exist"
        calls.clear()
        code, text = run_main(pre, [
            "run_pretrain.py", "--data-dir", str(self.bundle),
            "--launch-config", str(self.bundle / "launch_config_v3.template.json"),
            "--out", str(out_bad),
        ])
        self.assertNotEqual(code, None)
        self.assertNotEqual(code, 0)
        self.assertEqual(calls, [])
        self.assertFalse(out_bad.exists())

        # 5) tampered bundle fails closed before creating out dir.
        bad_bundle = self.copy_bundle("bad_bundle")
        (bad_bundle / TRAINER_REL_PATH).write_bytes(
            (bad_bundle / TRAINER_REL_PATH).read_bytes() + b"\n# tamper\n"
        )
        code, text = run_main(pre, [
            "run_pretrain.py", "--data-dir", str(bad_bundle),
            "--launch-config", str(cfg_path), "--out", str(out_bad),
        ])
        self.assertNotEqual(code, 0)
        self.assertEqual(calls, [])
        self.assertFalse(out_bad.exists())
        self.assertIn("TRAINER_FINGERPRINT_MISMATCH", text)

    def test_sft_main_init_resume_fresh_and_out_guard(self):
        _pre, sft = self._load_launchers()
        cfg_path = self.tmp / "launch.json"
        write_json(cfg_path, valid_launch_config())
        pre_dir = self.tmp / "runs" / "pre"
        pre_dir.mkdir(parents=True)
        (pre_dir / "model.safetensors").write_bytes(b"weights")
        out = self.tmp / "runs" / "sft"

        # 1) normal init requires pretrain model.safetensors and passes --init-from.
        calls = []
        install_fake_subprocess(sft, calls)
        code, text = run_main(sft, [
            "run_sft.py", "--data-dir", str(self.bundle),
            "--launch-config", str(cfg_path), "--init-from", str(pre_dir),
            "--out", str(out),
        ])
        self.assertEqual(code, 0, text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][calls[0].index("--init-from") + 1], str(pre_dir))
        self.assertNotIn("--resume", calls[0])
        self.assertIn("sft_windows_train=1 scheduled=1", text)

        # 2) resume SFT from existing checkpoint without pretrain weights.
        (out / "checkpoint.pt").write_bytes(b"dummy")
        calls.clear()
        code, text = run_main(sft, [
            "run_sft.py", "--data-dir", str(self.bundle),
            "--launch-config", str(cfg_path), "--init-from", str(self.tmp / "missing_pre"),
            "--out", str(out),
        ])
        self.assertEqual(code, 0, text)
        self.assertEqual(calls[0][calls[0].index("--resume") + 1], str(out))
        self.assertNotIn("--init-from", calls[0])
        self.assertIn("resuming SFT run", text)

        # 3) --fresh archives old artifacts and re-initializes from pretrain weights.
        (out / "model.safetensors").write_bytes(b"old")
        calls.clear()
        code, text = run_main(sft, [
            "run_sft.py", "--data-dir", str(self.bundle),
            "--launch-config", str(cfg_path), "--init-from", str(pre_dir),
            "--out", str(out), "--fresh",
        ])
        self.assertEqual(code, 0, text)
        self.assertNotIn("--resume", calls[0])
        self.assertEqual(calls[0][calls[0].index("--init-from") + 1], str(pre_dir))
        archives = list((out / "archive").glob("fresh_sft_*"))
        self.assertEqual(len(archives), 1)
        self.assertTrue((archives[0] / "checkpoint.pt").is_file())
        self.assertTrue((archives[0] / "model.safetensors").is_file())

        # 4) out == pretrain dir refused (both literal dir and safetensors parent).
        calls.clear()
        code, text = run_main(sft, [
            "run_sft.py", "--data-dir", str(self.bundle),
            "--launch-config", str(cfg_path), "--init-from", str(pre_dir),
            "--out", str(pre_dir),
        ])
        self.assertNotEqual(code, 0)
        self.assertEqual(calls, [])
        self.assertIn("refusing to write SFT outputs into the pretrain directory", text)
        code, text = run_main(sft, [
            "run_sft.py", "--data-dir", str(self.bundle),
            "--launch-config", str(cfg_path),
            "--init-from", str(pre_dir / "model.safetensors"),
            "--out", str(pre_dir),
        ])
        self.assertNotEqual(code, 0)
        self.assertEqual(calls, [])

        # 5) missing pretrain weights fails before creating out.
        out_no = self.tmp / "runs" / "sft_missing_init"
        empty_pre = self.tmp / "runs" / "empty_pre"
        empty_pre.mkdir(parents=True)
        code, text = run_main(sft, [
            "run_sft.py", "--data-dir", str(self.bundle),
            "--launch-config", str(cfg_path), "--init-from", str(empty_pre),
            "--out", str(out_no),
        ])
        self.assertNotEqual(code, 0)
        self.assertEqual(calls, [])
        self.assertIn("pretrain model.safetensors not found", text)
        self.assertFalse(out_no.exists())

        # 6) template config fails before creating out.
        code, text = run_main(sft, [
            "run_sft.py", "--data-dir", str(self.bundle),
            "--launch-config", str(self.bundle / "launch_config_v3.template.json"),
            "--init-from", str(pre_dir), "--out", str(out_no),
        ])
        self.assertNotEqual(code, 0)
        self.assertEqual(calls, [])
        self.assertFalse(out_no.exists())

    def test_relocated_bundle_launcher_cli_fails_closed_on_template(self):
        relocated = self.tmp / "relocated" / "bundle"
        relocated.parent.mkdir(parents=True)
        shutil.copytree(self.bundle, relocated)
        out = self.tmp / "cli_out"
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        p = subprocess.run(
            [sys.executable, str(relocated / "run_pretrain.py"),
             "--data-dir", str(relocated),
             "--launch-config", str(relocated / "launch_config_v3.template.json"),
             "--out", str(out)],
            cwd=str(self.tmp), capture_output=True, encoding="utf-8", errors="replace",
            timeout=120, env=env,
        )
        combined = (p.stdout or "") + (p.stderr or "")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("LAUNCH_APPROVAL_REF_MISSING", combined)
        self.assertFalse(out.exists())
        self.assertEqual(tree_hashes(relocated), tree_hashes(self.bundle))


class TestBundleTrainerIntegration(_V3BundleBase):
    def test_relocated_bundle_trainer_sft_cpu_smoke_and_resume(self):
        relocated = self.tmp / "relocated" / "bundle"
        relocated.parent.mkdir(parents=True)
        shutil.copytree(self.bundle, relocated)
        before = tree_hashes(relocated)
        out = self.tmp / "sft_out"
        base_cmd = [
            sys.executable, str(relocated / "trainer" / "train.py"),
            "--mode", "sft", "--config", "micro", "--seq-len", "64",
            "--batch-size", "1", "--grad-accum", "1", "--max-steps", "1",
            "--save-every", "0", "--eval-every", "0", "--lr", "1e-4", "--warmup", "1",
            "--out", str(out),
            "--v3-manifest", str(relocated / "data/splits/v3/manifest.json"),
            "--v3-root", str(relocated),
            "--device", "cpu", "--threads", "1",
        ]
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        p1 = subprocess.run(base_cmd, capture_output=True, encoding="utf-8",
                            errors="replace", timeout=240, env=env)
        self.assertEqual(p1.returncode, 0, (p1.stdout or "") + (p1.stderr or ""))
        ckpt = out / "checkpoint.pt"
        self.assertTrue(ckpt.is_file())
        self.assertTrue((out / "model.safetensors").is_file())
        self.assertTrue((out / "config.json").is_file())
        self.assertEqual(tree_hashes(relocated), before, "trainer must not modify bundle")

        # Resume from the same SFT checkpoint with identical args.
        p2 = subprocess.run(base_cmd + ["--resume", str(out)], capture_output=True,
                            encoding="utf-8", errors="replace", timeout=240, env=env)
        self.assertEqual(p2.returncode, 0, (p2.stdout or "") + (p2.stderr or ""))
        self.assertIn("resume", ((p2.stdout or "") + (p2.stderr or "")).lower())
        self.assertTrue(ckpt.is_file())
        self.assertEqual(tree_hashes(relocated), before)


if __name__ == "__main__":
    unittest.main()
