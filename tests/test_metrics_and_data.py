"""Unit tests for CrossFusion-ReGAP metrics, hunk parsing, splitting, and notebook validity."""

import ast
import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from crossfusion_regap.data_utils import (  # noqa: E402
    build_failure_text,
    classify_cpp_edit,
    extract_hunks_from_codes,
    split_by_cve_project,
)
from crossfusion_regap.metrics import (  # noqa: E402
    apply_patch,
    char_f1,
    compute_ppo_reward,
    cpp_syntax_ok,
    exact_match,
    fix_region_match,
    normalize_ws,
    patch_token_f1,
)


class TestMetrics(unittest.TestCase):
    def test_exact_and_whitespace_match(self):
        self.assertEqual(exact_match("if (x > 0) return;", "  if (x > 0) return; "), 1)
        self.assertEqual(exact_match("if (x > 0)", "if (x>0)"), 0)
        self.assertEqual(normalize_ws("if  (a)\n  return  1;"), "if (a) return 1;")

    def test_char_and_token_f1(self):
        self.assertAlmostEqual(char_f1("int a = 1;", "int a=1;"), 1.0)
        self.assertEqual(char_f1("", "abc"), 0.0)
        self.assertAlmostEqual(patch_token_f1("if (len > max_len) return -1;", "if (len > max_len) return -1;"), 1.0)
        self.assertGreater(patch_token_f1("if (len >= max_len) return -1;", "if (len > max_len) return -1;"), 0.7)

    def test_cpp_syntax_ok(self):
        self.assertTrue(cpp_syntax_ok("if (a[i] != '\\0') { return i; }"))
        self.assertTrue(cpp_syntax_ok("<DELETE>"))
        self.assertFalse(cpp_syntax_ok(""))
        self.assertFalse(cpp_syntax_ok("if (a > 0 { return; }"))

    def test_ppo_reward_tiers(self):
        src = "if (len > cap) memcpy(dst, src, len);"
        ref = "if (len > cap || dst == NULL) return -1;"
        self.assertEqual(compute_ppo_reward(src, ref, ref), 3.0)
        self.assertEqual(compute_ppo_reward(src, "if (len > cap || dst == NULL)\n  return -1;", ref), 2.5)
        self.assertEqual(compute_ppo_reward(src, "if (len > cap {", ref), -1.5)
        self.assertEqual(compute_ppo_reward(src, src, ref, hunk=src), -1.0)
        partial = compute_ppo_reward(src, "if (len > cap) return -1;", ref)
        self.assertGreater(partial, 0.0)
        self.assertLessEqual(partial, 0.25)

    def test_apply_patch(self):
        ctx = "int f(int x) {\n  if (x < 0) return 0;\n  return x;\n}"
        hunk = "if (x < 0) return 0;"
        patched = apply_patch(ctx, hunk, "if (x <= 0) return -1;")
        self.assertIn("if (x <= 0) return -1;", patched)
        self.assertEqual(fix_region_match(hunk, "if (x <= 0) return -1;", "if (x <= 0) return -1;"), 1)


class TestDataUtils(unittest.TestCase):
    def test_extract_hunks_and_edit_class(self):
        v_code = "void f(char *p) {\n  strcpy(p, src);\n}"
        f_code = "void f(char *p) {\n  if (!p) return;\n  strncpy(p, src, 16);\n}"
        b_hunk, f_hunk = extract_hunks_from_codes(v_code, f_code)
        self.assertEqual(b_hunk, "strcpy(p, src);")
        self.assertIn("strncpy(p, src, 16);", f_hunk)
        self.assertEqual(classify_cpp_edit("a = 1;", "a = 2;"), 0)
        self.assertEqual(classify_cpp_edit("", "if (!p) return;"), 2)
        self.assertEqual(classify_cpp_edit("free(p);", ""), 3)

    def test_build_failure_text_and_split(self):
        self.assertEqual(
            build_failure_text(["CWE-415"], "free: fix double-free\nMore details"),
            "[CWE-415] free: fix double-free",
        )
        keys = [f"CVE-2024-{i:04d}_{i}" for i in range(20)]
        split = split_by_cve_project(keys, train_frac=0.8, val_frac=0.1, seed=42)
        self.assertEqual(len(split), 20)
        self.assertEqual(sum(1 for v in split.values() if v == "train"), 16)
        self.assertEqual(sum(1 for v in split.values() if v == "val"), 2)
        self.assertEqual(sum(1 for v in split.values() if v == "test"), 2)


class TestRepoArtifacts(unittest.TestCase):
    def test_models_module_parses(self):
        src = (REPO_ROOT / "src" / "crossfusion_regap" / "models.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        class_names = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
        self.assertEqual(
            class_names,
            {"FusionMixin", "CrossFusionReGAPAPR", "FailureAwareCrossFusionAPR", "PPOActorCriticAPR"},
        )

    def test_notebook_is_valid_json(self):
        nb_path = REPO_ROOT / "notebooks" / "CrossFusion_ReGAP_MegaVul.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(len(nb["cells"]), 125)
        ids = [c.get("id") for c in nb["cells"]]
        self.assertTrue(all(isinstance(cid, str) and len(cid) > 0 for cid in ids))
        self.assertEqual(len(set(ids)), 125)
        self.assertNotIn("widgets", nb.get("metadata", {}))
        self.assertLess(nb_path.stat().st_size, 1_000_000)

    def test_benchmark_json_datasets_and_results(self):
        expected_counts = {
            "megavul_test.json": 1798,
            "bigvul_test.json": 1798,
            "vulrd_test.json": 1706,
            "bugscpp_test.json": 845,
            "defects4j_test.json": 1967,
            "bugsinpy_test.json": 1206,
        }
        for fname, count in expected_counts.items():
            data = json.loads((REPO_ROOT / "datasets" / fname).read_text(encoding="utf-8"))
            self.assertIsInstance(data, list)
            self.assertEqual(len(data), count)
            self.assertIn("context", data[0])
            self.assertIn("buggy", data[0])
            self.assertIn("fixed", data[0])

        cross_res = json.loads(
            (REPO_ROOT / "results" / "benchmark_cross_dataset_results.json").read_text(encoding="utf-8")
        )
        self.assertIn("benchmarks", cross_res)
        self.assertIn("MegaVul (In-Domain)", cross_res["benchmarks"])

        lang_res = json.loads(
            (REPO_ROOT / "results" / "cross_language_defects4j_bugsinpy_results.json").read_text(encoding="utf-8")
        )
        self.assertIn("Defects4J (Java)", lang_res)
        self.assertIn("BugsInPy (Python)", lang_res)


if __name__ == "__main__":
    unittest.main()
