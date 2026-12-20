"""Use real Git histories to protect local and CI changed-test selection."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import radiance


class ChangedFilesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="radiance-cli-")
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.git("init", "-b", "main")
        self.git("config", "user.name", "Radiance test")
        self.git("config", "user.email", "radiance-test@example.invalid")
        self.git("config", "commit.gpgsign", "false")
        self.git("config", "core.hooksPath", str(self.repo / "no-hooks"))
        self.write("tracked.py", "baseline\n")
        self.write(".gitignore", "ignored/\n")
        self.commit()
        self.base = self.git("rev-parse", "HEAD").strip()
        self.git("update-ref", "refs/remotes/origin/main", self.base)
        self.repo_patch = patch.object(radiance, "REPO", self.repo)
        self.repo_patch.start()
        self.addCleanup(self.repo_patch.stop)

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.repo), *args], text=True, stderr=subprocess.STDOUT
        )

    def write(self, name, text):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-m", "test fixture")

    def test_clean_checkout(self):
        self.assertEqual(radiance.changed_files(None), [])

    def test_unstaged_and_staged_changes_are_deduplicated(self):
        self.write("tracked.py", "staged\n")
        self.git("add", "tracked.py")
        self.assertEqual(radiance.changed_files(None), ["tracked.py"])
        self.write("tracked.py", "unstaged\n")
        self.assertEqual(radiance.changed_files(None), ["tracked.py"])
        self.git("reset", "--", "tracked.py")
        self.assertEqual(radiance.changed_files(None), ["tracked.py"])

    def test_new_files_are_selected_without_git_add_but_ignored_files_are_not(self):
        self.write("new regression.py", "new\n")
        self.write("ignored/private.py", "ignored\n")
        self.assertEqual(radiance.changed_files(None), ["new regression.py"])
        self.git("add", "-N", "new regression.py")
        self.assertEqual(radiance.changed_files(None), ["new regression.py"])

    def test_explicit_base_includes_committed_staged_and_untracked_changes(self):
        self.write("committed.py", "committed\n")
        self.commit()
        self.write("tracked.py", "staged\n")
        self.git("add", "tracked.py")
        self.write("untracked.py", "untracked\n")
        expected = ["committed.py", "tracked.py", "untracked.py"]
        self.assertEqual(radiance.changed_files(self.base), expected)
        self.assertEqual(radiance.changed_files(None), expected)

    def test_rename_preserves_both_source_and_destination_areas(self):
        self.git("mv", "tracked.py", "renamed.py")
        self.assertEqual(radiance.changed_files(None), ["renamed.py", "tracked.py"])
        self.commit()
        self.assertEqual(radiance.changed_files(self.base), ["renamed.py", "tracked.py"])

    def test_deleted_file_is_selected(self):
        (self.repo / "tracked.py").unlink()
        self.assertEqual(radiance.changed_files(None), ["tracked.py"])

    def test_without_remote_base_falls_back_to_last_commit_and_local_edits(self):
        self.git("update-ref", "-d", "refs/remotes/origin/main")
        self.write("committed.py", "committed\n")
        self.commit()
        self.write("local.py", "local\n")
        self.assertEqual(radiance.changed_files(None), ["committed.py", "local.py"])

    def test_invalid_base_fails_instead_of_silently_running_baseline(self):
        with self.assertRaises(SystemExit):
            radiance.changed_files("missing-ref")

    def test_qwen4_resume_requires_independent_schedule_receipt(self):
        registry = radiance.load()
        plan = radiance.select_profile(registry, "qwen4")
        ids = [entry["id"] for entry in plan]
        step = ids.index("gdn-prefix-resume-scheduled-steps")
        self.assertEqual(step, ids.index("gdn-prefix-resume-live") + 1)
        self.assertFalse(plan[step]["automatic"])
        self.assertIn("gdn-prefix-resume.json", plan[step]["command"])
        self.assertIn("gdn-iterations.log", plan[step]["command"])

    def test_dense_qkvz_sources_select_registered_capture_gate(self):
        registry = radiance.load()
        for name in ("assess_dense_run_disposition", "replay_dense_qkvz_frames",
                     "dense_qkvz_engine_admission", "test_dense_qkvz_frame"):
            with self.subTest(name=name):
                path = f"benchmarks/results/20261208-ie-026/{name}.py"
                areas = radiance.areas_for_files(registry, [path])
                self.assertEqual(areas, {"qwen4", "conformance"})
                selected = {test["id"] for area in areas for test in radiance.select_area(registry, area)}
                self.assertIn("qwen4-dense-qkvz-capture-cpu", selected)

    def test_dense_mlp_changes_select_registered_live_gate(self):
        registry = radiance.load()
        for source in ("stage_dense_layer2_mlp_live", "assess_dense_mlp_live"):
            with self.subTest(source=source):
                path = f"benchmarks/results/20261208-ie-026/{source}.py"
                areas = radiance.areas_for_files(registry, [path])
                self.assertEqual(areas, {"qwen4", "conformance"})
        self.assertIn("qwen4-dense-layer2-mlp-cpu", registry["profiles"]["pr"])

    def test_qwen38_position15_changes_select_trace_gate(self):
        registry = radiance.load()
        for source in ("assess_qwen38_position15", "stage_qwen38_position15",
                       "check_qwen38_position15_wire", "prepare_qwen38_position15_window",
                       "prepare_qwen38_all_layer_window", "assess_qwen38_all_layer_window",
                       "assess_qwen38_all_off", "assess_qwen38_first_on",
                       "assess_qwen38_pos15_raw", "stage_qwen38_pos15_target",
                       "replay_qwen38_conv_native", "assess_qwen38_pos15_joint",
                       "replay_qwen38_pos15_packet", "stage_qwen38_layer1_probe",
                       "replay_qwen38_family_conv", "qwen38_family_conv_capture"):
            with self.subTest(source=source):
                path = f"benchmarks/results/20261208-ie-026/{source}.py"
                self.assertEqual(radiance.areas_for_files(registry, [path]), {"conformance"})
        selected = {test["id"] for test in radiance.select_area(registry, "conformance")}
        self.assertIn("qwen38-attention-trace-cpu", selected)

    def test_local_runtime_file_selects_its_area(self):
        self.write("radiance_kv_offload.py", "local change\n")
        areas = radiance.areas_for_files(radiance.load(), radiance.changed_files(None))
        self.assertIn("kv-offload", areas)


if __name__ == "__main__":
    unittest.main()
