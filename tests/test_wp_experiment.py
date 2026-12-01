import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import train
import wp_data as data
import wp_experiment as experiment


def metrics(end, file=.8, flagged=.1):
    return dict(end_to_end_recall=end, file_recall=file, patched_flag_rate=flagged,
                oracle_function_recall=.8)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.run = root / "study"
        self.data = root / "example.sqlite"
        self.data.write_bytes(b"same data for both trials")
        self.model = root / "base"
        self.model.mkdir()
        self.base = metrics(.25)
        self.pilot = [metrics(.5), metrics(.625)]
        self.confirm = {"baseline": self.base, "trial-1": metrics(.6), "trial-2": metrics(.5)}
        self.trained, self.confirmed, self.scored = [], [], []
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.stack.enter_context(patch.object(experiment, "train", side_effect=self.fake_train))
        self.stack.enter_context(patch.object(experiment, "evaluate_adapter", side_effect=self.fake_confirm))
        self.stack.enter_context(patch.object(experiment, "predict_final", side_effect=self.predict))
        self.stack.enter_context(patch.object(experiment, "score_final_predictions", side_effect=self.score))

    def invoke(self, *extra):
        argv = ["train.py", "--mode", "experiment", "--run-dir", str(self.run),
                "--data", str(self.data), "--model", str(self.model), "--inputs-dir", str(self.model), *extra]
        with patch.object(sys, "argv", argv):
            train.main()

    def fake_train(self, args, *, initial_scores):
        index = len(self.trained)
        self.assertEqual(args.dev_cases, 8)
        self.assertEqual(args.seed, 42)
        self.assertFalse(args.stop_pod_on_complete)
        self.assertEqual(initial_scores, None if index == 0 else self.base)
        self.trained.append(args.lr)
        run = args.run_dir
        run.mkdir()
        best = self.pilot[index]
        train.save_json(run / "manifest.json", {"lr": args.lr, "evaluation": {"top_k": args.top_k}})
        for step in (0, 40):
            adapter = run / f"adapter-{step}"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(f"{index}/{step}".encode())
            (adapter / "adapter_config.json").write_text("{}")
        train.save_json(run / "dev-0.json", self.base)
        train.save_json(run / "best.json", dict(step=40, adapter="adapter-40", scores=best,
                        meets_dev_limits=train.checkpoint_quality(best, self.base, args, .8)[0]))
        train.save_json(run / "COMPLETE", {"steps": 120})
        return run

    def fake_confirm(self, args, directory, adapter, dev_cases):
        self.assertEqual((dev_cases, args.seed), (16, 42))
        key = "baseline" if adapter == "adapter-0" else directory.name
        self.confirmed.append(key)
        return self.confirm[key]

    def predict(self, args):
        self.assertTrue((self.run / "selection.json").exists())
        args.predictions.write_text(json.dumps({"trial": args.run_dir.name}) + "\n")

    def score(self, holdout_dir, predictions, top_k, *, stdout):
        self.assertEqual(top_k, 5)
        self.scored.append(json.loads(predictions.read_text())["trial"])
        print(json.dumps({"macro_location_recall_at_k": .5, "top_k": top_k}), file=stdout)

    def test_ranks_again_at_16_and_scores_the_frozen_winner_once_across_restarts(self):
        self.invoke()
        self.assertEqual(self.trained, [.0001, .00005])
        self.assertEqual(self.confirmed, ["baseline", "trial-1", "trial-2"])
        self.assertEqual(self.scored, ["trial-1"])
        self.assertEqual(json.loads((self.run / "final.json").read_text())["top_k"], 5)
        # A process can exit after scoring, before publishing its completion receipt.
        (self.run / "COMPLETE").unlink()
        self.invoke()
        self.assertEqual((len(self.trained), len(self.confirmed), len(self.scored)), (2, 3, 1))
        with self.assertRaisesRegex(ValueError, "plan"):
            self.invoke("--lr", ".0002")

    def test_equal_joint_recall_and_file_regression_hold_back_the_test_and_stop_the_pod(self):
        self.pilot = [metrics(.25), metrics(.7, file=.75)]
        events = []

        def pod_action(pod_id, *, stop=False):
            if stop:
                self.assertTrue((self.run / "COMPLETE").is_file())
                self.assertFalse((self.run / "final.json").exists())
            events.append(stop)
            return {"id": pod_id, "actions": ["stop"]}

        with patch.dict(os.environ, RUNPOD_POD_ID="pod1", RUNPOD_API_KEY="example"), \
             patch.object(train, "runpod_action", side_effect=pod_action):
            self.invoke("--stop-pod-on-complete")
        self.assertEqual((self.confirmed, self.scored, events), ([], [], [False, True]))
        self.assertEqual(json.loads((self.run / "COMPLETE").read_text())["reason"], "no_dev8_candidate")

    def test_only_improving_trials_advance_and_dev16_has_its_own_control(self):
        self.pilot[0] = self.base
        self.confirm["baseline"] = metrics(.55, flagged=.03)
        self.confirm["trial-2"] = metrics(.65, flagged=.1)
        self.invoke()
        self.assertEqual(self.confirmed, ["baseline", "trial-2"])
        self.assertEqual(self.scored, [])
        self.assertEqual(json.loads((self.run / "COMPLETE").read_text())["reason"], "no_dev16_candidate")

    def test_interrupted_publication_recovers_the_original_score_without_a_second_invocation(self):
        replace = os.replace

        def interrupt(source, dest):
            if Path(dest).name == "final.json":
                raise OSError("interrupted publication")
            return replace(source, dest)

        with patch.object(os, "replace", side_effect=interrupt), self.assertRaisesRegex(OSError, "publication"):
            self.invoke()
        self.assertFalse((self.run / "COMPLETE").exists())
        self.invoke()
        self.assertEqual(self.scored, ["trial-1"])
        self.assertTrue((self.run / "final.json").is_file())

    def test_changed_inference_settings_after_selection_cannot_reach_the_final_set(self):
        with patch.object(experiment, "predict_final", side_effect=OSError("input unavailable")), \
             self.assertRaisesRegex(OSError, "input unavailable"):
            self.invoke()
        train.save_json(self.run / "trial-1" / "manifest.json", {"evaluation": {"top_k": 8}})
        with self.assertRaisesRegex(ValueError, "changed"):
            self.invoke()
        self.assertEqual(self.scored, [])

    def test_official_scorer_reads_only_synthetic_test_keys_and_publishes_its_json(self):
        holdout = self.run.parent / "synthetic-holdout"
        holdout.mkdir()
        shutil.copyfile(data.HOLDOUT_DIR / "holdout.py", holdout / "holdout.py")
        case, path, symbol = "toy", "example.php", "value"
        (holdout / "cases.jsonl").write_text(json.dumps({"case_id": case}) + "\n")
        (holdout / "references.jsonl").write_text(json.dumps({
            "case_id": case, "file_keys": [data.sha("\0".join([case, path]))],
            "location_keys": [data.sha("\0".join([case, path, symbol]))]}) + "\n")
        train.save_json(holdout / "manifest.json", dict(dataset_id="synthetic-test", sha256={
            name: data.file_digest(holdout / name) for name in ("cases.jsonl", "references.jsonl")}))

        def predict(args):
            self.assertTrue((self.run / "selection.json").is_file())
            args.predictions.write_text(json.dumps({
                "case_id": case, "ranked_locations": [{"path": path, "function": symbol}]}) + "\n")

        with patch.object(data, "HOLDOUT_MANIFEST", data.file_digest(holdout / "manifest.json")), \
             patch.object(experiment, "predict_final", side_effect=predict), \
             patch.object(experiment, "score_final_predictions", wraps=train.score_final_predictions) as score:
            self.invoke("--holdout-dir", str(holdout))
            self.invoke("--holdout-dir", str(holdout))
            score.assert_called_once()
        self.assertEqual(json.loads((self.run / "final.json").read_text())["macro_location_recall_at_k"], 1.)
