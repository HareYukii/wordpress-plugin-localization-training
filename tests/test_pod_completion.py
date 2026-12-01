import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, call, patch

import train
import train_v2


class PodCompletionTests(unittest.TestCase):
    def test_only_requests_stop_after_successful_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            events = []

            def finish(args):
                self.assertEqual(events, ["check"])
                (run / "COMPLETE").write_text('{"steps": 40, "reason": "patience"}')
                (run / "best.json").write_text('{"step": 20, "meets_dev_limits": true}')
                return run

            def action(pod_id, *, stop=False):
                self.assertEqual(pod_id, "pod123")
                if stop:
                    self.assertIn('"event": "training_complete"', output.getvalue())
                events.append("stop" if stop else "check")
                return {"id": pod_id, "actions": ["stop"]}

            output = io.StringIO()
            with patch.dict(os.environ, RUNPOD_POD_ID="pod123", RUNPOD_API_KEY="fake"), \
                 patch.object(sys, "argv", ["train.py", "--mode", "train", "--stop-pod-on-complete"]), \
                 patch("train.runpod_action", side_effect=action), patch("train.train", side_effect=finish), \
                 redirect_stdout(output):
                train.main()
            self.assertEqual(events, ["check", "stop"])
            receipt = json.loads(output.getvalue().splitlines()[0])
            self.assertEqual((receipt["steps"], receipt["best_step"], receipt["run_dir"]), (40, 20, str(run.resolve())))

    def test_stop_uses_only_the_current_pod_stop_action(self):
        with patch.dict(os.environ, RUNPOD_API_KEY="fake"), patch("train.http.client.HTTPSConnection") as transport:
            conn = transport.return_value
            conn.getresponse.return_value.status = 200
            train.runpod_action("pod123", stop=True)
            transport.assert_called_once_with("api.runpod.io", timeout=15)
            method, path, body, headers = conn.request.call_args.args
            self.assertEqual((method, path, json.loads(body)), ("POST", "/v2/pods/pod123/action", {"action": "stop"}))
            self.assertEqual(headers["Authorization"], "Bearer fake")

    def test_training_error_leaves_pod_available(self):
        with patch.dict(os.environ, RUNPOD_POD_ID="pod123", RUNPOD_API_KEY="fake"), \
             patch.object(sys, "argv", ["train.py", "--mode", "train", "--stop-pod-on-complete"]), \
             patch("train.runpod_action", return_value={"id":"pod123","actions":["stop"]}) as call, \
             patch("train.train", side_effect=ValueError("save failed")):
            with self.assertRaisesRegex(ValueError, "save failed"):
                train.main()
            call.assert_called_once_with("pod123")


class SftPodCompletionTests(unittest.TestCase):
    def setUp(self):
        self.run = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, RUNPOD_POD_ID="pod123", RUNPOD_API_KEY="fake", OPENAI_API_KEY="fake"))
        self.events = Mock()
        pod = self.enterContext(patch("train.runpod_action", return_value={"id": "pod123", "actions": ["stop"]}))
        experiment = self.enterContext(patch("train_v2.experiment"))
        stop = self.enterContext(patch("train_v2.runpod_action"))
        self.events.attach_mock(pod, "preflight")
        self.events.attach_mock(experiment, "experiment")
        self.events.attach_mock(stop, "stop")

    def invoke(self, *options):
        with patch.object(sys, "argv", ["train_v2.py", "--run-dir", self.run, *options]), redirect_stdout(io.StringIO()):
            train_v2.main()

    def test_stops_current_pod_after_run_and_train_return(self):
        for options in ([], ["--mode", "train"]):
            with self.subTest(options=options):
                self.events.reset_mock()
                self.invoke(*options, "--stop-pod-on-complete")
                self.assertEqual([entry[0] for entry in self.events.mock_calls], ["preflight", "experiment", "stop"])
                self.events.preflight.assert_called_once_with("pod123")
                self.events.stop.assert_called_once_with("pod123", stop=True)

    def test_failure_leaves_pod_running(self):
        self.events.experiment.side_effect = RuntimeError("incomplete")
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.invoke("--stop-pod-on-complete")
        self.events.stop.assert_not_called()

    def test_wrong_pod_aborts_before_training(self):
        self.events.preflight.return_value = {"id": "other", "actions": ["stop"]}
        with self.assertRaisesRegex(RuntimeError, "this Pod"):
            self.invoke("--stop-pod-on-complete")
        self.assertEqual(self.events.mock_calls, [call.preflight("pod123")])

    def test_omitted_flag_skips_runpod(self):
        self.invoke()
        self.assertEqual([entry[0] for entry in self.events.mock_calls], ["experiment"])
