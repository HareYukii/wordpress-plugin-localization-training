import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import train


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
