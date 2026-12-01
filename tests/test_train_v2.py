"""Regression tests for assistant-only loss, independent continuation runs and blind grading."""
import io
import json
import tempfile
import unittest
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sft_v2_eval as grading
import sft_v2_storage as storage
import train
import train_v2 as sft


def make_model(root):
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {s: i for i, s in enumerate(["<pad>", "<end>", *alphabet])}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<end>")
    tokenizer.chat_template = ("{% for m in messages %}{{ m.role + '>' + m.content + eos_token }}"
                               "{% endfor %}{% if add_generation_prompt %}{{ 'assistant>' }}{% endif %}")
    config = Qwen3_5Config(text_config=dict(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, layer_types=["full_attention"],
        max_position_embeddings=1024, eos_token_id=1, pad_token_id=0, bos_token_id=0,
        rope_parameters={"rope_type": "default", "rope_theta": 10000., "partial_rotary_factor": 1.,
                         "mrope_section": [2, 3, 3]}),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                           out_hidden_size=16, num_position_embeddings=16))
    torch.manual_seed(7)
    model = Qwen3_5ForConditionalGeneration(config)
    model.save_pretrained(root / "base")
    tokenizer.save_pretrained(root / "base")
    model.requires_grad_(False)
    adapter = train.new_adapter(model)
    # A nonzero stage-one adapter catches accidental reinitialization.
    with torch.no_grad():
        for name, param in adapter.named_parameters():
            if ".lora_B." in name:
                param.uniform_(-.01, .01)
    adapter.save_pretrained(root / "initial", save_embedding_layers=False)
    return adapter, tokenizer


def toy_corpus():
    prompt = [{"role": "system", "content": "Review."},
              {"role": "user", "content": "File: demo.php\nFunction: one\n\n1 function one() { return 1; }"}]
    answer = {"evidence": [{"type": "data_flow", "finding": "constant", "lines": [1],
                            "reason": "It returns one."}], "label": 0}
    training = [{"messages": [*prompt, {"role": "assistant", "content": json.dumps(answer)}]} for _ in range(6)]
    train_gold = [{"id": f"row{i}", "train_line": i + 1, "reference_answer": answer} for i in range(6)]
    gold = {"id": "sample", "reference_answer": answer, "kind": "normal_control",
            "atomic_facts": [{"fact_id": "F01", "statement": "The function returns one.", "required": True}]}
    return sft.Corpus(training, train_gold, {"sample": {"messages": prompt}}, {"sample": gold}, {})


class TrainingTests(unittest.TestCase):
    def test_interrupted_volume_copy_is_retried_before_grading(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(storage, "on_global_volume", return_value=True):
            dest = Path(tmp) / "epoch-2"
            def publish():
                with storage.checkpoint_directory(dest) as pending:
                    (pending / "optimizer.pt").write_bytes(b"state")
                    (pending / "predictions.json").write_text("[]")
            with patch.object(storage.shutil, "copyfileobj", side_effect=OSError("interrupted")):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    publish()
            self.assertFalse(sft.checkpoint_ready(dest, {"protocol": 2}, "predictions.json"))
            publish()
            self.assertTrue(sft.checkpoint_ready(dest, {"protocol": 2}, "predictions.json"))
            self.assertEqual((dest / "optimizer.pt").read_bytes(), b"state")
            with self.assertRaises(FileExistsError):
                publish()

    def test_suffix_loss_matches_full_masked_causal_loss_and_checks_length(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            model, tokenizer = make_model(Path(tmp))
            corpus = toy_corpus()
            examples, _, _ = sft.prepare_tokens(tokenizer, corpus, None, 8)
            example = examples[0]
            ids = torch.tensor([example.ids])
            labels = ids.clone()
            labels[:, :example.start] = -100
            model.eval()
            reference = model(input_ids=ids, labels=labels, use_cache=False).loss
            actual = sft.answer_loss(model, example) / example.target_count
            torch.testing.assert_close(actual, reference)
            self.assertEqual(example.ids[-1], tokenizer.eos_token_id)
            self.assertEqual(tokenizer.decode(example.ids[example.start:-1]), corpus.training[0]["messages"][-1]["content"])
            with self.assertRaisesRegex(ValueError, "no truncation"):
                sft.prepare_tokens(tokenizer, corpus, 20, 8)

    def test_both_trials_and_epoch_resume_match_uninterrupted_weights(self):
        import torch
        from safetensors.torch import load_file
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            model, _ = make_model(root)
            initial = root / "initial"
            count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            manifest = {"protocol": 2, "stage1": {"trainable_parameters": count, "max_length": 256, "max_windows": 1,
                                   "evaluation": {"threshold": 0.}}}
            ref = {"model": str(root / "base"), "revision": None}
            args = SimpleNamespace(run_dir=root / "run", cache_dir=None, device="cpu", max_length=None, max_new_tokens=3)
            args.run_dir.mkdir()
            corpus = toy_corpus()
            calls = []
            def train_trial(index, callback):
                sft.train_trial(args, corpus, manifest, ref, initial, *sft.RATES[index], callback)

            for index in range(2):
                train_trial(index, calls.append)
            self.assertEqual(calls, ["baseline", *sft.checkpoint_names()])
            for candidate in calls:
                prediction, = grading.read(args.run_dir / candidate / "predictions.json")
                self.assertEqual(prediction["id"], "sample")
                self.assertGreater(prediction["generated_tokens"], 0)
            for trial, _ in sft.RATES:
                epoch = grading.read(args.run_dir / trial / "epoch-1/training.json")
                self.assertEqual([len(step["cases"]) for step in epoch["updates"]], [4, 2])
                self.assertGreater(epoch["updates"][0]["lr"], 0)
                self.assertGreater(epoch["updates"][0]["grad_norm"], 0)

            def weights(directory):
                return load_file(str(directory / "adapter_model.safetensors"))
            first = weights(args.run_dir / "lr-1e-4/epoch-4")
            second = weights(args.run_dir / "lr-5e-4/epoch-4")
            self.assertTrue(any(not torch.equal(first[k], second[k]) for k in first))
            args.run_dir = root / "resumed"
            args.run_dir.mkdir()
            def interrupt(name):
                if name.endswith("epoch-2"):
                    raise InterruptedError()
            with self.assertRaises(InterruptedError):
                train_trial(0, interrupt)
            train_trial(0, lambda name: None)
            restored = weights(args.run_dir / "lr-1e-4/epoch-4")
            for key in first:
                torch.testing.assert_close(first[key], restored[key], rtol=0, atol=0)


class EvaluationTests(unittest.TestCase):
    def test_label_and_format_are_separate(self):
        for answer in ('{"evidence": [], "label":0', "Final label: 0.", "0"):
            self.assertEqual(grading.parse_answer(answer), (0, False))
        for answer in ('{"label":true}', "1 is mentioned at line 0", '{"label":0,"label":1}'):
            self.assertIsNone(grading.parse_answer(answer)[0])
        answer = toy_corpus().training[0]["messages"][-1]["content"]
        self.assertEqual(grading.parse_answer(answer), (0, True))

    def test_reference_revisions_cache_by_case_and_never_count_refusals_as_zero(self):
        corpus = toy_corpus()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("baseline", "trial"):
                (root / name).mkdir()
                train.save_json(root / name / "predictions.json",
                                [{"id": "sample", "answer": "Final label: 0.", "stop": "eos"}])
            judge = grading.AtomicFactJudge(root, "judge prompt")
            with patch.object(grading, "request_verdict", return_value={"status": "refusal"}) as api:
                def evaluate():
                    return {name: judge.checkpoint(name, corpus.dev, corpus.gold) for name in ("baseline", "trial")}
                result = grading.rank_results(evaluate(), ["trial"])
                self.assertEqual(result["status"], "needs_review")
                self.assertIsNone(result["metrics"]["trial"]["fact_f1"])
                evaluate()
                self.assertEqual(api.call_count, 2)
                request = api.call_args.args[0]
                self.assertEqual(set(json.loads(request["input"])), {"code_context", "candidate_answer", "required_facts"})
                corpus.gold["sample"]["atomic_facts"][0]["statement"] = "A revised fact."
                evaluate()
                self.assertEqual(api.call_count, 4)

    def test_selection_uses_micro_f1_and_requires_preserved_labels(self):
        def case(label, supported, claims, covered):
            return dict(label=label, gold=0, kind="normal_control", supported=supported, claims=claims,
                        required=2, covered=covered, judge_status="graded", valid_format=False, stop="eos")
        candidates = ["low-2", "low-3", "high-2"]
        cases = {"baseline": {"x": case(0, 0, 0, 0)}, "low-2": {"x": case(0, 1, 2, 2)},
                 "low-3": {"x": case(0, 1, 2, 2)}, "high-2": {"x": case(1, 2, 2, 2)}}
        result = grading.rank_results(cases, candidates)
        self.assertEqual(result["selected"], "low-2")
        self.assertEqual(result["eligible"], ["low-2", "low-3"])
        self.assertAlmostEqual(result["metrics"]["low-2"]["fact_f1"], 2/3)
        self.assertIsNone(result["metrics"]["baseline"]["fact_precision"])

    def test_judge_cli_on_frozen_split_and_one_corrected_case(self):
        # Exercise all 105 judgments, calibration, caching, and report publication without an API key.
        corpus = sft.load_corpus(sft.DATA)
        singleton = next(iter(corpus.dev))
        def fake_api(body):
            payload = json.loads(body["input"])
            answer = payload["candidate_answer"]
            statuses = ["covered"] * len(payload["required_facts"])
            claim_statuses = ["supported"]
            if answer.startswith("The log table"):
                if "no limit" in answer:
                    statuses[-1] = "contradicted"
                    claim_statuses.append("contradicted")
                elif "newest" not in answer:
                    statuses[-1] = "missing"
            elif answer in ("0", "1"):
                statuses = ["missing"] * len(statuses)
                claim_statuses = []
            facts = [dict(fact_id=f["fact_id"], verdict=s, answer_quote=None if s == "missing" else answer,
                          reason="Fixture judgment") for f, s in zip(payload["required_facts"], statuses)]
            claims = [dict(claim=f"Claim {i}", verdict=s, answer_quote=answer, code_location=None,
                           reason="Fixture judgment") for i, s in enumerate(claim_statuses)]
            return {"status": "graded", "verdict": {"claims": claims, "required_facts": facts}}

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run = Path(tmp)
            train.save_json(run / "manifest.json", {"data": corpus.hashes, "judge_prompt": "Fixed rubric"})
            for name in ["baseline", *sft.checkpoint_names()]:
                branch = run / name
                branch.mkdir(parents=True)
                rows = []
                for key, row in corpus.gold.items():
                    ref = row["reference_answer"]
                    text = json.dumps(ref)
                    if name == "baseline" or (key == singleton and name != sft.checkpoint_names()[0]):
                        text = str(ref["label"])
                    rows.append(dict(id=key, answer=text, stop="eos"))
                train.save_json(branch / "predictions.json", rows)
            args = ["train_v2.py", "--mode", "judge", "--run-dir", str(run)]
            with patch.object(grading, "request_verdict", side_effect=fake_api) as api:
                with patch.object(sys, "argv", args):
                    sft.main()
                    sft.main()
                self.assertEqual(api.call_count, 108)
                selected = grading.read(run / "selection.json")
                self.assertEqual(selected["selected"], sft.checkpoint_names()[0])
                self.assertEqual(selected["metrics"][selected["selected"]]["covered"], 32)
                self.assertIn(singleton, grading.read(run / selected["blind_review_file"]))
                changed = list(corpus.gold.values())
                changed[0]["atomic_facts"][0]["statement"] += " Revised."
                path = run / "revised.jsonl"
                path.write_text("".join(json.dumps(r) + "\n" for r in changed))
                with patch.object(sys, "argv", [*args, "--dev-gold", str(path)]):
                    sft.main()
                self.assertEqual(api.call_count, 115)
                self.assertTrue((run / selected["reference_file"]).exists())


if __name__ == "__main__":
    unittest.main()
