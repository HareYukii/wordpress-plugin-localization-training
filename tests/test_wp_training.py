import csv
import hashlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import wp_data as data
import wp_rank as ranking
import train


def archive(files):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for path, text in files.items():
            z.writestr("example/" + path, text)
    return buf.getvalue()


class SourceTests(unittest.TestCase):
    def test_patch_marks_files_in_the_reviewed_version(self):
        before = data.php_files(archive({"a.php": "old", "b.php": "same\r\n", "d.php": "removed"}))
        after = data.php_files(archive({"a.php": "new", "b.php": "same\n", "c.php": "added"}))
        self.assertEqual(data.changed_paths(before, after), {"a.php", "d.php"})

    def test_qualified_symbols_hash_the_full_declaration(self):
        body = "public function value() { return 1; }"
        units = data.functions("<?php class Box { " + body + " } function second() {}")
        self.assertEqual(dict(units)["Box::value"], body)
        self.assertEqual(data.fingerprint(body), hashlib.sha256(body.encode()).hexdigest())

    def test_human_review_overrides_weak_labels(self):
        row = {"label_binary": 1, "confidence": "MEDIUM"}
        self.assertEqual(data.function_label(row, None), 1)
        self.assertEqual(data.function_label(dict(row, confidence="HIGH"), "correct"), 1)
        for review in ("unclear", "noisy", "fp"):
            self.assertIsNone(data.function_label(row, review))
        self.assertIsNone(data.function_label(dict(row, confidence="LOW"), None))
        self.assertEqual(data.function_label(dict(row, label_binary=0, confidence="LOW"), None), 0)

    def test_archive_paths_must_be_unambiguous(self):
        with self.assertRaises(ValueError):
            data.php_files(archive({"../bad.php": "test"}))


class RankingTests(unittest.TestCase):
    def test_final_prediction_rejects_ineligible_checkpoint_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "COMPLETE").write_text("{}")
            (run / "manifest.json").write_text(json.dumps({"task": data.SCHEMA, "mode": "train"}))
            (run / "best.json").write_text(json.dumps({"meets_dev_limits": False}))
            with self.assertRaisesRegex(ValueError, "development limits"):
                train.predict_final(SimpleNamespace(run_dir=run))

    def test_file_regression_blocks_better_joint_recall(self):
        args = SimpleNamespace(tasks="joint", max_file_drop=.03, max_flag_rise=.03)
        base = dict(file_recall=.8, end_to_end_recall=.3, oracle_function_recall=.7, patched_flag_rate=.1)
        regression = dict(base, file_recall=.75, end_to_end_recall=.5)
        self.assertFalse(train.checkpoint_quality(regression, base, args, .8)[0])
        self.assertGreater(train.checkpoint_quality(base, base, args, .8),
                           train.checkpoint_quality(regression, base, args, .8))
        self.assertFalse(train.checkpoint_quality(dict(base, patched_flag_rate=.15), base, args, .8)[0])

    def test_correct_function_in_missed_file_is_not_an_end_to_end_hit(self):
        truth = {("a.php", "one"): "MEDIUM"}
        scores = {("a.php", "one"): 4., ("b.php", "two"): 3.}
        oracle = ranking.locations(scores, {"a.php"}, 1, 0.)
        predicted = ranking.locations(scores, {"b.php"}, 1, 0.)
        self.assertEqual(ranking.recall(oracle, truth), 1)
        self.assertEqual(ranking.recall(predicted, truth), 0)

    def test_abstention_and_ties_are_deterministic(self):
        scores = {("b", "n"): 1., ("a", "m"): 1., ("a", "q"): -1.}
        self.assertEqual(ranking.locations(scores, {"a","b"}, 5, 0.), [("a","m"),("b","n")])


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def toy_sources(root):
    """Two harmless releases in each role. One helper is shared with the final set."""
    wisp, bench, held = (root / n for n in ("wisp", "benchmark", "frozen"))
    cache = bench / "cache/zips"
    for directory in (wisp / "plugins", (bench / data.INDEX).parent, (bench / data.GOLD).parent, cache, held):
        directory.mkdir(parents=True)
    slugs = [next(f"toy{i}" for i in range(100) if data.dev_slug(f"toy{i}", 42, .5) == dev)
             for dev in (True, False)]
    catalog, index, reviews = [], [], []
    common = "function shared() { return 7; }"
    for i, slug in enumerate(slugs):
        cve = f"CVE-2099-{1000+i}"
        old_func = f"function check_{slug}() {{ return 'before'; }}"
        new_func = old_func.replace("before", "after")
        noisy = f"function unrelated_{slug}() {{ return 123; }}"
        before = {"src/A.php": "<?php " + old_func + "\n" + noisy,
                  "src/B.php": f"<?php function other_{slug}() {{ return 42; }}",
                  "shared.php": "<?php " + common, "duplicate.php": "<?php function cloned() { return 5; }"}
        after = {**before, "src/A.php": before["src/A.php"].replace(old_func, new_func)}
        (wisp / "plugins" / slug).mkdir()
        for ver, role, files in (("1", "VULNERABLE", before), ("2", "PATCHED", after)):
            contents = archive(files)
            (wisp / "plugins" / slug / f"{slug}.{ver}-{role}.zip").write_bytes(contents)
            (cache / f"{slug}.{ver}.zip").write_bytes(contents)
        catalog.append({"Slug": slug, "CVE": cve, "Vulnerable Version": "1", "Patched Version": "2",
                        "Vulnerable File": f"plugins_01/{slug}/{slug}.1-VULNERABLE.zip"})
        base = dict(cve_id=cve, plugin_slug=slug, version="1", file_path="src/A.php",
                    function_name=f"check_{slug}", label_binary=1, confidence="MEDIUM", code_hash=data.fingerprint(old_func))
        bad = dict(base, function_name=f"unrelated_{slug}", confidence="HIGH", code_hash=data.fingerprint(noisy))
        reviews.append({**bad, "human_label": "unclear"})
        index.extend([base, bad, dict(base, version="2", label_binary=0, code_hash=data.fingerprint(new_func))])
    catalog.append(dict(catalog[0], **{"Vulnerable File": "plugins_01/unrelated/unrelated.1-VULNERABLE.zip"}))
    write_csv(wisp / data.CATALOG, catalog)
    (bench / data.INDEX).write_text("".join(json.dumps(x)+"\n" for x in index))
    write_csv(bench / data.GOLD, reviews)
    (held / "exclusions.json").write_text(json.dumps({"plugin_slugs": [], "cve_id_sha256": [],
                                                      "function_sha256": [data.fingerprint(common)]}))
    sources = {n: data.file_digest(bench / n) for n in (data.GOLD, data.INDEX)}
    (held / "manifest.json").write_text(json.dumps({"upstream": {"source_sha256": sources, "revision": "toy"},
        "sha256": {"exclusions.json": data.file_digest(held / "exclusions.json")}}))
    return SimpleNamespace(wisp_dir=wisp, benchmark_dir=bench, holdout_dir=held, archive_cache=cache,
                           data=root/"dataset.sqlite", seed=42, dev_fraction=.5)


class PreparationTests(unittest.TestCase):
    def test_published_layout_group_split_exclusions_and_weak_supervision(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = toy_sources(Path(tmp))
            with ZipFile(args.wisp_dir / "plugins.zip", "w") as outer:
                for release in (args.wisp_dir / "plugins").rglob("*.zip"):
                    outer.write(release, release.relative_to(args.wisp_dir))
            pin = data.file_digest(args.holdout_dir / "manifest.json")
            with patch.object(data, "HOLDOUT_MANIFEST", pin), patch.object(
                    data, "WISP_CATALOG_SHA256", data.file_digest(args.wisp_dir / data.CATALOG)):
                stats = data.prepare(args)
            self.assertEqual(stats["skips"]["ignored_label_unclear"], 2)
            self.assertEqual(stats["skips"]["wisp_inconsistent_archive_row"], 1)
            with closing(sqlite3.connect(args.data)) as db:
                self.assertTrue(ranking.dev_groups(db, "variant-a", 42, 0))
                self.assertEqual(db.execute("SELECT count(*) FROM items WHERE path='shared.php'").fetchone()[0], 0)
                self.assertEqual(db.execute("SELECT count(*) FROM items WHERE path='duplicate.php' AND split='train'").fetchone()[0], 0)
                self.assertEqual(db.execute("SELECT count(*) FROM items WHERE symbol LIKE 'unrelated%' AND label=1").fetchone()[0], 0)
                self.assertEqual(db.execute("SELECT count(*) FROM items WHERE source='wisp' AND symbol!=''").fetchone()[0], 0)
                self.assertFalse(list(db.execute("SELECT slug FROM items GROUP BY slug HAVING count(DISTINCT split)>1")))
                self.assertGreater(db.execute("SELECT count(*) FROM items WHERE symbol!='' AND label IS NULL AND split='dev'").fetchone()[0], 0)


class TrainingTests(unittest.TestCase):
    def test_default_checkpoint_reuses_the_old_model_revision(self):
        sha = "a" * 40
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "models" / sha
            run = root / "runs" / "old-run"
            model.mkdir(parents=True)
            run.mkdir(parents=True)
            (model / "config.json").write_text("{}")
            (run / "COMPLETE").touch()
            (run / "manifest.json").write_text(json.dumps({"model": train.MODEL, "model_revision": sha}))
            with patch.object(train, "LEGACY_ROOT", root):
                self.assertEqual(train.resolve_base(train.MODEL, None), {"model": train.MODEL, "revision": sha})

    def test_joint_qwen_updates_adapters_and_emits_source_symbols(self):
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration

        def cli(*argv):
            with patch.object(sys, "argv", ["train.py", *map(str, argv)]), redirect_stdout(io.StringIO()):
                train.main()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = toy_sources(root)
            held, modeldir, run = args.holdout_dir, root / "qwen", root / "run"
            vocab = {s: i for i, s in enumerate(("[UNK]", "[PAD]", "0", "1", "function", "return", "before", "after"))}
            raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
            raw.pre_tokenizer = pre_tokenizers.Whitespace()
            tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]")
            config = Qwen3_5Config(text_config=dict(vocab_size=32, hidden_size=32, intermediate_size=48,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                layer_types=["full_attention"], max_position_embeddings=128,
                rope_parameters={"rope_type": "default", "rope_theta": 10000., "partial_rotary_factor": 1.,
                                 "mrope_section": [2, 3, 3]}),
                vision_config=dict(depth=1, hidden_size=32, intermediate_size=48, num_heads=2,
                                   out_hidden_size=32, num_position_embeddings=16))
            torch.manual_seed(42)
            Qwen3_5ForConditionalGeneration(config).save_pretrained(modeldir)
            tok.save_pretrained(modeldir)
            archive_path = next(args.archive_cache.glob("*.zip"))
            contents = archive_path.read_bytes()
            (held / "toy.zip").write_bytes(contents)
            (held / "cases.jsonl").write_text(json.dumps({"case_id": "toy", "archive_sha256": data.file_digest(archive_path)}))
            manifest = json.loads((held / "manifest.json").read_text())
            manifest["sha256"]["cases.jsonl"] = data.file_digest(held / "cases.jsonl")
            (held / "manifest.json").write_text(json.dumps(manifest))
            with patch.object(data, "HOLDOUT_MANIFEST", data.file_digest(held / "manifest.json")), patch.object(
                    data, "WISP_CATALOG_SHA256", data.file_digest(args.wisp_dir / data.CATALOG)):
                cli("--mode", "prepare", "--holdout-dir", held, "--wisp-dir", args.wisp_dir,
                    "--benchmark-dir", args.benchmark_dir, "--data", args.data, "--dev-fraction", ".5")
                options = ["--mode", "train", "--data", args.data, "--model", modeldir, "--device", "cpu",
                           "--eval-steps", "1", "--accumulation", "4", "--max-length", "64",
                           "--max-windows", "2", "--file-k", "10", "--threshold", "-100"]
                file_run = root / "file-only"
                cli(*options, "--tasks", "file", "--run-dir", file_run, "--max-steps", "1")
                cli(*options, "--tasks", "joint", "--file-reference", file_run, "--run-dir", run, "--max-steps", "2")
                cli("--mode", "predict", "--run-dir", run, "--inputs-dir", held, "--holdout-dir", held,
                    "--predictions", root / "out.jsonl")
            before = load_file(str(run / "adapter-0" / "adapter_model.safetensors"))
            last = json.loads((run / "last.json").read_text())
            after = load_file(str(run / last["adapter"] / "adapter_model.safetensors"))
            self.assertTrue(any(not torch.equal(before[k], after[k]) for k in before if "lora_B" in k))
            # Both caps cover this entire tiny dev set. Reloading the saved adapter must reproduce its scores.
            from wp_experiment import evaluate_adapter
            options = SimpleNamespace(data=args.data, cache_dir=None, seed=42)
            self.assertEqual(evaluate_adapter(options, run, last["adapter"], 16), last["scores"])
            reference = json.loads((file_run / "best.json").read_text())["scores"]["file_recall"]
            self.assertEqual(json.loads((run / "manifest.json").read_text())["file_reference_recall"], reference)
            self.assertEqual(json.loads((run / "COMPLETE").read_text())["samples_seen"], {"file": 4, "function": 4})
            self.assertEqual(last["scores"]["by_confidence"]["HIGH"]["support"], 0)
            predicted = json.loads((root / "out.jsonl").read_text())
            valid = {(p, n) for p, text in data.php_files(contents).items() for n, _ in data.functions(text)}
            self.assertEqual(predicted["case_id"], "toy")
            self.assertTrue(predicted["ranked_locations"])
            self.assertTrue(all((r["path"], r["function"]) in valid for r in predicted["ranked_locations"]))
