"""One QLoRA adapter for offline WordPress file and function review."""
import argparse
import gc
import hashlib
import http.client
import json
import math
import os
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
import zlib
from collections import Counter
from contextlib import closing
from pathlib import Path

import wp_data as data
from wp_rank import Ranker, evaluate, locations, top


MODEL = "huihui-ai/Huihui-Qwen3.8-27B-abliterated"
ROOT = Path("/workspace/wp-review")
LEGACY_ROOT = Path("/workspace/qwen38-triage")
HOLDOUT_REVISION = "98a3bffdb4880f952b60416fe616fed58d99a531"
SCORER_SHA256 = "817b84c44490b6936dc73994a4bf9726730e632ea298ddb21c39d1314cbc026e"


def save_json(path, value):
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(payload.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def runpod_action(pod_id, *, stop=False):
    path = f"/v2/pods/{pod_id}"
    headers = {"Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"], "Content-Type": "application/json"}
    for attempt in range(3):
        conn = http.client.HTTPSConnection("api.runpod.io", timeout=15)
        try:
            if stop:
                conn.request("POST", path + "/action", b'{"action":"stop"}', headers)
            else:
                conn.request("GET", path, headers=headers)
            response = conn.getresponse()
            if 200 <= response.status < 300:
                return None if stop else json.load(response)
            if response.status not in {408, 429, 500, 502, 503, 504} or attempt == 2:
                raise RuntimeError(f"Runpod {'stop' if stop else 'preflight'} returned HTTP {response.status}")
        except (OSError, http.client.HTTPException):
            if attempt == 2:
                raise
        finally:
            conn.close()
        time.sleep(2 ** attempt)


def current_stoppable_pod(parser):
    pod_id = os.environ.get("RUNPOD_POD_ID", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", pod_id) or not os.environ.get("RUNPOD_API_KEY"):
        parser.error("Automatic stop requires RUNPOD_POD_ID and RUNPOD_API_KEY inside the Pod")
    pod = runpod_action(pod_id)
    if pod.get("id") != pod_id or "stop" not in pod.get("actions", []):
        raise RuntimeError("Runpod does not offer stop for this Pod")
    return pod_id


def resolve_base(name, revision):
    directory = Path(name)
    if directory.is_dir():
        return {"model": str(directory.resolve()), "revision": None}
    if name == MODEL and revision is None:
        manifests = (LEGACY_ROOT / "runs").glob("*/manifest.json")
        for path in sorted(manifests, key=lambda p: p.stat().st_mtime, reverse=True):
            if not (path.parent / "COMPLETE").is_file():
                continue
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            sha = previous.get("model_revision", "")
            if (previous.get("model") == name and isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}", sha)
                    and (LEGACY_ROOT / "models" / sha / "config.json").is_file()):
                return {"model": name, "revision": sha}
    commit = revision
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        from huggingface_hub import HfApi
        commit = HfApi().model_info(name, revision=revision).sha
    return {"model": name, "revision": commit}


def load_base(ref, device, cache_dir):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    # A staged experiment loads another 27B model after the previous phase returns.
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    name = ref["model"]
    options = {"revision": ref["revision"], "cache_dir": cache_dir, "trust_remote_code": False}
    if name == MODEL and ref["revision"]:
        old = LEGACY_ROOT / "models" / ref["revision"]
        if (old / "config.json").is_file():
            name = old
    config = AutoConfig.from_pretrained(name, **options)
    tokenizer = AutoTokenizer.from_pretrained(name, **options)
    factory = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("NF4 training needs a BF16-capable CUDA device")
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                   llm_int8_skip_modules=["lm_head", "visual"])
        model = factory.from_pretrained(name, **options, device_map={"": 0}, dtype=torch.bfloat16,
                                        quantization_config=quant)
        if not getattr(model, "is_loaded_in_4bit", False):
            raise RuntimeError("Expected an NF4 base")
    else:
        model = factory.from_pretrained(name, **options, dtype=torch.float32)
    model.requires_grad_(False)
    return model, tokenizer


def new_adapter(base):
    from peft import LoraConfig, get_peft_model
    base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    targets = [name for name, _ in base.named_modules()
               if ".layers." in name and name.endswith((".self_attn.q_proj", ".self_attn.v_proj"))
               and not any(part in name.split(".") for part in ("visual", "vision_model", "vision_tower"))]
    if not targets:
        raise ValueError("No language attention q_proj/v_proj modules in this base model")
    return get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32,
                                           lora_dropout=0.0, target_modules=targets))


def training_rows(db, tasks, file_share, seed):
    rng = random.Random(seed)
    pools = {(source, label): [r[0] for r in db.execute(
        "SELECT rowid FROM items WHERE split='train' AND source=? AND label=? ORDER BY rowid", (source, label))]
             for source in ("wisp", "variant-a") for label in (0, 1)}
    if not all(pools.values()):
        raise ValueError("Prepared training data lacks a task or class")
    counts = Counter()
    i = 0
    while True:
        task = tasks
        if tasks == "joint":
            task = "file" if int((i + 1) * file_share) > int(i * file_share) else "function"
        source = "wisp" if task == "file" else "variant-a"
        label = counts[task] % 2
        rid = rng.choice(pools[source, label])
        path, symbol, body = db.execute("SELECT path,symbol,body FROM items WHERE rowid=?", (rid,)).fetchone()
        yield task, path, symbol, zlib.decompress(body).decode(), label
        counts[task] += 1
        i += 1


def checkpoint_quality(scores, baseline, args, reference_file_recall):
    if args.tasks == "file":
        return (scores["file_recall"], scores["wisp_changed_file_recall"])
    if args.tasks == "function":
        return (scores["oracle_function_recall"], -scores["patched_flag_rate"])
    eligible = (scores["file_recall"] >= reference_file_recall - args.max_file_drop
                and scores["patched_flag_rate"] <= baseline["patched_flag_rate"] + args.max_flag_rise)
    return (eligible, scores["end_to_end_recall"], scores["oracle_function_recall"],
            scores["file_recall"], -scores["patched_flag_rate"])


def comparison_reference(directory, manifest):
    if not (directory / "COMPLETE").is_file():
        raise ValueError("The file-only reference run is incomplete")
    reference = json.loads((directory / "manifest.json").read_text())
    fields = ("task", "data_sha256", "base", "evaluation", "device", "max_length", "max_windows")
    if (reference["tasks"] != "file" or reference["mode"] != "train"
            or any(reference[k] != manifest[k] for k in fields)):
        raise ValueError("The file-only reference must use the same data, model and evaluation settings")
    return json.loads((directory / "best.json").read_text())["scores"]["file_recall"]


def train(args, *, initial_scores=None):
    import torch
    from transformers import set_seed
    set_seed(args.seed)
    if not args.data.is_file():
        raise ValueError(f"Prepare the training database first: {args.data}")
    with closing(sqlite3.connect(args.data.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        metadata = json.loads(db.execute("SELECT json FROM metadata").fetchone()[0])
        if metadata["schema"] != data.SCHEMA or metadata["holdout"] != data.HOLDOUT_MANIFEST:
            raise ValueError("Prepared data belongs to a different task or holdout")
        run = args.run_dir or ROOT / "runs" / uuid.uuid4().hex
        run.mkdir(parents=True, exist_ok=False)
        ref = resolve_base(args.model, args.revision)
        base, tokenizer = load_base(ref, args.device, args.cache_dir)
        model = new_adapter(base)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.lr)
        scorer = Ranker(model, tokenizer, args.max_length, args.max_windows)
        budget = 1 if args.mode == "smoke" else args.max_steps
        settings = dict(seed=args.seed, dev_cases=args.dev_cases, file_k=args.file_k,
                        top_k=args.top_k, threshold=args.threshold)
        manifest = dict(task=data.SCHEMA, mode=args.mode, base=ref, device=args.device, tasks=args.tasks,
                        base_precision="nf4" if args.device == "cuda" else "float32",
                        lora_rank=model.peft_config["default"].r, trainable_parameters=sum(p.numel() for p in params),
                        file_share=args.file_share, max_length=args.max_length, max_windows=args.max_windows,
                        data_sha256=data.file_digest(args.data), data_metadata=metadata, evaluation=settings,
                        max_steps=budget, accumulation=args.accumulation, lr=args.lr,
                        eval_steps=args.eval_steps, patience=args.patience, max_file_drop=args.max_file_drop,
                        max_flag_rise=args.max_flag_rise)
        file_reference = comparison_reference(args.file_reference, manifest) if args.file_reference else None
        manifest["file_reference_recall"] = file_reference
        save_json(run / "manifest.json", manifest)
        print(f"Run directory: {run}", flush=True)
        stream = training_rows(db, args.tasks, args.file_share, args.seed)
        best = baseline = None
        stale = 0
        best_step = 0
        samples_seen = Counter()
        for step in range(budget + 1):
            if step:
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0.
                for _ in range(args.accumulation):
                    example = next(stream)
                    samples_seen[example[0]] += 1
                    loss = scorer.loss(*example)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite training loss")
                    (loss / args.accumulation).backward()
                    loss_sum += loss.detach().item()
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                if step == 1 and float(norm) == 0.:
                    raise RuntimeError("First adapter update has zero gradient")
                optimizer.step()
                print(f"Step {step} loss {loss_sum / args.accumulation:.5f}", flush=True)
            if step % args.eval_steps and step != budget:
                continue
            if step == 0 and initial_scores is not None:
                print("Reusing development scores for the same frozen base and sample", flush=True)
                scores = initial_scores
            else:
                print(f"Development evaluation: step={step} dev_cases={args.dev_cases}", flush=True)
                scores = evaluate(db, scorer, **settings)
            if baseline is None:
                baseline = scores
            if file_reference is None:
                file_reference = baseline["file_recall"]
            quality = checkpoint_quality(scores, baseline, args, file_reference)
            save_json(run / f"dev-{step}.json", scores)
            print(json.dumps({"step": step, **scores}, allow_nan=False), flush=True)
            if best is None or quality > best:
                best, stale, best_step = quality, 0, step
                adapter = f"adapter-{step}"
                model.save_pretrained(run / adapter)
                save_json(run / "best.json", dict(step=step, adapter=adapter, scores=scores,
                          meets_dev_limits=(args.tasks != "joint" or quality[0])))
            else:
                stale += 1
                if stale >= args.patience:
                    break
        if step != best_step:
            model.save_pretrained(run / f"adapter-{step}")
        save_json(run / "last.json", {"step": step, "adapter": f"adapter-{step}", "scores": scores})
        save_json(run / "COMPLETE", {"steps": step, "samples_seen": dict(samples_seen),
                                     "reason": "budget" if step == budget else "patience"})
    return run


def adapter_scorer(run, adapter_dir, cache_dir):
    from peft import PeftModel
    base, tokenizer = load_base(run["base"], run["device"], cache_dir)
    model = PeftModel.from_pretrained(base, adapter_dir).eval()
    return Ranker(model, tokenizer, run["max_length"], run["max_windows"])


def predict_final(args):
    """Blind inference on the frozen offline release archives, without reading the scorer keys."""
    if not (args.run_dir / "COMPLETE").is_file():
        raise ValueError("Select a completed localization run")
    run = json.loads((args.run_dir / "manifest.json").read_text())
    if run.get("task") != data.SCHEMA or run["mode"] != "train":
        raise ValueError("Final prediction requires a completed localization training run")
    best = json.loads((args.run_dir / "best.json").read_text())
    if not best["meets_dev_limits"]:
        raise ValueError("No checkpoint met the configured development limits")
    frozen = data.verified_json(args.holdout_dir / "manifest.json", data.HOLDOUT_MANIFEST)
    casefile = args.holdout_dir / "cases.jsonl"
    raw = casefile.read_bytes()
    if hashlib.sha256(raw).hexdigest() != frozen["sha256"]["cases.jsonl"]:
        raise ValueError("Unexpected final input manifest")
    cases = [json.loads(s) for s in raw.splitlines()]
    scorer = adapter_scorer(run, args.run_dir / best["adapter"], args.cache_dir)
    cfg = run["evaluation"]
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.predictions.parent,
                                     delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for case in cases:
                archive = args.inputs_dir / (case["case_id"] + ".zip")
                if data.file_digest(archive) != case["archive_sha256"]:
                    raise ValueError(f"Unexpected bytes for case {case['case_id']}")
                files = data.php_files(archive)
                fs = {p: scorer("file", p, "", code) for p, code in files.items()}
                selected = set(top(fs, cfg["file_k"]))
                scores = {}
                for p in sorted(selected):
                    units = data.functions(files[p])
                    counts = Counter(name for name, _ in units)
                    for name, body in units:
                        if counts[name] == 1:
                            scores[p, name] = scorer("function", p, name, body)
                ranked = locations(scores, selected, cfg["top_k"], cfg["threshold"])
                print(json.dumps({"case_id": case["case_id"], "ranked_locations": [
                    {"path": p, "function": n} for p, n in ranked]}, ensure_ascii=False), file=f)
        os.replace(tmp, args.predictions)
    finally:
        tmp.unlink(missing_ok=True)


def score_final_predictions(directory, predictions, top_k, *, stdout=None):
    data.verified_json(directory / "manifest.json", data.HOLDOUT_MANIFEST)
    script = directory / "holdout.py"
    if data.file_digest(script) != SCORER_SHA256:
        raise ValueError(f"Expected holdout scorer at {HOLDOUT_REVISION}")
    command = [sys.executable, "-I", str(script), "score", "--predictions", str(predictions), "--top-k", str(top_k)]
    subprocess.run(command, check=True, stdout=stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["prepare", "smoke", "train", "experiment", "predict", "final-eval"],
                   default="prepare")
    p.add_argument("--wisp-dir", type=Path, help="WISP development catalogue and plugin archives")
    p.add_argument("--benchmark-dir", type=Path, help="wordpress-cve-benchmark v2.1.0 checkout")
    p.add_argument("--archive-cache", type=Path, help="Variant A loader's ZIP cache (default: CHECKOUT/cache/zips)")
    p.add_argument("--holdout-dir", type=Path, default=data.HOLDOUT_DIR)
    p.add_argument("--data", type=Path, default=Path("wp-review.sqlite"))
    p.add_argument("--run-dir", type=Path, help="Training output, resumable experiment, or completed run for predict")
    p.add_argument("--stop-pod-on-complete", action="store_true",
                   help="Stop this Pod after saving the training run or the entire staged experiment")
    p.add_argument("--inputs-dir", type=Path, help="Frozen ZIPs restored by holdout.py prepare")
    p.add_argument("--predictions", type=Path, help="Ranked predictions JSONL written by predict or read by final-eval")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", help="Hub revision, resolved to a fixed commit before training")
    p.add_argument("--cache-dir", type=Path, help="Hugging Face cache directory")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="CUDA NF4 or CPU FP32 for tiny-model tests")
    p.add_argument("--tasks", choices=["joint", "file", "function"], default="joint")
    p.add_argument("--file-share", type=float, default=.5)
    p.add_argument("--file-reference", type=Path, help="Comparable file-only run for the joint file-recall guard")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dev-fraction", type=float, default=.15)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--max-windows", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--eval-steps", type=int, default=40)
    p.add_argument("--dev-cases", type=int,
                   help="Dev releases per stratum, 0 for all (default: 8 in train, 1 in smoke)")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--accumulation", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--file-k", type=int, default=3)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--threshold", type=float, default=0., help="Minimum function yes/no logit margin")
    p.add_argument("--max-file-drop", type=float, default=.03)
    p.add_argument("--max-flag-rise", type=float, default=.03)
    args = p.parse_args()
    if args.stop_pod_on_complete and args.mode not in ("train", "experiment"):
        p.error("--stop-pod-on-complete requires --mode train or experiment")
    if args.file_reference and (args.mode not in ("train", "smoke") or args.tasks != "joint"):
        p.error("--file-reference applies to joint training")
    if args.dev_cases is None:
        args.dev_cases = 1 if args.mode == "smoke" else 8
    if args.mode == "experiment" and not (args.run_dir and args.inputs_dir and args.dev_cases == 8 and args.tasks == "joint"):
        p.error("experiment requires --run-dir, --inputs-dir, joint tasks and 8 development cases per stratum")
    if args.dev_cases < 0 or min(args.max_steps, args.eval_steps, args.accumulation, args.max_windows,
           args.max_length, args.top_k, args.file_k, args.patience) < 1:
        p.error("Step, length and ranking budgets must be positive")
    if not (0 < args.dev_fraction < 1 and 0 < args.file_share < 1 and 0 < args.lr < math.inf
            and math.isfinite(args.threshold) and 0 <= args.max_file_drop <= 1 and 0 <= args.max_flag_rise <= 1):
        p.error("Invalid split, sampling weight, learning rate or selection threshold")
    if args.mode == "prepare":
        if not args.wisp_dir or not args.benchmark_dir:
            p.error("prepare requires --wisp-dir and --benchmark-dir")
        args.archive_cache = args.archive_cache or args.benchmark_dir / "cache" / "zips"
        print(json.dumps(data.prepare(args), indent=2))
    elif args.mode == "final-eval":
        if not args.predictions:
            p.error("final-eval requires --predictions")
        score_final_predictions(args.holdout_dir, args.predictions, args.top_k)
    elif args.mode == "predict":
        if not (args.run_dir and args.inputs_dir and args.predictions):
            p.error("predict requires --run-dir, --inputs-dir and --predictions")
        predict_final(args)
    else:
        if args.mode == "experiment":
            from wp_experiment import run_experiment
            runner = run_experiment
        else:
            runner = train
        if not args.stop_pod_on_complete:
            runner(args)
            return
        pod_id = current_stoppable_pod(p)
        run = runner(args)
        completion = json.loads((run / "COMPLETE").read_text())
        receipt = dict(event="training_complete", pod_id=pod_id, run_dir=str(run.resolve()),
                       steps=completion["steps"], reason=completion["reason"])
        if args.mode == "experiment":
            receipt.update(best_step=completion["best_step"], meets_dev_limits=completion["best_step"] is not None,
                           final_evaluation=completion["final_evaluation"])
        else:
            best = json.loads((run / "best.json").read_text())
            receipt.update(best_step=best["step"], meets_dev_limits=best["meets_dev_limits"])
        print(json.dumps(receipt), flush=True)
        runpod_action(pod_id, stop=True)


if __name__ == "__main__":
    main()
