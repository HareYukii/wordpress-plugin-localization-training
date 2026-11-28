"""Screen joint adapters on eight releases per stratum, confirm on sixteen, then test once."""
import argparse
import fcntl
import json
import os
import sqlite3
import uuid
from contextlib import closing

import wp_data as data
from train import (adapter_scorer, checkpoint_quality, predict_final, resolve_base, save_json,
                   score_final_predictions, train)
from wp_rank import evaluate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan_for(args):
    settings = {k: getattr(args, k) for k in (
        "device", "seed", "file_share", "max_steps", "eval_steps", "patience", "accumulation",
        "max_length", "max_windows", "file_k", "top_k", "threshold", "max_file_drop", "max_flag_rise")}
    return dict(protocol=1, screen_cases=8, confirm_cases=16, learning_rates=[args.lr, args.lr / 2],
                base=resolve_base(args.model, args.revision), data_sha256=data.file_digest(args.data),
                holdout_sha256=data.HOLDOUT_MANIFEST, settings=settings)


def improves(scores, baseline, args):
    within_limits = checkpoint_quality(scores, baseline, args, baseline["file_recall"])[0]
    return within_limits and scores["end_to_end_recall"] > baseline["end_to_end_recall"]


def evaluate_adapter(args, directory, adapter, dev_cases):
    manifest = read(directory / "manifest.json")
    settings = dict(manifest["evaluation"], dev_cases=dev_cases)
    scorer = adapter_scorer(manifest, directory / adapter, args.cache_dir)
    with closing(sqlite3.connect(args.data.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return evaluate(db, scorer, **settings)


def confirm(args, directory, adapter, name):
    output = args.run_dir / f"dev16-{name}.json"
    if not output.exists():
        print(f"Confirmation: {name} {adapter} dev_cases=16", flush=True)
        save_json(output, evaluate_adapter(args, directory, adapter, 16))
    return read(output)


def screen(args, plan):
    baseline = None
    trials = []
    for index, lr in enumerate(plan["learning_rates"], start=1):
        directory = args.run_dir / f"trial-{index}"
        if not (directory / "COMPLETE").exists():
            if directory.exists():
                # The single-run trainer starts from a fresh optimizer. Preserve a partial attempt.
                directory.rename(directory.with_name(f"{directory.name}-interrupted-{uuid.uuid4().hex[:12]}"))
            options = argparse.Namespace(**(vars(args) | dict(
                mode="train", tasks="joint", model=plan["base"]["model"], revision=plan["base"]["revision"],
                lr=lr, dev_cases=8, run_dir=directory, stop_pod_on_complete=False)))
            print(f"Screening: {directory.name} lr={lr:g} dev_cases=8", flush=True)
            train(options, initial_scores=baseline)
        if baseline is None:
            baseline = read(directory / "dev-0.json")
        best = read(directory / "best.json")
        advance = best["step"] > 0 and best["meets_dev_limits"] and improves(best["scores"], baseline, args)
        trials.append(dict(trial=directory.name, lr=lr, step=best["step"], adapter=best["adapter"],
                           scores=best["scores"], advance=advance))
    save_json(args.run_dir / "screen-8.json", dict(baseline=baseline, trials=trials))
    return [trial for trial in trials if trial["advance"]]


def choose(args, plan):
    candidates = screen(args, plan)
    if not candidates:
        return {"reason": "no_dev8_candidate"}
    baseline = confirm(args, args.run_dir / "trial-1", "adapter-0", "baseline")
    winner = best_quality = None
    for candidate in candidates:
        directory = args.run_dir / candidate["trial"]
        scores = confirm(args, directory, candidate["adapter"], directory.name)
        if improves(scores, baseline, args):
            quality = checkpoint_quality(scores, baseline, args, baseline["file_recall"])
            # An exact tie keeps the first, predeclared learning rate.
            if best_quality is None or quality > best_quality:
                winner, best_quality = candidate, quality
    if winner is None:
        return {"reason": "no_dev16_candidate"}
    directory = args.run_dir / winner["trial"]
    return dict(reason="confirmed", trial=directory.name, lr=winner["lr"], step=winner["step"],
                manifest_sha256=data.file_digest(directory / "manifest.json"),
                adapter=winner["adapter"], adapter_sha256=data.file_digest(
                    directory / winner["adapter"] / "adapter_model.safetensors"),
                config_sha256=data.file_digest(directory / winner["adapter"] / "adapter_config.json"),
                file_k=args.file_k, top_k=args.top_k, threshold=args.threshold)


def final_test(args, selection):
    root = args.run_dir
    if (root / "final.json").exists():
        return
    directory = root / selection["trial"]
    best = read(directory / "best.json")
    adapter = directory / selection["adapter"]
    if (best["adapter"] != selection["adapter"] or best["step"] != selection["step"]
            or data.file_digest(directory / "manifest.json") != selection["manifest_sha256"]
            or data.file_digest(adapter / "adapter_model.safetensors") != selection["adapter_sha256"]
            or data.file_digest(adapter / "adapter_config.json") != selection["config_sha256"]):
        raise ValueError("The selected checkpoint changed after confirmation")
    predictions = root / "predictions.jsonl"
    if not predictions.exists():
        print(f"Final prediction: {selection['trial']} {selection['adapter']}", flush=True)
        predict_final(argparse.Namespace(**(vars(args) | dict(run_dir=directory, predictions=predictions))))
    # The official scorer writes to this exclusive receipt. A restart can publish a completed
    # receipt after a crash without ever launching the scorer a second time.
    pending = root / "final-scoring.pending"
    if not pending.exists():
        print("Scoring the sealed predictions on the fixed final set", flush=True)
        with pending.open("x", encoding="utf-8") as out:
            score_final_predictions(args.holdout_dir, predictions, selection["top_k"], stdout=out)
            out.flush()
            os.fsync(out.fileno())
    try:
        result = read(pending)
        if result["top_k"] != selection["top_k"] or not 0 <= result["macro_location_recall_at_k"] <= 1:
            raise ValueError("Invalid final score")
    except (ValueError, KeyError, TypeError) as error:
        raise RuntimeError("Final scoring started but its receipt is incomplete; preserving predictions and receipt") from error
    os.replace(pending, root / "final.json")


def run_experiment(args):
    root = args.run_dir
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = plan_for(args)
        plan_file = root / "experiment.json"
        if plan_file.is_file():
            if read(plan_file) != plan:
                raise ValueError("Existing experiment plan differs from the requested settings")
        else:
            if any(p.name != ".experiment.lock" for p in root.iterdir()):
                raise ValueError("Use a new directory or a directory containing an experiment plan")
            save_json(plan_file, plan)
        if not (root / "COMPLETE").exists():
            frozen = root / "selection.json"
            if not frozen.exists():
                save_json(frozen, choose(args, plan))
            selection = read(frozen)
            confirmed = selection["reason"] == "confirmed"
            if confirmed:
                final_test(args, selection)
            steps = sum(read(root / f"trial-{i}" / "COMPLETE")["steps"]
                        for i in range(1, len(plan["learning_rates"]) + 1))
            receipt = dict(steps=steps, reason=selection["reason"], best_step=selection.get("step"),
                           final_evaluation="scored" if confirmed else "withheld")
            save_json(root / "COMPLETE", receipt)
        print(json.dumps(read(root / "COMPLETE")), flush=True)
    return root
