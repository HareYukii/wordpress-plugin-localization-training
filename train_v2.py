"""Continue the selected stage-one LoRA on expansion-03 and compare six SFT checkpoints.

python train_v2.py --run-dir /workspace/wp-review/runs/sft-v2 --stop-pod-on-complete
python train_v2.py --mode check --tokenizer-dir /path/to/pinned/tokenizer

run overlaps Astra evaluation with training. train only saves local predictions;
judge can grade those later on a CPU. Rerun with the same directory to resume.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from sft_v2_eval import AtomicFactJudge, JUDGE_MODEL, index_cases, read, read_rows, save_report
from sft_v2_storage import checkpoint_directory, run_lock, save_json
from train import ROOT as POD_ROOT
from train import current_stoppable_pod, load_base, runpod_action
from wp_data import file_digest
from wp_rank import Ranker, evaluate


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets/sft_v2/expansion-03"
STAGE1 = ROOT / "log/staged-20261129-final"
PLAN = ROOT / "tasks/plan.md"
RATES = (("lr-1e-4", 1e-4), ("lr-5e-4", 5e-4))
EPOCHS = 4
EVAL_EPOCHS = (2, 3, 4)
ACCUMULATION = 4
SEED = 42


@dataclass
class Corpus:
    training: list
    train_gold: list
    dev: dict
    gold: dict
    hashes: dict


def load_corpus(directory):
    names = ("train.jsonl", "train_gold.jsonl", "dev_inputs.jsonl", "dev_gold.jsonl")
    checksum_lines = (directory / "SHA256SUMS").read_text().splitlines()
    sums = {name: digest for digest, name in (line.split() for line in checksum_lines)}
    hashes = {name: file_digest(directory / name) for name in names}
    if any(value != sums[name] for name, value in hashes.items()):
        raise ValueError("Dataset contents differ from SHA256SUMS")
    training, train_gold, inputs, reference = (read_rows(directory / name) for name in names)
    train_index = index_cases(train_gold)
    dev, gold = index_cases(inputs), index_cases(reference)
    ordered = sorted(train_gold, key=lambda row: row["train_line"])
    if (not training or not dev or dev.keys() != gold.keys() or train_index.keys() & dev.keys()
            or [r["train_line"] for r in ordered] != list(range(1, len(training) + 1))):
        raise ValueError("Invalid training line numbers, development join or split overlap")
    for field in ("slug", "function_sha256", "cve"):
        used = {r["source"].get(field) for r in ordered}
        held = {r["source"].get(field) for r in reference}
        if (used & held) - {"", None}:
            raise ValueError(f"Train/dev overlap in {field}")
    for row, ref in zip(training, ordered, strict=True):
        messages = row["messages"]
        if ([m["role"] for m in messages] != ["system", "user", "assistant"]
                or json.loads(messages[-1]["content"]) != ref["reference_answer"]):
            raise ValueError(f"Invalid training conversation/answer at line {ref['train_line']}")
    for case_id, row in dev.items():
        if [m["role"] for m in row["messages"]] != ["system", "user"]:
            raise ValueError(f"Unexpected development input roles in {case_id}")
    for row in [*ordered, *reference]:
        facts = [f["fact_id"] for f in row["atomic_facts"] if f["required"]]
        label = row["reference_answer"]["label"]
        if not facts or len(facts) != len(set(facts)) or type(label) is not int or label not in (0, 1):
            raise ValueError(f"Invalid facts or label in {row['id']}")
    return Corpus(training, ordered, dev, gold, hashes)


def grade_references(corpus, path):
    if path is None:
        return corpus.gold
    revised = index_cases(read_rows(path))
    if revised.keys() != corpus.gold.keys():
        raise ValueError("Revised facts must cover the same development cases")
    for key, row in revised.items():
        if {k: v for k, v in row.items() if k != "atomic_facts"} != {
                k: v for k, v in corpus.gold[key].items() if k != "atomic_facts"}:
            raise ValueError(f"Only atomic_facts may change in {key}")
        facts = [f for f in row["atomic_facts"] if f["required"]]
        if not facts or len({f["fact_id"] for f in facts}) != len(facts) or not all(f["statement"] for f in facts):
            raise ValueError(f"Invalid revised reference facts in {key}")
    return revised


def stage_one_adapter(directory):
    selection = read(STAGE1 / "selection.json")
    relative = Path(selection["trial"]) / selection["adapter"]
    if directory is None:
        local = ROOT / "chekpoint/staged-20261129/hourly"
        choices = [STAGE1 / relative, POD_ROOT / "runs/staged-20261129" / relative,
                   *(path / relative for path in sorted(local.glob("*"), reverse=True))]
        directory = next((p for p in choices if (p / "adapter_model.safetensors").is_file()), None)
    if directory is None:
        raise FileNotFoundError(f"Supply --adapter-dir pointing to the stage-one {relative} directory")
    for name, key in (("adapter_config.json", "config_sha256"), ("adapter_model.safetensors", "adapter_sha256")):
        if file_digest(directory / name) != selection[key]:
            raise ValueError(f"Selected stage-one adapter checksum mismatch: {directory / name}")
    return directory.resolve()


def model_reference(runtime, local, *, tokenizer_only=False):
    files = runtime["base_file_revisions"]
    revisions = {entry["revision"] for entry in files.values()}
    if len(revisions) != 1:
        raise ValueError("Stage-one files have mixed Hub revisions")
    if local is None:
        return {"model": runtime["base_model"], "revision": revisions.pop()}
    # Hub small-file ETags are Git blob IDs; weights and tokenizer.json use SHA-256.
    for name, info in files.items():
        if tokenizer_only and name not in ("config.json", "chat_template.jinja", "tokenizer_config.json", "tokenizer.json"):
            continue
        if name in ("crc32.txt", "preprocessor_config.json", "video_preprocessor_config.json"):
            continue
        path = local / name
        expected = info["etag"]
        if len(expected) == 64:
            actual = file_digest(path)
        else:
            raw = path.read_bytes()
            actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if actual != expected:
            raise ValueError(f"Local file differs from the recorded base revision: {path}")
    return {"model": str(local.resolve()), "revision": None}


def chat_tokens(tokenizer, messages, *, prompt):
    return tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                         add_generation_prompt=prompt, enable_thinking=False, truncation=False)


@dataclass
class Example:
    case_id: str
    ids: list
    start: int

    @property
    def target_count(self):
        return len(self.ids) - self.start


def encode_training(tokenizer, messages, case_id):
    prompt = chat_tokens(tokenizer, messages[:-1], prompt=True)
    full = chat_tokens(tokenizer, messages, prompt=False)
    if not prompt or full[:len(prompt)] != prompt:
        raise ValueError(f"{case_id}: training prefix differs from the inference prompt")
    eos = tokenizer.eos_token_id
    if eos is None or eos not in full[len(prompt):]:
        raise ValueError(f"{case_id}: missing assistant end-of-turn token")
    end = full.index(eos, len(prompt))
    decoded = tokenizer.decode(full[len(prompt):end], skip_special_tokens=False,
                               clean_up_tokenization_spaces=False)
    if decoded != messages[-1]["content"] or end == len(prompt):
        raise ValueError(f"{case_id}: supervised tokens do not reproduce the complete reference answer")
    return Example(case_id, full[:end + 1], len(prompt))


def prepare_tokens(tokenizer, corpus, max_length, max_new_tokens):
    examples = [encode_training(tokenizer, row["messages"], ref["id"])
                for row, ref in zip(corpus.training, corpus.train_gold, strict=True)]
    dev = {key: chat_tokens(tokenizer, row["messages"], prompt=True) for key, row in corpus.dev.items()}
    longest = max(examples, key=lambda e: len(e.ids))
    dev_length = max(map(len, dev.values()))
    limit = min(tokenizer.model_max_length, max_length or tokenizer.model_max_length)
    if max(len(longest.ids), dev_length + max_new_tokens) > limit:
        raise ValueError(f"Context limit {limit}: train needs {len(longest.ids)}, "
                         f"development generation reserves {dev_length + max_new_tokens}; no truncation is applied")
    lengths = dict(training=len(examples), development=len(dev), longest_train_id=longest.case_id,
                   max_train_tokens=len(longest.ids), max_answer_tokens_including_eos=max(e.target_count for e in examples),
                   max_dev_prompt_tokens=dev_length, total_train_tokens=sum(len(e.ids) for e in examples),
                   total_supervised_tokens=sum(e.target_count for e in examples))
    return examples, dev, lengths


def update_lr(peak, step, total):
    """One-based optimizer step. The first real update already has nonzero LR."""
    warmup = math.ceil(total * .1)
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total + 1 - warmup)
    return peak * (1 + math.cos(math.pi * progress)) / 2


def answer_loss(model, example):
    """Summed causal CE on answer + EOS, without materializing vocabulary logits for the prompt."""
    import torch

    ids = torch.tensor([example.ids], device=model.device)
    # Logit at start-1 predicts the first answer token. The last input predicts EOS.
    logits = model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=example.target_count).logits
    return torch.nn.functional.cross_entropy(logits[0].float(), ids[0, example.start:], reduction="sum")


def train_epoch(model, optimizer, examples, epoch, peak):
    import torch

    model.train()
    order = list(examples)
    random.Random(SEED + epoch - 1).shuffle(order)
    steps = math.ceil(len(order) / ACCUMULATION)
    params = [p for p in model.parameters() if p.requires_grad]
    device = model.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    updates = []
    for offset in range(0, len(order), ACCUMULATION):
        group = order[offset:offset + ACCUMULATION]
        step = (epoch - 1) * steps + len(updates) + 1
        lr = update_lr(peak, step, EPOCHS * steps)
        for block in optimizer.param_groups:
            block["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        targets = sum(e.target_count for e in group)
        mean_loss = 0.
        for example in group:
            loss = answer_loss(model, example) / targets
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {step}, case {example.case_id}")
            loss.backward()
            mean_loss += loss.detach().item()
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
        if step == 1:
            if norm == 0:
                raise RuntimeError("The first batch produced no adapter gradient")
            before = [p.detach().clone() for p in params]
        optimizer.step()
        if step == 1:
            if not any(not torch.equal(old, p) for old, p in zip(before, params)):
                raise RuntimeError("The first optimizer update did not change the adapter")
            del before
        updates.append(dict(step=step, lr=lr, loss=mean_loss, grad_norm=norm, cases=[e.case_id for e in group],
                            supervised_tokens=targets, input_tokens=sum(len(e.ids) for e in group)))
        print(f"peak_lr={peak:g} epoch={epoch} step={step} lr={lr:.3g} loss={mean_loss:.4f}", flush=True)
    return dict(epoch=epoch, step=updates[-1]["step"], elapsed_seconds=time.monotonic() - started,
                peak_vram_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                updates=updates)


def generate_answers(model, tokenizer, prompts, max_new_tokens):
    import torch
    from transformers import GenerationConfig

    model.eval()
    endings = model.generation_config.eos_token_id
    endings = {endings} if isinstance(endings, int) else set(endings or [])
    endings.add(tokenizer.eos_token_id)
    config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True, max_new_tokens=max_new_tokens,
                              eos_token_id=sorted(endings), pad_token_id=tokenizer.pad_token_id)
    answers = []
    with torch.inference_mode():
        for case_id, prompt in prompts.items():
            ids = torch.tensor([prompt], device=model.device)
            output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config)
            new = output[0, len(prompt):].tolist()
            ended = bool(new and new[-1] in endings)
            text = tokenizer.decode(new[:-1] if ended else new, clean_up_tokenization_spaces=False)
            answers.append(dict(id=case_id, answer=text, generated_tokens=len(new),
                                stop="eos" if ended else "length"))
    return answers


def binary_baseline(model, tokenizer, inputs, stage1):
    ranker = Ranker(model.eval(), tokenizer, stage1["max_length"], stage1["max_windows"])
    decisions = []
    for case_id, row in inputs.items():
        # Use the displayed target function (without context snippets) with the legacy prompt.
        target = row["messages"][-1]["content"].split("\nFile:", 1)[0]
        path, symbol, numbered = target.split("\n", 2)
        if not path.startswith("File: ") or not symbol.startswith("Function: "):
            raise ValueError(f"Unknown function header in {case_id}")
        body = re.sub(r"(?m)^\d+ ", "", numbered.strip("\n"))
        margin = ranker("function", path.removeprefix("File: "), symbol.removeprefix("Function: "), body)
        decisions.append(dict(id=case_id, margin=margin, label=int(margin >= stage1["evaluation"]["threshold"])))
    return decisions


def load_adapter(base, directory, *, trainable):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    model = PeftModel.from_pretrained(base, str(directory), is_trainable=trainable, local_files_only=True)
    saved = load_file(str(directory / "adapter_model.safetensors"))
    loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
    if saved.keys() != loaded.keys() or any(not torch.equal(value.cpu(), saved[key]) for key, value in loaded.items()):
        raise ValueError(f"Loaded LoRA tensors do not match {directory}")
    return model


def checkpoint_names():
    return [f"{trial}/epoch-{epoch}" for trial, _ in RATES for epoch in EVAL_EPOCHS]


def checkpoint_ready(directory, manifest, filename):
    if manifest.get("protocol", 1) < 2:
        return (directory / filename).is_file()
    if not (directory / "COMPLETE").is_file():
        return False
    if not (directory / filename).is_file():
        raise ValueError(f"Published checkpoint is missing {filename}: {directory}")
    return True


def train_trial(args, corpus, manifest, ref, initial_adapter, trial, peak, on_ready):
    import torch
    from transformers import set_seed

    root = args.run_dir
    trial_dir = root / trial
    trial_dir.mkdir(exist_ok=True)
    completed = 0
    for epoch in range(1, EPOCHS + 1):
        checkpoint = trial_dir / f"epoch-{epoch}"
        if not checkpoint_ready(checkpoint, manifest, "training.json"):
            break
        required = ["optimizer.pt", "adapter_model.safetensors", "adapter_config.json"]
        if epoch in EVAL_EPOCHS:
            required.append("predictions.json")
        if (read(checkpoint / "training.json")["epoch"] != epoch
                or not all((checkpoint / f).is_file() for f in required)):
            raise ValueError(f"Incomplete checkpoint: {checkpoint}")
        completed = epoch
        if epoch in EVAL_EPOCHS:
            on_ready(f"{trial}/epoch-{epoch}")
    baseline = root / "baseline"
    baseline_ready = checkpoint_ready(baseline, manifest, "predictions.json")
    if completed and not baseline_ready:
        raise ValueError("Saved epochs exist but the original baseline predictions are missing")
    if completed == EPOCHS:
        return
    set_seed(SEED)
    base, tokenizer = load_base(ref, args.device, args.cache_dir)
    examples, prompts, lengths = prepare_tokens(tokenizer, corpus, args.max_length, args.max_new_tokens)
    lengths_file = root / "lengths.json"
    if lengths_file.exists() and lengths != read(lengths_file):
        raise ValueError("Encoding differs from the previous run")
    save_json(lengths_file, lengths)
    print(json.dumps(lengths), flush=True)
    base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    last = trial_dir / f"epoch-{completed}" if completed else initial_adapter
    model = load_adapter(base, last, trainable=True)
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    expected = manifest["stage1"]["trainable_parameters"]
    if (not params or any(".lora_" not in n for n in params)
            or sum(p.numel() for p in params.values()) != expected):
        raise ValueError("Trainable parameters differ from the stage-one LoRA")
    optimizer = torch.optim.AdamW(list(params.values()), lr=peak, weight_decay=.01)
    if completed:
        optimizer.load_state_dict(torch.load(last / "optimizer.pt", map_location="cpu", weights_only=True))
    if not baseline_ready:
        if trial != RATES[0][0]:
            raise ValueError("Cannot regenerate a missing baseline from trained weights")
        with checkpoint_directory(baseline) as pending:
            save_json(pending / "binary.json", binary_baseline(model, tokenizer, corpus.dev, manifest["stage1"]))
            save_json(pending / "predictions.json", generate_answers(model, tokenizer, prompts, args.max_new_tokens))
        on_ready("baseline")
    for epoch in range(completed + 1, EPOCHS + 1):
        # Epoch seeds reproduce dropout/order on resume. The optimizer step determines the schedule.
        set_seed(SEED + epoch - 1)
        stats = train_epoch(model, optimizer, examples, epoch, peak)
        name = f"{trial}/epoch-{epoch}"
        with checkpoint_directory(root / name) as pending:
            model.save_pretrained(pending, save_embedding_layers=False)
            torch.save(optimizer.state_dict(), pending / "optimizer.pt")
            if epoch in EVAL_EPOCHS:
                started = time.monotonic()
                save_json(pending / "predictions.json", generate_answers(model, tokenizer, prompts, args.max_new_tokens))
                stats["generation_seconds"] = time.monotonic() - started
            save_json(pending / "training.json", stats)
        if epoch in EVAL_EPOCHS:
            on_ready(name)


def new_manifest(args, corpus, runtime, selection):
    plan = PLAN.read_text(encoding="utf-8")
    heading = "## GPT-6.2 Astra 평가용 시스템 프롬프트"
    section = plan.partition(heading)[2].partition("\n## ")[0]
    block = re.search(r"^```text\n(.*?)\n```$", section, flags=re.M | re.S)
    if not block:
        raise ValueError(f"Missing Astra system prompt in {PLAN}")
    stage1 = STAGE1 / selection["trial"] / "manifest.json"
    if file_digest(stage1) != selection["manifest_sha256"]:
        raise ValueError("Stage-one manifest differs from the selection record")
    packages = ["torch", "transformers", "peft", "accelerate", "safetensors"]
    if args.device == "cuda":
        packages.append("bitsandbytes")
    return dict(protocol=2, base=model_reference(runtime, None), initial_adapter_sha256=selection["adapter_sha256"],
                initial_config_sha256=selection["config_sha256"], stage1=read(stage1), data=corpus.hashes,
                rates=dict(RATES), epochs=EPOCHS, eval_epochs=list(EVAL_EPOCHS), seed=SEED,
                microbatch=1, accumulation=ACCUMULATION, warmup=.1, scheduler="cosine", weight_decay=.01,
                max_grad_norm=1., packing=False, enable_thinking=False, train_device=args.device,
                max_length=args.max_length, max_new_tokens=args.max_new_tokens, do_sample=False,
                judge_model=JUDGE_MODEL, judge_prompt=block[1],
                packages={pkg: version(pkg) for pkg in packages},
                code={f: file_digest(ROOT / f) for f in ("train_v2.py", "sft_v2_eval.py", "sft_v2_storage.py",
                                                         "train.py", "wp_data.py", "wp_rank.py")})


def retention(args, manifest, selected, adapter, ref):
    directory = args.run_dir
    stage1 = manifest["stage1"]
    if file_digest(args.stage1_db) != stage1["data_sha256"]:
        raise ValueError("--stage1-db differs from the fixed stage-one database")
    base, tokenizer = load_base(ref, args.device, args.cache_dir)
    scorer = Ranker(load_adapter(base, adapter, trainable=False).eval(), tokenizer,
                    stage1["max_length"], stage1["max_windows"])
    # This frozen database was verified above. Immutable mode avoids SQLite locks on the object mount.
    with closing(sqlite3.connect(args.stage1_db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        scores = evaluate(db, scorer, **(stage1["evaluation"] | {"dev_cases": 16}))
    save_json(directory / "retention.json", dict(candidate=selected, scores=scores,
              stage_one=read(STAGE1 / "dev16-trial-1.json")))


def experiment(args, corpus, runtime):
    run = args.run_dir
    training = args.mode in ("run", "train")
    grading = args.mode in ("run", "judge")
    manifest_file = run / "manifest.json"
    if training:
        selection = read(STAGE1 / "selection.json")
        initial_adapter = stage_one_adapter(args.adapter_dir)
        manifest = new_manifest(args, corpus, runtime, selection)
        if manifest_file.exists():
            if read(manifest_file) != manifest:
                raise ValueError("Run configuration changed. Resume with matching settings or use another --run-dir.")
        elif any(p.name != ".lock" for p in run.iterdir()):
            raise ValueError("New runs require an empty directory")
        else:
            save_json(manifest_file, manifest)
        ref = model_reference(runtime, args.base_dir)
    else:
        manifest = read(manifest_file)
        if corpus.hashes != manifest["data"]:
            raise ValueError("Run dataset differs; use --dev-gold to supply corrected development facts")
    names = checkpoint_names()
    if args.mode == "retention":
        selected = read(run / "selection.json")["selected"]
        if selected not in ["baseline", *names]:
            raise ValueError("A completed selection is needed for retention evaluation")
        adapter = stage_one_adapter(args.adapter_dir) if selected == "baseline" else run / selected
        retention(args, manifest, selected, adapter, model_reference(runtime, args.base_dir))
        return
    gold = grade_references(corpus, args.dev_gold)
    if args.mode == "judge":
        missing = [name for name in ["baseline", *names]
                   if not checkpoint_ready(run / name, manifest, "predictions.json")]
        if missing:
            raise FileNotFoundError(f"Missing development predictions for {', '.join(missing)}")
    if grading:
        judge = AtomicFactJudge(run, manifest["judge_prompt"])
    jobs = {}
    # One CPU worker can grade saved predictions while the GPU continues with its next epoch.
    with ThreadPoolExecutor(max_workers=1) as worker:
        calibration = worker.submit(judge.calibrate, corpus.training, corpus.train_gold) if grading else None
        grading_error = None

        def grade(name):
            nonlocal grading_error
            if grading_error is not None:
                return None
            try:
                if not calibration.result():
                    raise RuntimeError("Judge calibration needs review; see calibration.json")
                return judge.checkpoint(name, corpus.dev, gold)
            except Exception as error:
                # A billing/network error must not interrupt or repeatedly bill the training job.
                grading_error = error
                print(f"Astra grading paused at {name}: {error}. Saved training outputs remain resumable.", flush=True)
                return None

        def on_ready(name):
            if grading:
                jobs[name] = worker.submit(grade, name)

        if training:
            if checkpoint_ready(run / "baseline", manifest, "predictions.json"):
                on_ready("baseline")
            for trial, peak in RATES:
                train_trial(args, corpus, manifest, ref, initial_adapter, trial, peak, on_ready)
                gc.collect()
            print("Saved baseline and six candidate prediction sets.", flush=True)
        else:
            for name in ["baseline", *names]:
                on_ready(name)
        if grading:
            cases = {name: job.result() for name, job in jobs.items()}
    if grading:
        if grading_error is not None:
            raise RuntimeError("Grading incomplete. Resume with --mode judge after resolving the error.") from grading_error
        result = save_report(run, cases, names, corpus.dev, gold)
        print(f"Evaluation {result['status']}; selected={result['selected']}", flush=True)
        if result["status"] == "needs_review":
            raise RuntimeError("Unresolved judgments; inspect selection.json and the per-case receipts")
        if args.stage1_db:
            selected = result["selected"]
            adapter = stage_one_adapter(args.adapter_dir) if selected == "baseline" else run / selected
            retention(args, manifest, selected, adapter, ref if training else model_reference(runtime, args.base_dir))
        else:
            print("For the separate dev16 retention scores, use --mode retention --stage1-db PATH.", flush=True)


def main():
    run_root = POD_ROOT if POD_ROOT.is_dir() else ROOT
    mounted_base = POD_ROOT / "base-27b"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("run", "check", "train", "judge", "retention"), default="run",
                        help="run trains and grades; check verifies data and token boundaries without loading weights")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--run-dir", type=Path, default=run_root / "runs/sft-v2")
    parser.add_argument("--base-dir", type=Path, default=mounted_base if mounted_base.is_dir() else None,
                        help="Local base (default: mounted base-27b when present, otherwise the pinned Hub revision)")
    parser.add_argument("--adapter-dir", type=Path, help="Directory containing the selected adapter-80 files")
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face cache")
    parser.add_argument("--tokenizer-dir", type=Path, help="Pinned tokenizer/config files for check mode")
    parser.add_argument("--max-length", type=int, help="Optional lower context cap; overlong examples raise an error")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="CUDA NF4 or CPU FP32")
    parser.add_argument("--dev-gold", type=Path, help="Revised dev_gold.jsonl for regrading saved outputs in judge mode")
    parser.add_argument("--stage1-db", type=Path, help="Original train.sqlite for the optional fixed dev16 comparison")
    parser.add_argument("--stop-pod-on-complete", action="store_true",
                        help="Request a stop of the current Runpod Pod after run or train finishes successfully")
    args = parser.parse_args()
    if args.stop_pod_on_complete and args.mode not in ("train", "run"):
        parser.error("--stop-pod-on-complete requires --mode run or train")
    if args.max_new_tokens < 1 or (args.max_length is not None and args.max_length < 1):
        parser.error("Token limits must be positive")
    if (args.tokenizer_dir and args.mode != "check") or (args.dev_gold and args.mode != "judge"):
        parser.error("--tokenizer-dir applies to check; --dev-gold applies to judge")
    if args.mode == "retention" and not args.stage1_db:
        parser.error("retention requires --stage1-db")
    if args.mode == "run" and not os.environ.get("OPENAI_API_KEY"):
        parser.error("run uses OPENAI_API_KEY; use --mode train to save predictions for later grading")
    corpus = load_corpus(args.data_dir)
    runtime = read(STAGE1 / "reproduction/runtime.json")
    if args.mode == "check":
        from transformers import AutoTokenizer
        ref = model_reference(runtime, args.tokenizer_dir or args.base_dir, tokenizer_only=True)
        tokenizer = AutoTokenizer.from_pretrained(ref["model"], revision=ref["revision"], cache_dir=args.cache_dir)
        _, _, lengths = prepare_tokens(tokenizer, corpus, args.max_length, args.max_new_tokens)
        print(json.dumps(dict(**lengths, model=ref, data_dir=str(args.data_dir), run_dir=str(args.run_dir)), indent=2))
        return
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(args.run_dir):
        pod_id = current_stoppable_pod(parser) if args.stop_pod_on_complete else None
        experiment(args, corpus, runtime)
        if pod_id:
            print(json.dumps(dict(event="training_complete", mode=args.mode, pod_id=pod_id,
                                  run_dir=str(args.run_dir.resolve()))), flush=True)
            runpod_action(pod_id, stop=True)


if __name__ == "__main__":
    main()
