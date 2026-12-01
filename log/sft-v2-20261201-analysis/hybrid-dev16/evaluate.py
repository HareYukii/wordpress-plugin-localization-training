"""Offline, fixed dev16 evaluation. Use the verified release environment and database."""
import gc
import hashlib
import json
import os
import sqlite3
import sys
import zlib
from collections import Counter
from pathlib import Path

root = Path("/workspace/wp-review")
release = root / "releases/sft-v2"
sys.path.insert(0, str(release))

import torch
import train_v2 as t
from sft_v2_eval import parse_answer
from wp_rank import Ranker, dev_groups, evaluate, locations, top

out = root / "runs/hybrid-dev16-20261201"
manifest = t.read(root / "runs/sft-v2/manifest.json")
first = t.stage_one_adapter(None)
second = root / "runs/sft-v2/lr-5e-4/epoch-2"
db_file = Path("/tmp/wp-hybrid-dev16.sqlite")
candidate_hash = "59c965612ccf7a9e6a2a81b2fcb48c40c9033d039e58d880678406d0f0ce21c7"


def write_json(name, obj):
    t.save_json(out / name, obj)


def rows(db, group, kind):
    op = "=" if kind == "file" else "!="
    return db.execute(f"SELECT path,symbol,label,body FROM items WHERE split='dev' AND source='variant-a' AND slug=? AND version=? AND symbol {op} ''", group)


class RecordedScores:
    def __init__(self, ranker):
        self.ranker = ranker
        self.model = ranker.model
        self.scores = {}
        self.calls = 0

    def __call__(self, task, path, symbol, body):
        key = (task, path, symbol, hashlib.sha256(body.encode()).digest())
        if key not in self.scores:
            self.scores[key] = self.ranker(task, path, symbol, body)
        self.calls += 1
        if self.calls % 400 == 0:
            print("ranked", self.calls, "unique", len(self.scores), flush=True)
        return self.scores[key]

    def lookup(self, task, path, symbol, compressed):
        return self.scores[task, path, symbol, hashlib.sha256(zlib.decompress(compressed)).digest()]


def collect_selected(db, scorer, cfg):
    chosen = []
    for slug, version in dev_groups(db, "variant-a", cfg["seed"], 16):
        group = (slug, version)
        files = {p: scorer.lookup("file", p, s, body) for p, s, _, body in rows(db, group, "file")}
        shortlist = set(top(files, cfg["file_k"]))
        candidates = {(p, s): (label, body) for p, s, label, body in rows(db, group, "function") if p in shortlist}
        scores = {loc: scorer.lookup("function", *loc, row[1]) for loc, row in candidates.items()}
        for path, symbol in locations(scores, shortlist, cfg["top_k"], cfg["threshold"]):
            label, blob = candidates[path, symbol]
            body = zlib.decompress(blob).decode()
            file_blob = db.execute("SELECT body FROM items WHERE source='variant-a' AND split='dev' AND slug=? AND version=? AND path=? AND symbol=''", (*group, path)).fetchone()[0]
            file_text = zlib.decompress(file_blob).decode()
            start = file_text.index(body)
            if file_text.find(body, start + 1) >= 0:
                raise ValueError("Ambiguous source line offset")
            line = file_text.count("\n", 0, start) + 1
            case = hashlib.sha256(json.dumps([slug,version,path,symbol]).encode()).hexdigest()[:16]
            chosen.append(dict(id=case, slug=slug, version=version, path=path, symbol=symbol, truth=label,
                               line=line, body=body, margin=scores[path,symbol]))
    return chosen


def generate(model, tokenizer, selected):
    system = next(iter(t.read_rows(t.DATA / "dev_inputs.jsonl")))["messages"][0]
    gold = {(g["source"]["slug"], g["source"]["version"], g["source"]["path"], g["source"]["symbol"]): g for g in t.read_rows(t.DATA / "dev_gold.jsonl")}
    answers = []
    for c in selected:
        lines = c["body"].split("\n")
        numbered = "\n".join(f"{n} {s}" for n,s in enumerate(lines,c["line"]))
        user = f"File: {c['path']}\nFunction: {c['symbol']}\n{numbered}"
        prompt = t.chat_tokens(tokenizer, [system, dict(role="user",content=user)], prompt=True)
        response, = t.generate_answers(model, tokenizer, {c["id"]:prompt}, manifest["max_new_tokens"])
        label, valid = parse_answer(response["answer"])
        citations = [e["lines"] for e in json.loads(response["answer"])["evidence"]] if valid else []
        in_range = bool(citations) and all(ls and all(c["line"] <= n < c["line"]+len(lines) for n in ls) for ls in citations)
        g = gold.get((c["slug"],c["version"],c["path"],c["symbol"]))
        overlap = g["id"] if g and g["source"]["function_sha256"] == hashlib.sha256(c["body"].encode()).hexdigest() else None
        answers.append({**{k:v for k,v in c.items() if k!="body"}, **response, "label":label, "valid":valid, "cites_in_range":in_range, "gold_id":overlap})
        print("explained",len(answers),"/",len(selected),flush=True)
    return answers


def main():
    out.mkdir(parents=True, exist_ok=True)
    if t.file_digest(db_file) != manifest["stage1"]["data_sha256"] or t.file_digest(second/"adapter_model.safetensors") != candidate_hash:
        raise ValueError("Database or selected adapter digest mismatch")
    if t.file_digest(second/"adapter_config.json") != manifest["initial_config_sha256"]:
        raise ValueError("Adapter configuration mismatch")
    for name, sha in manifest["code"].items():
        if t.file_digest(release/name) != sha:
            raise ValueError(f"Release code mismatch: {name}")
    ref = t.model_reference(t.read(t.STAGE1/"reproduction/runtime.json"),root/"base-27b")
    base, tok = t.load_base(ref,"cuda",None)
    cfg = dict(manifest["stage1"]["evaluation"], dev_cases=16)
    db = sqlite3.connect(db_file.as_uri()+"?mode=ro&immutable=1",uri=True)
    groups = len(dev_groups(db,"variant-a",cfg["seed"],16))
    selection_file = out/"selected.json"
    if selection_file.is_file() and (out/"retrieval.json").is_file():
        metrics = t.read(out/"retrieval.json")
        selected = t.read(selection_file)
        for c in selected:
            blob, = db.execute("SELECT body FROM items WHERE source='variant-a' AND split='dev' AND slug=? AND version=? AND path=? AND symbol=?",
                               (c["slug"],c["version"],c["path"],c["symbol"])).fetchone()
            c["body"] = zlib.decompress(blob).decode()
    else:
        model = t.load_adapter(base,first,trainable=False).eval()
        scorer = RecordedScores(Ranker(model,tok,manifest["stage1"]["max_length"],manifest["stage1"]["max_windows"]))
        metrics = evaluate(db,scorer,**cfg)
        selected = collect_selected(db,scorer,cfg)
        write_json("retrieval.json",metrics)
        write_json("selected.json",[{k:v for k,v in c.items() if k!="body"} for c in selected])
        del scorer
        base = model.unload()
        del model
    db.close()
    if not selected or len({c["id"] for c in selected}) != len(selected):
        raise ValueError("Empty or duplicate selections")
    gc.collect()
    torch.cuda.empty_cache()
    explainer = t.load_adapter(base,second,trainable=False).eval()
    answers = generate(explainer,tok,selected)
    write_json("explanations.json",answers)
    strata = {}
    for name, value in [("positive",1),("patched",0),("unannotated",None)]:
        part = [a for a in answers if a["truth"] == value]
        strata[name] = dict(count=len(part), positive=sum(a["label"]==1 for a in part),negative=sum(a["label"]==0 for a in part),unparsed=sum(a["label"] is None for a in part))
    # An audit sample is selected by opaque ID within each stratum, independently of the answer.
    indexed = {c["id"]:c for c in selected}
    audit = []
    for value in (1,0,None):
        for a in sorted((a for a in answers if a["truth"]==value),key=lambda a:a["id"])[:4]:
            c=indexed[a["id"]]
            audit.append(dict(id=c["id"],line=c["line"],body=c["body"],answer=a["answer"],truth=c["truth"]))
    write_json("audit-sample.json",audit)
    sizes = Counter(a["stop"] for a in answers)
    write_json("summary.json",dict(first=t.file_digest(first/"adapter_model.safetensors"),second=candidate_hash,
        metrics=metrics, stage_one=t.read(t.STAGE1/"dev16-trial-1.json"),selected=len(answers),
        groups=groups,
        valid=sum(a["valid"] for a in answers),cites_in_range=sum(a["cites_in_range"] for a in answers),
        gold_overlap=sum(bool(a["gold_id"]) for a in answers),stop=dict(sizes),by_annotation=strata,
        gpu=torch.cuda.get_device_name(),db_sha256=manifest["stage1"]["data_sha256"],config=cfg))
    print("COMPLETE",flush=True)


if __name__ == "__main__":
    main()
