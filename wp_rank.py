"""Shared closed-choice Qwen ranker and development metrics for archived review cases."""
import math
import zlib
from collections import Counter

from wp_data import sha


PROMPTS = {
    "file": "Review the PHP source. Is this file a candidate for a security-related correction?",
    "function": "Review the named PHP function. Does this implementation warrant a security correction?",
}


class Ranker:
    def __init__(self, model, tokenizer, max_length, max_windows):
        self.model, self.tokenizer = model, tokenizer
        self.max_length, self.max_windows = max_length, max_windows
        choices = [self.tokens(s) for s in ("0", "1")]
        if any(len(x) != 1 for x in choices) or choices[0] == choices[1]:
            raise ValueError("The tokenizer must encode 0 and 1 as distinct single tokens")
        self.no, self.yes = choices[0][0], choices[1][0]
        self.suffix = self.tokens("\nEnd of source. Answer 1 for yes or 0 for no.\nAnswer:")

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False, verbose=False)

    def windows(self, task, path, symbol, code):
        prefix = self.tokens(f"{PROMPTS[task]}\nFile: {path}\nSymbol: {symbol}\nSource:\n")
        room = self.max_length - len(prefix) - len(self.suffix)
        if room < 1:
            raise ValueError(f"Path or symbol consumes the context budget: {path!r}")
        body = self.tokens(code)
        count = min(self.max_windows, max(1, math.ceil(len(body) / room)))
        last = max(0, len(body) - room)
        for i in range(count):
            start = i * last // max(1, count - 1)
            yield prefix + body[start:start + room] + self.suffix

    def margin(self, ids):
        import torch
        batch = torch.tensor([ids], device=self.model.device)
        logits = self.model(input_ids=batch, use_cache=False, logits_to_keep=1).logits[0, -1]
        return logits[self.yes].float() - logits[self.no].float()

    def __call__(self, task, path, symbol, code):
        import torch
        with torch.inference_mode():
            value = max(float(self.margin(ids)) for ids in self.windows(task, path, symbol, code))
        if not math.isfinite(value):
            raise ValueError("Non-finite model score")
        return value

    def loss(self, task, path, symbol, code, label):
        import torch
        windows = list(self.windows(task, path, symbol, code))
        best = windows[0]
        # One weak target per candidate. Backpropagate only through the maximal window.
        if len(windows) > 1:
            self.model.eval()
            with torch.no_grad():
                best = max(windows, key=lambda ids: float(self.margin(ids)))
        self.model.train()
        margin = self.margin(best)
        return torch.nn.functional.binary_cross_entropy_with_logits(margin, margin.new_tensor(float(label)))


def top(scores, k):
    return sorted(scores, key=lambda key: (-scores[key], key))[:k]


def locations(scores, selected_files, k, threshold):
    allowed = {loc: score for loc, score in scores.items() if loc[0] in selected_files and score >= threshold}
    return top(allowed, k)


def recall(predictions, truth):
    return len(set(predictions).intersection(truth)) / len(truth)


def dev_groups(db, source, seed, limit):
    groups = set()
    for label in ((1,) if source == "wisp" else (1, 0)):
        candidates = db.execute("SELECT DISTINCT slug,version FROM items WHERE split='dev' AND source=? AND label=?",
                                (source, label))
        ordered = sorted(candidates, key=lambda g: sha(f"{seed}/{g[0]}/{g[1]}"))
        groups.update(ordered[:limit] if limit else ordered)
    return sorted(groups)


def evaluate(db, scorer, *, seed, dev_cases, file_k, top_k, threshold):
    scorer.model.eval()
    totals = Counter()
    tier_support, tier_oracle, tier_hits = Counter(), Counter(), Counter()
    query = "SELECT path,symbol,label,grade,body FROM items WHERE split='dev' AND source=? AND slug=? AND version=? "
    for source in ("wisp", "variant-a"):
        for slug, version in dev_groups(db, source, seed, dev_cases):
            params = (source, slug, version)
            file_scores, touched = {}, set()
            for path, _, label, _, body in db.execute(query + "AND symbol=''", params):
                file_scores[path] = scorer("file", path, "", zlib.decompress(body).decode())
                if label == 1:
                    touched.add(path)
            selected = set(top(file_scores, file_k))
            if source == "wisp":
                totals["wisp_count"] += 1
                totals["wisp_recall"] += recall(selected, touched)
                continue
            gold = {(p, s): g for p, s, g in db.execute(
                "SELECT path,symbol,grade FROM items WHERE source=? AND slug=? AND version=? AND split='dev' AND label=1", params)}
            oracle_files = {p for p, _ in gold}
            scores = {}
            # Score candidate functions in the actual file shortlist and in the oracle files.
            # Judged negatives outside those files also contribute to the fixed-code diagnostic.
            for path, symbol, label, _, body in db.execute(query + "AND symbol!=''", params):
                if path not in selected and path not in oracle_files and label != 0:
                    continue
                score = scorer("function", path, symbol, zlib.decompress(body).decode())
                scores[path, symbol] = score
                if label == 0:
                    totals["negative_count"] += 1
                    totals["negative_flags"] += score >= threshold
            if not gold:
                continue
            predicted = locations(scores, selected, top_k, threshold)
            oracle = locations(scores, oracle_files, top_k, threshold)
            totals["cases"] += 1
            totals["files"] += recall(selected, oracle_files)
            totals["oracle"] += recall(oracle, gold)
            totals["end_to_end"] += recall(predicted, gold)
            for loc, grade in gold.items():
                tier_support[grade] += 1
                tier_oracle[grade] += loc in oracle
                tier_hits[grade] += loc in predicted
    if not totals["wisp_count"] or not totals["cases"] or not totals["negative_count"]:
        raise ValueError("Development metrics require WISP file labels and Variant A positive and negative cases")
    return {
        "file_recall": totals["files"] / totals["cases"],
        "wisp_changed_file_recall": totals["wisp_recall"] / totals["wisp_count"],
        "oracle_function_recall": totals["oracle"] / totals["cases"],
        "end_to_end_recall": totals["end_to_end"] / totals["cases"],
        "patched_flag_rate": totals["negative_flags"] / totals["negative_count"],
        "patched_support": totals["negative_count"], "positive_releases": totals["cases"],
        "wisp_releases": totals["wisp_count"],
        "by_confidence": {g: {"support": tier_support[g],
                              "oracle_recall": tier_oracle[g] / tier_support[g] if tier_support[g] else None,
                              "end_to_end_recall": tier_hits[g] / tier_support[g] if tier_support[g] else None}
                          for g in ("HIGH", "MEDIUM")},
    }
