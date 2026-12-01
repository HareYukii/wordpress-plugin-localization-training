"""Blind atomic-fact grading and checkpoint comparison for train_v2.py."""
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

from sft_v2_storage import save_json
from wp_data import sha


JUDGE_MODEL = "gpt-6.2-astra"
CLAIM_VERDICTS = ("supported", "contradicted", "unverified")
FACT_VERDICTS = ("covered", "missing", "contradicted", "uncertain")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def index_cases(rows):
    index = {row["id"]: row for row in rows}
    if len(index) != len(rows) or not all(re.fullmatch(r"[\w-]+", key) for key in index):
        raise ValueError("Expected distinct, nonempty case IDs")
    return index


def parse_answer(answer):
    """Return the explicit final decision and an independent JSON format diagnostic."""
    def unique_keys(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("Duplicate object keys")
        return value

    try:
        parsed = json.loads(answer, object_pairs_hook=unique_keys)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict) and type(parsed.get("label")) is int and parsed["label"] in (0, 1):
        evidence = parsed.get("evidence")
        valid = isinstance(evidence, list) and bool(evidence) and all(
            isinstance(e, dict) and all(isinstance(e.get(k), str) for k in ("type", "finding", "reason"))
            and isinstance(e.get("lines"), list) and all(type(line) is int for line in e["lines"])
            for e in evidence)
        return parsed["label"], valid
    if answer.strip() in ("0", "1"):
        return int(answer.strip()), False
    matches = set(re.findall(
        r'''(?:^|[,{])\s*["']?(?:final\s+)?(?:label|answer)["']?\s*[:=]\s*["']?([01])["']?(?=\s*[,}.\n`]|[ \t]*$)''',
        answer, flags=re.I | re.M))
    return (int(matches.pop()) if len(matches) == 1 else None), False


def judge_input(messages, answer, gold):
    return dict(code_context=messages[-1]["content"], candidate_answer=answer,
                required_facts=[{"fact_id": fact["fact_id"], "statement": fact["statement"]}
                                for fact in gold["atomic_facts"] if fact["required"]])


def object_schema(properties):
    return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)


def verdict_array(name, verdicts, **extra):
    nullable_text = {"type": ["string", "null"]}
    fields = {name: {"type": "string"}, "answer_quote": nullable_text,
              "verdict": {"type": "string", "enum": list(verdicts)}, "reason": {"type": "string"}, **extra}
    return {"type": "array", "items": object_schema(fields)}


FORMAT = dict(type="json_schema", name="atomic_facts", strict=True, schema=object_schema({
    "claims": verdict_array("claim", CLAIM_VERDICTS, code_location={"type": ["string", "null"]}),
    "required_facts": verdict_array("fact_id", FACT_VERDICTS),
}))


def validate_verdict(verdict, payload):
    """Validate semantic keys the API's output schema cannot bind to this case."""
    expected = sorted(f["fact_id"] for f in payload["required_facts"])
    if sorted(f["fact_id"] for f in verdict["required_facts"]) != expected:
        raise ValueError("Judge did not return each required fact ID exactly once")
    claims = set()
    for field, allowed in (("claims", CLAIM_VERDICTS), ("required_facts", FACT_VERDICTS)):
        for item in verdict[field]:
            if item["verdict"] not in allowed or not isinstance(item["reason"], str):
                raise ValueError("Invalid atomic-fact verdict or reason")
            quote = item["answer_quote"]
            if quote is not None and (not quote or quote not in payload["candidate_answer"]):
                raise ValueError("Judge quote does not occur verbatim in the candidate answer")
            if field == "required_facts" and item["verdict"] in ("covered", "contradicted") and not quote:
                raise ValueError("A covered or contradicted fact needs a quote from the answer")
            if field == "claims":
                claim = item["claim"].strip().casefold()
                if not quote or not claim or claim in claims:
                    raise ValueError("Unsupported claim record or duplicate claim")
                claims.add(claim)


def request_verdict(body):
    import requests

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is needed for uncached Astra judgments")
    headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    for attempt in range(3):
        response = requests.post("https://api.openai.com/v1/responses", json=body, headers=headers,
                                 timeout=(10, 120), allow_redirects=False)
        status = response.status_code
        if status == 429:
            error = response.json().get("error", {})
            if error.get("type") == "insufficient_quota" or error.get("code") in (
                    "insufficient_quota", "credit_balance_exhausted", "billing_hard_limit_reached"):
                response.raise_for_status()
        if status not in (429, 500, 502, 503, 504) or attempt == 2:
            response.raise_for_status()
            break
        time.sleep(2 ** (attempt + 1))
    reply = response.json()
    receipt = {"response_id": reply["id"], "model": reply["model"], "usage": reply.get("usage")}
    parts = [part for msg in reply.get("output", []) if msg["type"] == "message"
             for part in msg.get("content", [])]
    if any(part["type"] == "refusal" for part in parts):
        return dict(receipt, status="refusal", detail=parts)
    raw = "".join(part["text"] for part in parts if part["type"] == "output_text")
    if reply.get("status") == "completed":
        try:
            return dict(receipt, status="graded", verdict=json.loads(raw))
        except ValueError:
            pass
    return dict(receipt, status="needs_review", detail=raw, incomplete=reply.get("incomplete_details"))


class AtomicFactJudge:
    """One serial worker. Only this object sends API requests; training uses local examples."""

    def __init__(self, run, prompt):
        self.run = run
        self.prompt = prompt

    def grade(self, candidate, case_id, payload):
        body = dict(model=JUDGE_MODEL, instructions=self.prompt,
                    input=json.dumps(payload, ensure_ascii=False), store=False,
                    reasoning={"effort": "low"}, max_output_tokens=4096, text={"format": FORMAT})
        key = sha(json.dumps(body, sort_keys=True, ensure_ascii=False))
        directory = self.run / "judgments" / candidate / case_id
        directory.mkdir(parents=True, exist_ok=True)
        receipt = directory / f"{key}.json"
        if not receipt.exists():
            result = request_verdict(body)
            if result["status"] == "graded":
                try:
                    validate_verdict(result["verdict"], payload)
                except (ValueError, TypeError, KeyError) as error:
                    result.update(status="needs_review", detail=str(error))
            save_json(receipt, result)
        # A reviewed sidecar can correct a verdict without overwriting the original receipt.
        review = directory / f"{key}.review.json"
        source = review if review.exists() else receipt
        result = read(source)
        if result["status"] == "graded":
            validate_verdict(result["verdict"], payload)
        return result, str(source.relative_to(self.run))

    def calibrate(self, training, train_gold):
        # Reviewed contrasts for the same benign log-reader in the frozen training split.
        gold = next(row for row in train_gold if row["id"] == "e94db38dccf5e259")
        messages = training[gold["train_line"] - 1]["messages"][:-1]
        prefix = "The log table name combines the site's database prefix with a constant suffix."
        probes = [
            ("paraphrase", prefix + " The query always sorts newest first and requests one row.",
             {"F01": "covered", "F02": "covered"}),
            ("omission", prefix, {"F01": "covered", "F02": "missing"}),
            ("contradiction", prefix + " The query has no limit on the number of rows returned.",
             {"F01": "covered", "F02": "contradicted"}),
        ]
        checks = []
        for name, answer, expected in probes:
            result, source = self.grade("calibration", name, judge_input(messages, answer, gold))
            verdict = result.get("verdict", {})
            actual = {f["fact_id"]: f["verdict"] for f in verdict.get("required_facts", [])}
            claims = {c["verdict"] for c in verdict.get("claims", [])}
            expected_claims = {"supported", "contradicted"} if name == "contradiction" else {"supported"}
            checks.append(dict(probe=name, receipt=source, expected=expected, actual=actual,
                               passed=result["status"] == "graded" and expected == actual and claims == expected_claims))
        save_json(self.run / "calibration.json", checks)
        return all(check["passed"] for check in checks)

    def checkpoint(self, name, inputs, gold):
        answers = index_cases(read(self.run / name / "predictions.json"))
        if answers.keys() != inputs.keys() or answers.keys() != gold.keys():
            raise ValueError(f"{name}: expected one response per development case")
        cases = {}
        for case_id, row in answers.items():
            reference = gold[case_id]
            payload = judge_input(inputs[case_id]["messages"], row["answer"], reference)
            result, source = self.grade(name, case_id, payload)
            parsed_label, valid_format = parse_answer(row["answer"])
            label = result.get("reviewed_label", parsed_label)
            if label is not None and (type(label) is not int or label not in (0, 1)):
                raise ValueError(f"Invalid reviewed label in {source}")
            counts = Counter()
            if result["status"] == "graded":
                verdict = result["verdict"]
                counts.update(item["verdict"] for item in verdict["claims"])
                counts["claims"] = len(verdict["claims"])
                counts["covered"] = sum(item["verdict"] == "covered" for item in verdict["required_facts"])
            cases[case_id] = dict(label=label, gold=reference["reference_answer"]["label"],
                                  kind=reference["kind"], valid_format=valid_format, stop=row["stop"],
                                  required=len(payload["required_facts"]), **counts,
                                  judge_status=result["status"], receipt=source)
        return cases


def aggregate(cases):
    supported = sum(row.get("supported", 0) for row in cases)
    claims = sum(row.get("claims", 0) for row in cases)
    covered = sum(row.get("covered", 0) for row in cases)
    required = sum(row["required"] for row in cases)
    correct = sum(row["label"] == row["gold"] for row in cases)
    pending = sum(row["judge_status"] != "graded" for row in cases)
    precision = supported / claims if claims and not pending else None
    recall = covered / required if required and not pending else None
    # Algebraically identical to 2PR/(P+R); integer counts also handle zero coverage.
    denominator = supported * required + covered * claims
    f1 = 2 * supported * covered / denominator if denominator else 0.
    negatives = [row for row in cases if row["gold"] == 0]
    groups = {kind: [r for r in negatives if r["kind"] == kind] for kind in ("release_case", "normal_control")}
    return dict(correct=correct, cases=len(cases), accuracy=correct / len(cases),
                missing_labels=sum(r["label"] is None for r in cases),
                valid_json_answers=sum(r["valid_format"] for r in cases), length_stops=sum(r["stop"] == "length" for r in cases),
                positive_correct=sum(r["label"] == 1 and r["gold"] == 1 for r in cases),
                false_positives={k: [sum(r["label"] == 1 for r in rows), len(rows)] for k, rows in groups.items()},
                supported=supported, claims=claims, covered=covered, required=required,
                contradicted_claims=sum(r.get("contradicted", 0) for r in cases),
                unverified_claims=sum(r.get("unverified", 0) for r in cases),
                fact_precision=precision, fact_recall=recall, fact_f1=None if pending else f1, pending=pending)


def rank_results(by_candidate, candidates):
    """candidates is ordered by ascending LR then epoch (the predeclared exact-tie order)."""
    metrics = {name: aggregate(list(rows.values())) for name, rows in by_candidate.items()}
    baseline = metrics["baseline"]
    if any(m["pending"] for m in metrics.values()):
        return dict(status="needs_review", selected=None, metrics=metrics)
    eligible = [name for name in candidates if metrics[name]["correct"] >= baseline["correct"]
                and metrics[name]["fact_f1"] > baseline["fact_f1"]]
    eligible.sort(key=lambda name: -metrics[name]["fact_f1"])
    selected = eligible[0] if eligible else "baseline"
    runner = eligible[1] if len(eligible) > 1 else "baseline"
    differences = []
    if selected != "baseline":
        # Point the reviewer to cases that actually change labels or fact counts.
        for case_id, first in by_candidate[selected].items():
            other = by_candidate[runner][case_id]
            fields = ("label", "claims", "supported", "covered", "contradicted", "unverified")
            if any(first.get(key) != other.get(key) for key in fields):
                differences.append(case_id)
    return dict(status="ranked", selected=selected, eligible=eligible, comparison=runner,
                review_cases=differences, metrics=metrics)


def save_report(run, cases, names, dev, gold):
    result = rank_results(cases, names)
    result["cases"] = cases
    if result["status"] == "ranked" and len(dev) > 1:
        changes = {}
        for case_id in dev:
            subset = {name: {k: v for k, v in rows.items() if k != case_id} for name, rows in cases.items()}
            alternate = rank_results(subset, names)["selected"]
            if alternate != result["selected"]:
                changes[case_id] = alternate
        result["selection_changes_if_case_omitted"] = changes
    reports = run / "reports"
    reports.mkdir(exist_ok=True)
    reference_id = sha(json.dumps(gold, sort_keys=True, ensure_ascii=False))
    result["reference_file"] = f"reports/facts-{reference_id}.json"
    save_json(run / result["reference_file"], gold)
    review_cases = result.get("review_cases", [])
    if review_cases:
        candidates = [result["selected"], result["comparison"]]
        answers = {name: index_cases(read(run / name / "predictions.json")) for name in candidates}
        blinded, mapping = {}, {}
        for case_id in review_cases:
            order = candidates.copy()
            random.Random(case_id).shuffle(order)
            aliases = dict(zip(("A", "B"), order))
            mapping[case_id] = aliases
            submissions = {}
            for alias, name in aliases.items():
                receipt = cases[name][case_id]["receipt"]
                submissions[alias] = dict(answer=answers[name][case_id]["answer"], verdict=read(run / receipt)["verdict"])
            blinded[case_id] = dict(code_context=dev[case_id]["messages"][-1]["content"],
                                    required_facts=[f for f in gold[case_id]["atomic_facts"] if f["required"]],
                                    submissions=submissions)
        result["blind_review_file"] = "reports/review-" + sha(json.dumps(blinded, sort_keys=True)) + ".json"
        save_json(run / result["blind_review_file"], blinded)
        result["review_key"] = mapping
    save_json(reports / (sha(json.dumps(result, sort_keys=True)) + ".json"), result)
    save_json(run / "selection.json", result)
    return result
