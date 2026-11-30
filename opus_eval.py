"""Score a Claude model on the frozen WordPress localization holdout as a reference baseline.

The model sees the same whole-plugin input as the Qwen pipeline (every PHP file of the
release ZIP) and returns up to K ranked `path + function` locations. Names are restricted
to the functions and methods that tree-sitter extracts, exactly as the Qwen predictor is.

Plugins that do not fit the context budget fall back to two calls: an outline of every
file and its functions to pick files, then the full source of the picked files.

Responses are cached per case under --run-dir, so an interrupted run resumes without
paying again. The prompt is fixed before the run; do not tune it on this holdout.
"""
import argparse
import json
import sys
from pathlib import Path

from wp_data import functions, php_files

ROOT = Path(__file__).resolve().parent
HOLDOUT = ROOT / "wordpress-plugin-localization-holdout"
PRICES = {"claude-opus-4-8": (5.0, 25.0)}  # USD per 1M input / output tokens

SYSTEM = (
    "You review WordPress plugin PHP source for security defects. Each release you are given "
    "has at least one function or method that a published CVE was later fixed in. Rank the "
    "locations most likely to contain such a defect, most likely first. Use only locations "
    "from the candidate list, copying path and function exactly as written there."
)

LOCATIONS = {
    "type": "object",
    "properties": {"ranked_locations": {"type": "array", "items": {
        "type": "object",
        "properties": {"path": {"type": "string"}, "function": {"type": "string"}},
        "required": ["path", "function"], "additionalProperties": False}}},
    "required": ["ranked_locations"], "additionalProperties": False,
}
FILES = {
    "type": "object",
    "properties": {"files": {"type": "array", "items": {"type": "string"}}},
    "required": ["files"], "additionalProperties": False,
}


def load_case(archive):
    sources = php_files(archive)
    symbols = {}
    for path, code in sources.items():
        try:
            names = [name for name, _ in functions(code)]
        except Exception:  # unparsable file: still shown, but it offers no candidates
            names = []
        symbols[path] = list(dict.fromkeys(names))
    return sources, symbols


def candidate_block(symbols, paths):
    lines = [f"{p}\t{name}" for p in paths for name in symbols[p]]
    return "<candidates>\npath\tfunction\n" + "\n".join(lines) + "\n</candidates>"


def source_block(sources, paths):
    return "\n".join(f'<file path="{p}">\n{sources[p]}\n</file>' for p in paths)


def outline_block(sources, symbols):
    rows = [f"{p}\t{len(sources[p])} chars\t{', '.join(symbols[p]) or '-'}" for p in sorted(sources)]
    return "<outline>\npath\tsize\tfunctions\n" + "\n".join(rows) + "\n</outline>"


class Claude:
    def __init__(self, model, effort, max_tokens):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    def count(self, text):
        return self.client.messages.count_tokens(
            model=self.model, system=SYSTEM, messages=[{"role": "user", "content": text}]).input_tokens

    def ask(self, text, schema):
        with self.client.messages.stream(
            model=self.model, max_tokens=self.max_tokens, system=SYSTEM,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": text}],
        ) as stream:
            message = stream.get_final_message()
        if message.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"stop_reason={message.stop_reason} request_id={message._request_id}")
        body = next(b.text for b in message.content if b.type == "text")
        usage = {"input_tokens": message.usage.input_tokens, "output_tokens": message.usage.output_tokens}
        return json.loads(body), usage


class ClaudeCLI:
    """Run each request through `claude -p` so it counts against the logged-in subscription.

    API-key variables are removed from the child environment so the CLI cannot fall back to
    per-token billing. Built-in tools, MCP servers and session files are off, and the working
    directory is an empty folder so no CLAUDE.md is read.
    """

    def __init__(self, model, effort, max_tokens, binary, timeout):
        import os
        import tempfile
        self.model, self.effort, self.binary, self.timeout = model, effort, binary, timeout
        self.cwd = tempfile.mkdtemp(prefix="opus-eval-")
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")}
        self.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_tokens)

    def count(self, text):
        return (len(SYSTEM) + len(text)) // 3  # no token counter here: conservative chars/3

    def ask(self, text, schema):
        import subprocess
        command = [self.binary, "-p", "--model", self.model, "--effort", self.effort,
                   "--system-prompt", SYSTEM, "--tools", "", "--strict-mcp-config",
                   "--no-session-persistence", "--output-format", "json",
                   "--json-schema", json.dumps(schema)]
        done = subprocess.run(command, input=text, capture_output=True, text=True,
                              cwd=self.cwd, env=self.env, timeout=self.timeout)
        try:
            reply = json.loads(done.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"claude CLI exit {done.returncode}: {(done.stderr or done.stdout)[-2000:]}")
        if reply.get("is_error") or reply.get("structured_output") is None:
            raise RuntimeError(f"claude CLI {reply.get('subtype')} status={reply.get('api_error_status')} "
                               f"stop={reply.get('stop_reason')}: {str(reply.get('result'))[-2000:]}")
        used = reply.get("modelUsage", {}).get(self.model)
        if used is None:
            raise RuntimeError(f"claude CLI answered with another model: {list(reply.get('modelUsage', {}))}")
        usage = {"input_tokens": used["inputTokens"] + used["cacheReadInputTokens"] + used["cacheCreationInputTokens"],
                 "output_tokens": used["outputTokens"]}
        return reply["structured_output"], usage


def run_case(claude, sources, symbols, k, budget):
    paths = sorted(sources)
    task = f"Return at most {k} locations."
    full = f"{source_block(sources, paths)}\n\n{candidate_block(symbols, paths)}\n\n{task}"
    calls = []
    if claude.count(full) <= budget:
        result, usage = claude.ask(full, LOCATIONS)
        calls.append({"stage": "whole", **usage})
    else:
        outline = (f"{outline_block(sources, symbols)}\n\nThe full source is too large to show at once. "
                   "Choose the files whose source you need to read to find the defect, most likely first.")
        picked, usage = claude.ask(outline, FILES)
        calls.append({"stage": "outline", **usage})
        chosen, text = [], ""
        for p in picked["files"]:
            if p not in sources or p in chosen:
                continue
            trial = f"{source_block(sources, chosen + [p])}\n\n{candidate_block(symbols, chosen + [p])}\n\n{task}"
            if chosen and claude.count(trial) > budget:
                break
            chosen.append(p)
            text = trial
        if not chosen:
            raise RuntimeError("Outline stage picked no readable file")
        result, usage = claude.ask(text, LOCATIONS)
        calls.append({"stage": "selected", "files": len(chosen), **usage})
    valid = {(p, n) for p, names in symbols.items() for n in names}
    ranked, seen, dropped = [], set(), 0
    for loc in result["ranked_locations"]:
        key = (loc["path"], loc["function"])
        if key not in valid:
            dropped += 1
        elif key not in seen:
            seen.add(key)
            ranked.append({"path": key[0], "function": key[1]})
    return ranked[:k], {"calls": calls, "invalid_dropped": dropped}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs-dir", type=Path, required=True, help="holdout.py prepare --cache-dir")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--backend", default="api", choices=["api", "claude-cli"],
                   help="api: ANTHROPIC_API_KEY, billed per token. claude-cli: `claude -p` on your subscription")
    p.add_argument("--claude-bin", default="claude", help="claude CLI executable (claude-cli backend)")
    p.add_argument("--call-timeout", type=int, default=1800, help="seconds per CLI call")
    p.add_argument("--model", default="claude-opus-4-8")
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=64000)
    p.add_argument("--context-budget", type=int, default=800_000, help="input tokens per call")
    p.add_argument("--limit", type=int, default=0, help="only the first N cases (cost check)")
    p.add_argument("--estimate", action="store_true", help="count characters only; no API calls")
    args = p.parse_args()

    rows = [json.loads(l) for l in (args.inputs_dir / "inputs.jsonl").read_text().splitlines()]
    if args.limit:
        rows = rows[:args.limit]
    if args.estimate:
        total = 0
        for row in rows:
            sources, symbols = load_case(args.inputs_dir / row["archive"])
            chars = sum(map(len, sources.values()))
            total += chars
            print(f"{row['case_id']}\t{len(sources)} files\t{sum(map(len, symbols.values()))} functions\t{chars} chars")
        print(f"total {total} chars ~ {total // 3:,} tokens (rough, chars/3)")
        return

    cache = args.run_dir / "cases"
    cache.mkdir(parents=True, exist_ok=True)
    if args.backend == "claude-cli":
        claude = ClaudeCLI(args.model, args.effort, args.max_tokens, args.claude_bin, args.call_timeout)
    else:
        claude = Claude(args.model, args.effort, args.max_tokens)
    for i, row in enumerate(rows, 1):
        out = cache / f"{row['case_id']}.json"
        if out.exists():
            continue
        sources, symbols = load_case(args.inputs_dir / row["archive"])
        ranked, meta = run_case(claude, sources, symbols, args.top_k, args.context_budget)
        out.write_text(json.dumps({"case_id": row["case_id"], "ranked_locations": ranked, **meta}))
        print(f"[{i}/{len(rows)}] {row['case_id']} {meta}", flush=True)

    usage_in = usage_out = 0
    lines = []
    for row in rows:
        saved = json.loads((cache / f"{row['case_id']}.json").read_text())
        lines.append(json.dumps({"case_id": saved["case_id"], "ranked_locations": saved["ranked_locations"]}))
        usage_in += sum(c["input_tokens"] for c in saved["calls"])
        usage_out += sum(c["output_tokens"] for c in saved["calls"])
    (args.run_dir / "predictions.jsonl").write_text("\n".join(lines) + "\n")
    price_in, price_out = PRICES.get(args.model, (0.0, 0.0))
    summary = {"model": args.model, "backend": args.backend, "effort": args.effort, "cases": len(rows),
               "input_tokens": usage_in, "output_tokens": usage_out,
               # list-price equivalent; on the claude-cli backend usage counts against the subscription instead
               "usd_list_price_equivalent": round(usage_in / 1e6 * price_in + usage_out / 1e6 * price_out, 2)}
    (args.run_dir / "usage.json").write_text(json.dumps(summary, indent=2))
    json.dump(summary, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
