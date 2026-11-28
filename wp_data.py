"""Prepare two distinct review tasks from the released, offline WordPress benchmarks."""
import csv
import hashlib
import io
import json
import os
import re
import sqlite3
import tempfile
import zlib
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from functools import lru_cache
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


HOLDOUT_DIR = Path(__file__).resolve().parent / "wordpress-plugin-localization-holdout"
HOLDOUT_MANIFEST = "9a59837106ef54eca37ba9baa48a40e7a6731049203e5a15b4732a67e9455e46"
INDEX = "results_v2/data/dataset_v2c_A_index.jsonl"
GOLD = "data/gold_set.csv"
CATALOG = "WISP-1108-CVE-Dataset.csv"
WISP_CATALOG_SHA256 = "62b9126ae795668295cacd55d6dd44b05fbb3384e56069faedf8a61410f7fedc"
SCHEMA = "wp-static-review-v1"


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def fingerprint(code):
    return sha(re.sub(r"\s+", " ", code).strip())


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_json(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Wrong revision or corrupt file: {path}")
    return json.loads(raw)


def php_files(archive):
    """Read source as data. Paths are relative to the release root."""
    with ZipFile(io.BytesIO(archive) if isinstance(archive, bytes) else archive) as z:
        files = [i for i in z.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX/")]
        roots = {i.filename.partition("/")[0] for i in files}
        strip = len(roots) == 1 and all("/" in i.filename for i in files)
        result = {}
        for item in files:
            if not item.filename.lower().endswith(".php"):
                continue
            p = PurePosixPath(item.filename)
            if p.is_absolute() or ".." in p.parts or "\\" in item.filename:
                raise ValueError("Unsafe PHP archive path")
            path = "/".join(p.parts[1:]) if strip else str(p)
            if path in result:
                raise ValueError("Duplicate PHP archive path")
            result[path] = z.read(item).decode("utf-8", "replace")
        return result


def changed_paths(before, after):
    return {p for p, body in before.items()
            if p not in after or body.replace("\r\n", "\n") != after[p].replace("\r\n", "\n")}


@lru_cache(maxsize=1)
def php_parser():
    from tree_sitter import Language, Parser
    import tree_sitter_php
    return Parser(Language(tree_sitter_php.language_php()))


def functions(code):
    raw = code.encode("utf-8")
    stack = [(php_parser().parse(raw).root_node, "")]
    units = []
    while stack:
        node, owner = stack.pop()
        if node.type in {"class_declaration", "interface_declaration", "trait_declaration", "enum_declaration"}:
            name = node.child_by_field_name("name")
            owner = name.text.decode() if name else ""
        if node.type in {"function_definition", "method_declaration"}:
            name = node.child_by_field_name("name")
            if name:
                symbol = name.text.decode()
                if owner:
                    symbol = f"{owner}::{symbol}"
                units.append((symbol, raw[node.start_byte:node.end_byte].decode()))
        stack.extend((child, owner) for child in reversed(node.named_children))
    return units


def function_label(row, human):
    if row["label_binary"] == 0:
        return 0
    if row["confidence"] in {"HIGH", "MEDIUM"} and human in {None, "correct"}:
        return 1
    return None


def dev_slug(slug, seed, fraction):
    return int(sha(f"{seed}/{slug}")[:16], 16) < fraction * 2**64


def review_key(row):
    return tuple(row[k] for k in ("cve_id", "plugin_slug", "file_path", "function_name"))


def source_groups(wisp, benchmark, upstream):
    if file_digest(wisp / CATALOG) != WISP_CATALOG_SHA256:
        raise ValueError(f"Expected the released WISP-1108 catalogue: {wisp / CATALOG}")
    for name in (INDEX, GOLD):
        if file_digest(benchmark / name) != upstream["source_sha256"][name]:
            raise ValueError(f"Expected wordpress-cve-benchmark v2.1.0: {name}")
    with (benchmark / GOLD).open(encoding="utf-8-sig", newline="") as f:
        reviews = {review_key(r): r["human_label"] for r in csv.DictReader(f)}
    groups, stats = defaultdict(list), Counter()
    with (benchmark / INDEX).open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            r["human"] = reviews.get(review_key(r))
            groups["variant-a", r["plugin_slug"], str(r["version"])].append(r)
    with (wisp / CATALOG).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            slug, version = r["Slug"].strip(), r["Vulnerable Version"].strip()
            archive = PurePosixPath(r["Vulnerable File"].strip())
            if archive.parent.name != slug or archive.name != f"{slug}.{version}-VULNERABLE.zip":
                stats["wisp_inconsistent_archive_row"] += 1
                continue
            cve = r["CVE"].strip().upper()
            if cve not in {"", "-"} and not re.fullmatch(r"CVE-\d{4}-\d+", cve):
                stats["wisp_invalid_cve_row"] += 1
                continue
            groups["wisp", slug, version].append(
                {"cve_id": "" if cve == "-" else cve, "patched": r["Patched Version"].strip()})
    return groups, stats


class WispPackages:
    def __init__(self, directory, stack):
        self.outer = None
        if (directory / "plugins.zip").is_file():
            self.outer = stack.enter_context(ZipFile(directory / "plugins.zip"))
            paths = (PurePosixPath(n) for n in self.outer.namelist())
        else:
            if not (directory / "plugins").is_dir():
                raise ValueError("WISP development data needs plugins.zip or an extracted plugins/ directory")
            paths = (directory / "plugins").rglob("*.zip")
        self.paths = {}
        for path in paths:
            if path.name.endswith(("-VULNERABLE.zip", "-PATCHED.zip")):
                key = path.parent.name, path.name
                if key in self.paths:
                    raise ValueError(f"Duplicate WISP archive {key}")
                self.paths[key] = path

    def get(self, slug, version, role):
        path = self.paths.get((slug, f"{slug}.{version}-{role}.zip"))
        if path is None:
            raise FileNotFoundError("Release archive unavailable")
        return php_files(self.outer.read(str(path)) if self.outer else path)


def insert(db, group, split, path, symbol, text, label, grade=""):
    db.execute("INSERT INTO items VALUES(?,?,?,?,?,?,?,?,?)",
               (*group, split, path, symbol, label, grade, zlib.compress(text.encode(), 1)))


def write_case(db, group, records, split, packages, cache, blocked, dev_hashes, stats):
    source, slug, version = group
    annotations = {}
    changed = set()
    if source == "wisp":
        files = packages.get(slug, version, "VULNERABLE")
        for fixed in sorted({r["patched"] for r in records}):
            changed.update(changed_paths(files, packages.get(slug, fixed, "PATCHED")))
        if not changed:
            stats["no_changed_input"] += 1
            return
    else:
        if not re.fullmatch(r"[\w.-]+", slug) or not re.fullmatch(r"[\w.-]+", version):
            raise ValueError("Invalid release identifier in index")
        for r in records:
            label = function_label(r, r["human"])
            if label is None:
                stats[f"ignored_label_{r['human'] or r['confidence']}"] += 1
            else:
                annotations[r["file_path"], r["function_name"], r["code_hash"]] = (label, r["confidence"])
        if not annotations:
            return
        files = php_files(cache / f"{slug}.{version}.zip")
        if split == "train":
            paths = {p for p, _, _ in annotations}
            files = {p: files[p] for p in paths if p in files}
    matched = set()
    for path, text in sorted(files.items()):
        units = functions(text)
        names = Counter(n for n, _ in units)
        unit_keys = [(n, body, fingerprint(body)) for n, body in units]
        hashes = {key for _, _, key in unit_keys} | {fingerprint(text)}
        # Drop the entire context when an excluded function would be visible in it.
        if not hashes.isdisjoint(blocked):
            stats["excluded_files_by_content"] += 1
            continue
        if split == "dev":
            dev_hashes.update(hashes)
        if source == "wisp":
            insert(db, group, split, path, "", text, int(path in changed))
            continue
        if split == "dev":
            insert(db, group, split, path, "", text, None)
        for symbol, body, key in unit_keys:
            if names[symbol] != 1:
                continue
            annotation = (path, symbol, key)
            label, grade = annotations.get(annotation, (None, ""))
            if label is not None:
                matched.add(annotation)
            if label is not None or split == "dev":
                insert(db, group, split, path, symbol, body, label, grade)
    stats["annotations_missing_or_filtered"] += len(annotations) - len(matched)


def prepare(args):
    if not args.archive_cache.is_dir():
        raise ValueError(f"Variant A release ZIP cache is missing: {args.archive_cache}")
    manifest = verified_json(args.holdout_dir / "manifest.json", HOLDOUT_MANIFEST)
    exclusions = verified_json(args.holdout_dir / "exclusions.json", manifest["sha256"]["exclusions.json"])
    groups, stats = source_groups(args.wisp_dir, args.benchmark_dir, manifest["upstream"])
    banned_slugs = set(exclusions["plugin_slugs"])
    banned_cves = set(exclusions["cve_id_sha256"])
    content = set(exclusions["function_sha256"])
    dev_hashes, dev_cves = set(), set()
    args.data.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=args.data.parent, suffix=".sqlite")
    os.close(fd)
    try:
        with ExitStack() as stack:
            db = stack.enter_context(closing(sqlite3.connect(tmp)))
            packages = WispPackages(args.wisp_dir, stack)
            db.execute("""CREATE TABLE items(source TEXT, slug TEXT, version TEXT, split TEXT,
                       path TEXT, symbol TEXT, label INTEGER, grade TEXT, body BLOB,
                       UNIQUE(source,slug,version,path,symbol))""")
            for split in ("dev", "train"):
                blocked = content if split == "dev" else content | dev_hashes
                for group, records in sorted(groups.items()):
                    source, slug, _ = group
                    if dev_slug(slug, args.seed, args.dev_fraction) != (split == "dev"):
                        continue
                    cves = {sha(r["cve_id"].upper()) for r in records if r["cve_id"]}
                    if slug in banned_slugs or cves & banned_cves or (split == "train" and cves & dev_cves):
                        stats["excluded_releases"] += 1
                        continue
                    if split == "dev":
                        dev_cves.update(cves)
                    try:
                        write_case(db, group, records, split, packages, args.archive_cache,
                                   blocked, dev_hashes, stats)
                    except (FileNotFoundError, BadZipFile):
                        stats[f"{source}_archive_unavailable"] += 1
            db.execute("CREATE INDEX split_groups ON items(split,source,slug,version,label)")
            counts = [dict(split=s, source=t, label=l, grade=g, count=n) for s,t,l,g,n in db.execute(
                "SELECT split,source,label,grade,count(*) FROM items WHERE label IS NOT NULL GROUP BY 1,2,3,4")]
            for split in ("train", "dev"):
                for source in ("wisp", "variant-a"):
                    labels = {r["label"] for r in counts if r["source"] == source and r["split"] == split}
                    if labels != {0, 1}:
                        raise ValueError(f"{split}/{source} needs both labels after filtering. Counts: {counts}; skips: {dict(stats)}")
            info = dict(schema=SCHEMA, holdout=HOLDOUT_MANIFEST, seed=args.seed, dev_fraction=args.dev_fraction,
                        variant_a=manifest["upstream"]["revision"], wisp_catalog_sha256=WISP_CATALOG_SHA256,
                        counts=counts, skips=dict(stats))
            db.execute("CREATE TABLE metadata(json TEXT)")
            db.execute("INSERT INTO metadata VALUES(?)", (json.dumps(info),))
            db.commit()
        os.replace(tmp, args.data)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return info
