"""构建统一评测数据集：合并分层源文件 → eval_200.jsonl / eval_50.jsonl，并做严格校验。

用法：
    python experiments/build_datasets.py            # 生成并校验
    python experiments/build_datasets.py --check    # 只校验已有产物
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SOURCES_DIR = DATA_DIR / "sources"
CORPUS_DIR = DATA_DIR / "corpus"

TARGET_COUNTS: dict[str, int] = {
    "fact": 60,
    "multi_doc": 40,
    "distractor": 40,
    "unanswerable": 40,
    "no_retrieval": 20,
}

# eval_50 分层比：15 事实 + 10 多文档 + 10 干扰 + 10 不可回答 + 5 无需检索
SUBSET_COUNTS: dict[str, int] = {
    "fact": 15,
    "multi_doc": 10,
    "distractor": 10,
    "unanswerable": 10,
    "no_retrieval": 5,
}

SOURCE_FILES = {
    "fact": "fact.jsonl",
    "multi_doc": "multi_doc.jsonl",
    "distractor": "distractor.jsonl",
    "unanswerable": "unanswerable.jsonl",
    "no_retrieval": "no_retrieval.jsonl",
}

REQUIRED_KEYS = {"id", "category", "query", "expected_docs", "expected_snippets",
                 "answer_gold", "expect_refusal", "needs_retrieval", "required_facts"}


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rows.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{line_no} JSON 解析失败: {exc}") from exc
    return rows


def corpus_index(corpus_dir: Path | None = None) -> dict[str, str]:
    directory = Path(corpus_dir) if corpus_dir else CORPUS_DIR
    return {p.stem: p.read_text(encoding="utf-8").casefold() for p in directory.glob("*.md")}


def corpus_hash(corpus_dir: Path | None = None) -> str:
    directory = Path(corpus_dir) if corpus_dir else CORPUS_DIR
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.md")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _normalize(record: dict) -> dict:
    """把源文件字段统一成一份稳定 schema。"""

    docs = record.get("expected_docs") or ([record["expected_doc"]] if record.get("expected_doc") else [])
    return {
        "id": record["id"],
        "category": record["category"],
        "query": record["query"],
        "expected_doc": docs[0] if docs else None,
        "expected_docs": list(docs),
        "expected_snippets": list(record.get("expected_snippets") or []),
        "distractor_docs": list(record.get("distractor_docs") or []),
        "required_facts": list(record.get("required_facts") or []),
        "answer_gold": record.get("answer_gold") or "",
        "expect_refusal": bool(record.get("expect_refusal", False)),
        "needs_retrieval": bool(record.get("needs_retrieval", True)),
        "unanswerable_reason": record.get("unanswerable_reason"),
    }


def validate(records: list[dict], corpus: dict[str, str], *, expected: dict[str, int]) -> list[str]:
    problems: list[str] = []
    counts = Counter(r["category"] for r in records)
    if dict(counts) != {k: v for k, v in expected.items() if v}:
        for category, want in expected.items():
            if counts.get(category, 0) != want:
                problems.append(f"类别 {category} 期望 {want} 条，实际 {counts.get(category, 0)} 条")
    ids = [r["id"] for r in records]
    duplicates = [item for item, count in Counter(ids).items() if count > 1]
    if duplicates:
        problems.append(f"重复 id: {duplicates}")
    for record in records:
        missing = REQUIRED_KEYS - set(record)
        if missing:
            problems.append(f"{record.get('id')} 缺字段 {sorted(missing)}")
        docs = record["expected_docs"]
        required: list[dict] = list(record.get("required_facts") or [])
        if record["expect_refusal"]:
            if docs or record["expected_snippets"]:
                problems.append(f"{record['id']} 拒答样本不应带 expected_docs/snippets")
            if record["answer_gold"]:
                problems.append(f"{record['id']} 拒答样本不应带 answer_gold")
        else:
            if not docs and record["category"] != "no_retrieval":
                problems.append(f"{record['id']} 非拒答样本必须标注 expected_docs")
            if required:
                # 多文档推理题：逐文档校验各自的必备事实片段
                for fact in required:
                    doc = str(fact.get("doc") or "")
                    snippet = str(fact.get("snippet") or "")
                    if doc not in docs:
                        problems.append(f"{record['id']} required_facts 引用未在 expected_docs 中的文档 {doc}")
                    if snippet and snippet.casefold() not in corpus.get(doc, ""):
                        problems.append(f"{record['id']} 的 required_fact {snippet!r} 在 {doc} 中未命中")
            else:
                for doc in docs:
                    if doc not in corpus:
                        problems.append(f"{record['id']} 引用了不存在的文档 {doc}")
                        continue
                    for snippet in record["expected_snippets"]:
                        if snippet.casefold() not in corpus[doc]:
                            problems.append(
                                f"{record['id']} 的 snippet {snippet!r} 在 {doc} 中未命中"
                            )
            for doc in docs:
                if doc not in corpus:
                    problems.append(f"{record['id']} 文档不存在: {doc}")
        for doc in record["distractor_docs"]:
            if doc not in corpus:
                problems.append(f"{record['id']} 干扰文档不存在: {doc}")
            if doc in docs:
                problems.append(f"{record['id']} 干扰文档与相关文档重复: {doc}")
    return problems


def build(seed_offset: int = 0) -> tuple[list[dict], list[dict]]:
    merged: list[dict] = []
    for category, filename in SOURCE_FILES.items():
        rows = load_jsonl(SOURCES_DIR / filename)
        merged.extend(_normalize(row) for row in rows)

    order = {category: index for index, category in enumerate(TARGET_COUNTS)}
    merged.sort(key=lambda r: (order.get(r["category"], 99), r["id"]))

    subset: list[dict] = []
    for category, count in SUBSET_COUNTS.items():
        pool = [r for r in merged if r["category"] == category]
        # 分层抽样：按 id 排序后等距取样，保证覆盖各文档与各难度
        step = max(1, len(pool) // count)
        picks = [pool[(i * step + seed_offset) % len(pool)] for i in range(count)]
        subset.extend(dict(pick) for pick in picks)
    subset.sort(key=lambda r: (order.get(r["category"], 99), r["id"]))
    return merged, subset


def write_jsonl(path: Path, records: list[dict], corpus_dir: Path | None = None) -> None:
    header = {"_meta": {"corpus_sha256": corpus_hash(corpus_dir), "count": len(records),
                        "categories": dict(Counter(r["category"] for r in records))}}
    lines = [json.dumps(header, ensure_ascii=False)]
    lines += [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_dataset(path: Path) -> list[dict]:
    rows = load_jsonl(path)
    return [_normalize(row) for row in rows if "_meta" not in row]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建并校验 04 阶段统一评测集")
    parser.add_argument("--check", action="store_true", help="只校验现有产物，不重新生成")
    parser.add_argument("--seed-offset", type=int, default=0, help="eval_50 分层抽样偏移")
    parser.add_argument("--corpus-dir", default=None, help=f"语料目录，默认 {CORPUS_DIR}")
    args = parser.parse_args(argv)

    corpus_dir = Path(args.corpus_dir) if args.corpus_dir else CORPUS_DIR
    corpus = corpus_index(corpus_dir)
    if len(corpus) != 8:
        print(f"[FAIL] 语料应为 8 篇，实际 {len(corpus)} 篇")
        return 1

    failures = 0
    if not args.check:
        full, subset = build(seed_offset=args.seed_offset)
        write_jsonl(DATA_DIR / "eval_200.jsonl", full, corpus_dir)
        write_jsonl(DATA_DIR / "eval_50.jsonl", subset, corpus_dir)
    else:
        full = read_dataset(DATA_DIR / "eval_200.jsonl")
        subset = read_dataset(DATA_DIR / "eval_50.jsonl")

    dev = read_dataset(DATA_DIR / "dev_20.jsonl")
    dev_ids = {r["id"] for r in dev}
    overlap = dev_ids & {r["id"] for r in full}
    if overlap:
        print(f"[FAIL] 开发集与测试集 id 重叠: {sorted(overlap)}")
        failures += 1

    for label, records, expected in (
        ("eval_200", full, TARGET_COUNTS),
        ("eval_50", subset, SUBSET_COUNTS),
        ("dev_20", dev, dict(Counter(r["category"] for r in dev))),
    ):
        problems = validate(records, corpus, expected=expected)
        status = "OK" if not problems else "FAIL"
        print(f"[{status}] {label}: {len(records)} 条  {dict(Counter(r['category'] for r in records))}")
        for problem in problems:
            print(f"    - {problem}")
        failures += len(problems)

    print(f"corpus_sha256 = {corpus_hash(corpus_dir)}")
    print("RESULT:", "PASS" if failures == 0 else f"{failures} problems")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
