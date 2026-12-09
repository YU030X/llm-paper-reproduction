"""评测集加载与校验（无网络依赖，供实验脚本与单元测试共用）。"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

CATEGORY_LABELS: dict[str, str] = {
    "fact": "普通事实问答",
    "multi_doc": "多文档推理",
    "distractor": "干扰文档问题",
    "unanswerable": "知识库不可回答",
    "no_retrieval": "无需检索问题",
}

DATASET_FILES = {
    "dev_20": "dev_20.jsonl",
    "eval_50": "eval_50.jsonl",
    "eval_200": "eval_200.jsonl",
}

REQUIRED_KEYS = frozenset({
    "id", "category", "query", "expected_doc", "expected_docs", "expected_snippets",
    "answer_gold", "expect_refusal", "needs_retrieval",
})


class DatasetError(ValueError):
    """数据集结构不符合约定。"""


@dataclass(frozen=True)
class DatasetMeta:
    corpus_sha256: str
    count: int
    categories: dict[str, int]


def resolve_dataset_path(name_or_path: str) -> Path:
    """支持 `dev_20` / `eval_50` / `eval_200` 简写，也支持直接传路径。"""

    if name_or_path in DATASET_FILES:
        return DATA_DIR / DATASET_FILES[name_or_path]
    path = Path(name_or_path)
    if not path.is_absolute():
        for candidate in (Path.cwd() / path, PROJECT_ROOT / path):
            if candidate.is_file():
                return candidate
    if not path.is_file():
        raise FileNotFoundError(f"数据集不存在: {name_or_path}")
    return path


def load_dataset(name_or_path: str) -> tuple[list[dict], DatasetMeta]:
    """读取 jsonl 数据集；首行 `{"_meta": ...}` 为语料指纹头，缺省时按无 meta 处理。"""

    path = resolve_dataset_path(name_or_path)
    records: list[dict] = []
    meta: dict = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path.name}:{line_no} JSON 解析失败: {exc}") from exc
        if "_meta" in row and not records:
            meta = row["_meta"]
            continue
        if not isinstance(row, dict):
            raise DatasetError(f"{path.name}:{line_no} 必须是 JSON 对象")
        missing = REQUIRED_KEYS - set(row)
        if missing:
            raise DatasetError(f"{path.name}:{line_no} 缺少字段 {sorted(missing)}")
        records.append(row)
    if not records:
        raise DatasetError(f"{path.name} 为空")
    return records, DatasetMeta(
        corpus_sha256=str(meta.get("corpus_sha256") or ""),
        count=int(meta.get("count") or len(records)),
        categories=dict(meta.get("categories") or Counter(r["category"] for r in records)),
    )


def group_by_category(records: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(record["category"], []).append(record)
    return grouped


def summarize(records: list[dict]) -> dict[str, int]:
    return dict(sorted(Counter(r["category"] for r in records).items()))


__all__ = [
    "CATEGORY_LABELS",
    "DATASET_FILES",
    "DATA_DIR",
    "DatasetError",
    "DatasetMeta",
    "PROJECT_ROOT",
    "group_by_category",
    "load_dataset",
    "resolve_dataset_path",
    "summarize",
]
