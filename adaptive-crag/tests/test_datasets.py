"""统一评测集结构测试：条数配比、字段完整性、可追溯性与开发集隔离。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from src.datasets import (
    CATEGORY_LABELS,
    DATASET_FILES,
    DatasetError,
    group_by_category,
    load_dataset,
    resolve_dataset_path,
    summarize,
)

CORPUS_DIR = Path(__file__).resolve().parents[1] / "data" / "corpus"

EXPECTED_200 = {"fact": 60, "multi_doc": 40, "distractor": 40, "unanswerable": 40,
                "no_retrieval": 20}
EXPECTED_50 = {"fact": 15, "multi_doc": 10, "distractor": 10, "unanswerable": 10,
               "no_retrieval": 5}


def _corpus() -> dict[str, str]:
    if not CORPUS_DIR.is_dir():
        pytest.skip("内置语料不可用")
    return {p.stem: p.read_text(encoding="utf-8").casefold() for p in CORPUS_DIR.glob("*.md")}


def test_dataset_files_exist() -> None:
    for name, filename in DATASET_FILES.items():
        assert resolve_dataset_path(name).is_file(), f"{filename} 缺失"


def test_eval_200_composition() -> None:
    records, meta = load_dataset("eval_200")
    assert len(records) == 200
    assert summarize(records) == EXPECTED_200
    assert meta.count == 200


def test_eval_50_composition() -> None:
    records, _ = load_dataset("eval_50")
    assert len(records) == 50
    assert summarize(records) == EXPECTED_50
    # eval_50 必须是 eval_200 的真子集
    full_ids = {r["id"] for r in load_dataset("eval_200")[0]}
    assert {r["id"] for r in records} <= full_ids


def test_dev_20_is_disjoint_from_test_sets() -> None:
    dev_ids = {r["id"] for r in load_dataset("dev_20")[0]}
    assert len(dev_ids) == 20
    for name in ("eval_50", "eval_200"):
        test_ids = {r["id"] for r in load_dataset(name)[0]}
        assert not (dev_ids & test_ids), f"dev_20 与 {name} 存在 id 重叠"


def test_ids_are_unique() -> None:
    for name in DATASET_FILES:
        records, _ = load_dataset(name)
        duplicates = [item for item, count in Counter(r["id"] for r in records).items() if count > 1]
        assert not duplicates, f"{name} 存在重复 id: {duplicates}"


def test_all_categories_are_known() -> None:
    for name in DATASET_FILES:
        records, _ = load_dataset(name)
        unknown = {r["category"] for r in records} - set(CATEGORY_LABELS)
        assert not unknown, f"{name} 存在未知类别: {unknown}"


def test_refusal_samples_have_no_evidence() -> None:
    for name in DATASET_FILES:
        records, _ = load_dataset(name)
        for record in records:
            if record["expect_refusal"]:
                assert record["expected_docs"] == []
                assert record["expected_snippets"] == []
                assert record["answer_gold"] == ""


def test_answerable_samples_have_expected_docs_except_no_retrieval() -> None:
    for name in DATASET_FILES:
        records, _ = load_dataset(name)
        for record in records:
            if record["expect_refusal"] or record["category"] == "no_retrieval":
                continue
            assert record["expected_docs"], f"{record['id']} 缺少 expected_docs"


def test_snippets_traceable_to_corpus() -> None:
    corpus = _corpus()
    for name in DATASET_FILES:
        records, _ = load_dataset(name)
        for record in records:
            for doc in record["expected_docs"]:
                assert doc in corpus, f"{record['id']} 引用了不存在的文档 {doc}"
            for fact in record.get("required_facts") or []:
                snippet = fact.get("snippet") or ""
                assert snippet.casefold() in corpus[fact["doc"]], \
                    f"{record['id']} 的 required_fact 未命中: {snippet!r}"
            if record.get("required_facts"):
                continue
            for doc in record["expected_docs"]:
                for snippet in record["expected_snippets"]:
                    assert snippet.casefold() in corpus[doc], \
                        f"{record['id']} 的 snippet 未命中: {snippet!r} in {doc}"


def test_distractor_docs_are_not_relevant() -> None:
    corpus = _corpus()
    for name in ("eval_50", "eval_200", "dev_20"):
        records, _ = load_dataset(name)
        for record in records:
            for doc in record.get("distractor_docs") or []:
                assert doc in corpus
                assert doc not in record["expected_docs"]


def test_no_retrieval_samples_flag_needs_retrieval_false() -> None:
    records, _ = load_dataset("eval_200")
    for record in records:
        if record["category"] == "no_retrieval":
            assert record["needs_retrieval"] is False


def test_group_by_category() -> None:
    records, _ = load_dataset("eval_50")
    grouped = group_by_category(records)
    assert set(grouped) == set(EXPECTED_50)
    assert len(grouped["fact"]) == 15


def test_load_dataset_by_path() -> None:
    path = resolve_dataset_path("eval_50")
    records, _ = load_dataset(str(path))
    assert len(records) == 50


def test_load_dataset_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(str(tmp_path / "nope.jsonl"))


def test_load_dataset_rejects_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(str(path))


def test_load_dataset_rejects_missing_fields(tmp_path: Path) -> None:
    path = tmp_path / "missing.jsonl"
    path.write_text('{"id": "x", "query": "q"}\n', encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(str(path))


def test_dataset_meta_carries_corpus_hash() -> None:
    _, meta = load_dataset("eval_200")
    assert meta.corpus_sha256
    assert len(meta.corpus_sha256) >= 8
