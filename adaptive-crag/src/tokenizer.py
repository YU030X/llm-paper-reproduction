"""中英混排分词：NFKC 归一化 + jieba 搜索分词 + 复合标识符保留。

设计要点：
- `busy_timeout`、`wal_checkpoint`、`bge-m3`、`v1.5` 这类技术标识必须整体保留，
  否则 FTS5 只能读到零散子串，召回直接塌掉；
- 标识符同时拆出子串（`busy` / `timeout`），让"只记得半截"的查询也能命中；
- 中文走 jieba 搜索模式（cut_for_search），保证长词与子词都在倒排里。
"""

from __future__ import annotations

import re
import unicodedata

import jieba

# 复合标识符：字母数字开头，允许 . _ - 连接，不允许首尾带分隔符
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
# 合法词元：单词字符（含中文）与 . - 的组合
_VALID_TOKEN_RE = re.compile(r"[\w.\-]+", re.UNICODE)

_STOPWORDS = frozenset(
    {
        "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个",
        "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
        "自己", "这", "那", "什么", "怎么", "如何", "为什么", "哪些", "请问", "一下",
        "可以", "是否",
        "a", "an", "the", "and", "or", "is", "are", "was", "were", "be", "been", "of",
        "to", "in", "on", "for", "with", "by", "at", "from", "what", "how", "why",
        "which", "who",
    }
)


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def extract_tokens(text: str, *, filter_stopwords: bool = False) -> list[str]:
    """提取检索词元，保留复合技术标识（如 `gpt-4`、`error_code`、`v1.5`）。"""

    normalized = _normalize(text)
    if not normalized.strip():
        return []

    tokens: list[str] = []

    # 先整块抽复合标识及其子串，避免被 jieba 拆丢
    for match in _IDENTIFIER_RE.finditer(normalized):
        ident = match.group(0).strip("._-")
        if not ident:
            continue
        if any(sep in ident for sep in (".", "_", "-")):
            tokens.append(ident)
            for part in re.split(r"[._-]+", ident):
                if part and (not filter_stopwords or part not in _STOPWORDS):
                    tokens.append(part)

    # 再用 jieba 搜索分词覆盖整句
    for raw in jieba.cut_for_search(normalized):
        tok = raw.strip().strip("._-")
        if not tok or not _VALID_TOKEN_RE.fullmatch(tok):
            continue
        if filter_stopwords and tok in _STOPWORDS:
            continue
        tokens.append(tok)

    return tokens


def tokenize_text(text: str) -> list[str]:
    """分词为词元列表（建索引与查询共用同一口径）。"""

    return extract_tokens(text, filter_stopwords=False)


def build_match_query(query: str, *, max_terms: int = 16) -> str | None:
    """构造安全的 FTS5 OR 查询：长问句全 AND 会零召回，特殊字符会触发语法错误。"""

    terms = extract_tokens(query, filter_stopwords=True) or extract_tokens(query)
    unique: list[str] = []
    seen: set[str] = set()
    for term in terms:
        if term in seen:
            continue
        seen.add(term)
        unique.append(term)
        if len(unique) >= max_terms:
            break
    if not unique:
        return None
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in unique)


__all__ = ["build_match_query", "extract_tokens", "tokenize_text"]
