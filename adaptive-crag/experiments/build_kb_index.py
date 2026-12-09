"""构建本地知识库索引（`data/corpus` 8 篇文档 → `data/kb_index/`）。

用法：
    python experiments/build_kb_index.py                      # 复用已存在的索引
    python experiments/build_kb_index.py --force               # 强制重建（含 Embedding 重新计算）
    python experiments/build_kb_index.py --no-dense            # 只建 BM25 索引，跳过在线 Embedding
    python experiments/build_kb_index.py --corpus-dir data/corpus
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.bridge import (  # noqa: E402
    DEFAULT_CORPUS_DIR,
    InstrumentedEmbeddingClient,
    LocalKnowledgeBase,
    load_endpoint_config,
)


async def run(args: argparse.Namespace) -> int:
    corpus_dir = Path(args.corpus_dir) if args.corpus_dir else DEFAULT_CORPUS_DIR
    kb = LocalKnowledgeBase(PROJECT_ROOT / "data" / "kb_index")
    embedder = None
    if not args.no_dense:
        try:
            embedder = InstrumentedEmbeddingClient(load_endpoint_config())
        except FileNotFoundError as exc:
            print(f"[WARN] 未加载端点配置，退化为纯 BM25 索引: {exc}")
    try:
        manifest = await kb.build(corpus_dir, embedder, force=args.force)
    finally:
        if embedder is not None:
            await embedder.aclose()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"[OK] 索引已就绪: {kb.db_path}  passages={len(kb.passages)}  dense={kb.has_dense()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建 04 阶段本地知识库索引")
    parser.add_argument("--corpus-dir", default=None, help=f"语料目录，默认 {DEFAULT_CORPUS_DIR}")
    parser.add_argument("--force", action="store_true", help="强制重建")
    parser.add_argument("--no-dense", action="store_true", help="跳过 Embedding，仅建 BM25")
    args = parser.parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
