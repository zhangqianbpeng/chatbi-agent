"""指标口径知识检索（零依赖版 RAG）。

实现方式：字符二元组 + 关键词加权的相似度打分。
为什么不直接用向量库：
1. 本机装不了 sentence-transformers / faiss；
2. 口径文档只有几千字，词面匹配的召回已经够用；
3. 后续可以无缝替换成 FAISS/BGE —— 只要实现同样的 `retrieve()` 接口。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from configs.config import DOCS_DIR, RAG_TOP_K


@dataclass
class Doc:
    text: str
    source: str
    score: float = 0.0


def _bigrams(text: str) -> set[str]:
    text = re.sub(r"\s+", "", text.lower())
    return {text[i:i + 2] for i in range(len(text) - 1)} or {text}


def _split(text: str) -> list[str]:
    """按空行切段，但把 `## 小标题` 和它下面的内容合并成一段。

    否则标题会变成只有 6 个字的碎片，既不进索引，也没法用于标题加权。
    """
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    merged: list[str] = []
    buf = ""
    for part in parts:
        if part.startswith("#"):
            if buf:
                merged.append(buf)
            buf = part
        else:
            buf = f"{buf}\n\n{part}".strip() if buf else part
            merged.append(buf)
            buf = ""
    if buf:
        merged.append(buf)
    return [c for c in merged if len(c) > 20]


class KnowledgeBase:
    def __init__(self, docs_dir: Path | str = DOCS_DIR):
        self.docs: list[Doc] = []
        root = Path(docs_dir)
        if not root.exists():
            return
        for path in sorted(root.glob("*.md")):
            for chunk in _split(path.read_text(encoding="utf-8")):
                self.docs.append(Doc(text=chunk, source=path.name))

    def retrieve(self, query: str, top_k: int = RAG_TOP_K) -> list[Doc]:
        if not self.docs:
            return []
        q = _bigrams(query)
        scored: list[Doc] = []
        for doc in self.docs:
            d = _bigrams(doc.text)
            inter = len(q & d)
            if not inter:
                continue
            score = inter / (len(q) ** 0.5 * len(d) ** 0.5)
            # 小标题命中权重要高：问"ARPU"必须优先返回人均收入那一段
            heading = doc.text.split("\n", 1)[0]
            head_overlap = len(q & _bigrams(heading)) / max(1, len(q))
            score += 0.8 * head_overlap
            # 完整关键词命中再加一点
            for kw in re.findall(r"[\u4e00-\u9fa5]{2,}", query):
                if kw in doc.text:
                    score += 0.05
            scored.append(Doc(text=doc.text, source=doc.source, score=round(score, 4)))
        scored.sort(key=lambda x: -x.score)
        return scored[:top_k]


_kb: KnowledgeBase | None = None


def get_kb() -> KnowledgeBase:
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
    return _kb
