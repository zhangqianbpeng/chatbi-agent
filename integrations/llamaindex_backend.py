"""LlamaIndex 完整实现（可选依赖）。

    pip install llama-index-core llama-index-llms-openai sqlalchemy

三个层次：
1. `build_nl_sql_engine()`  —— 纯 Text2SQL 查询引擎，**作为不用语义层的对照组**；
2. `build_knowledge_engine()` —— 口径问答引擎（用本项目的关键词检索，不建索引）；
3. `build_router_engine()`   —— 用 RouterQueryEngine 在「查数」和「查口径」之间自动路由。

两个坑已避开：
- LlamaIndex 默认 `Settings.llm` 走 OpenAI，没配 OPENAI_API_KEY 会直接报错 → 显式注入
- `Settings.embed_model` 默认要 llama-index-embeddings-openai → 用 MockEmbedding 顶住
  （本项目知识库只有几千字，走关键词检索，不需要真向量）
"""
from __future__ import annotations

from typing import Any

from configs import config
from knowledge.retriever import get_kb


def _require(pkg: str, hint: str) -> Any:
    try:
        return __import__(pkg, fromlist=["*"])
    except ImportError as exc:  # pragma: no cover
        raise ImportError(f"缺少依赖 {pkg}：{hint}") from exc


def _configure() -> None:
    """把 LlamaIndex 的全局默认改成我们自己的 LLM，并顶掉 OpenAI embedding。"""
    _require("llama_index.core", "pip install llama-index-core")
    from llama_index.core import Settings
    from llama_index.core.embeddings.mock_embed_model import MockEmbedding

    Settings.llm = build_llm()
    Settings.embed_model = MockEmbedding(embed_dim=1536)


# ==========================================================================
# 1) LLM 与数据库
# ==========================================================================
def build_llm(temperature: float = 0.0):
    """构造一个能接任意 OpenAI 兼容服务的 LLM。

    LlamaIndex 和 LangChain 在这里的设计不同：
      - LangChain 的 ChatOpenAI 只把 model 字符串透传给服务端，不校验，所以
        传 deepseek-chat 直接能用；
      - LlamaIndex 的 OpenAI 需要 llm.metadata 来算 token 预算（上下文窗口），
        而 metadata 会去 openai_modelname_to_contextsize() 查表，
        deepseek-chat 不在表里就抛 ValueError。

    最干净的修法不是装 OpenAILike，而是**覆盖 metadata 属性**，自己声明窗口大小，
    这样零额外依赖，也不会在别的组件里再炸一次。
    """
    _require("llama_index.llms.openai", "pip install llama-index-llms-openai")
    from llama_index.core.base.llms.types import LLMMetadata
    from llama_index.llms.openai import OpenAI

    context_window = int(getattr(config, "LLM_CONTEXT_WINDOW", 0) or 32000)

    class CompatibleOpenAI(OpenAI):
        """跳过 OpenAI 模型名白名单，直接把窗口大小告诉框架。"""

        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(
                context_window=context_window,
                num_output=4096,
                is_chat_model=True,
                is_function_calling_model=True,
                model_name=self.model,
            )

    kwargs = dict(model=config.LLM_MODEL, temperature=temperature,
                  api_base=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
    try:
        return CompatibleOpenAI(**kwargs)
    except TypeError:
        # 极老版本不接受 api_key 关键字
        kwargs.pop("api_key", None)
        return CompatibleOpenAI(**kwargs)


def build_sql_database(db_path: str | None = None, tables: list[str] | None = None):
    _require("llama_index.core", "pip install llama-index-core")
    _require("sqlalchemy", "pip install sqlalchemy")
    from llama_index.core import SQLDatabase
    from sqlalchemy import create_engine

    engine = create_engine(f"sqlite:///{db_path or config.DB_PATH}")
    return SQLDatabase(engine, include_tables=tables or ["fact_usage"])


# ==========================================================================
# 2) 对照组：纯 Text2SQL
# ==========================================================================
def build_nl_sql_engine(db_path: str | None = None, tables: list[str] | None = None):
    """不给语义层，让模型自己看 schema 写 SQL。这是「没有语义层」的基线。"""
    _require("llama_index.core", "pip install llama-index-core")
    from llama_index.core.query_engine import NLSQLTableQueryEngine

    tables = tables or ["fact_usage"]
    _configure()
    return NLSQLTableQueryEngine(
        sql_database=build_sql_database(db_path, tables),
        tables=tables,
        llm=build_llm(),
        synthesize_response=True,
        verbose=True,
    )


# ==========================================================================
# 3) 自定义 Retriever：复用本项目的口径检索（不建索引、不需要 embedding）
# ==========================================================================
def build_metric_retriever(top_k: int = 3):
    _require("llama_index.core", "pip install llama-index-core")
    from llama_index.core.retrievers import BaseRetriever
    from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

    class MetricRetriever(BaseRetriever):
        """把 `knowledge.retriever.KnowledgeBase` 包成标准 Retriever。"""

        def __init__(self, k: int = 3):
            super().__init__()
            self._k = k

        def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
            q = (query_bundle.query_str if hasattr(query_bundle, "query_str")
                 else str(query_bundle))
            return [
                NodeWithScore(
                    node=TextNode(text=d.text, metadata={"source": d.source}),
                    score=d.score,
                )
                for d in get_kb().retrieve(q, self._k)
            ]

    return MetricRetriever(top_k)


# ==========================================================================
# 4) 口径问答引擎
# ==========================================================================
def build_knowledge_engine(top_k: int = 3):
    _require("llama_index.core", "pip install llama-index-core")
    from llama_index.core.query_engine import RetrieverQueryEngine

    _configure()
    return RetrieverQueryEngine.from_args(
        retriever=build_metric_retriever(top_k), llm=build_llm())


# ==========================================================================
# 5) 路由引擎：自动在「查数」和「查口径」之间选
# ==========================================================================
def build_router_engine(db_path: str | None = None):
    _require("llama_index.core", "pip install llama-index-core")
    from llama_index.core.query_engine import RouterQueryEngine
    from llama_index.core.selectors import LLMSingleSelector
    from llama_index.core.tools import QueryEngineTool, ToolMetadata

    _configure()
    sql_tool = QueryEngineTool(
        query_engine=build_nl_sql_engine(db_path),
        metadata=ToolMetadata(
            name="query_metrics",
            description="按指标、维度、时间范围查询业务数据，返回数值结果。",
        ),
    )
    kb_tool = QueryEngineTool(
        query_engine=build_knowledge_engine(),
        metadata=ToolMetadata(
            name="explain_metric",
            description="解释指标口径、定义、区别，如「什么是 ARPU」。",
        ),
    )
    return RouterQueryEngine(
        selector=LLMSingleSelector.from_defaults(llm=build_llm()),
        query_engine_tools=[sql_tool, kb_tool],
        verbose=True,
    )


# ==========================================================================
# 6) 平行实现：LlamaIndex 版 ChatBI
# ==========================================================================
class LlamaIndexChatBI:
    """和 `chains.chatbi_chain.ChatBIAgent` 同接口，用于 A/B 对比。"""

    def __init__(self, db_path: str | None = None, use_router: bool = True):
        self.engine = (build_router_engine(db_path) if use_router
                       else build_nl_sql_engine(db_path))

    def answer(self, question: str) -> dict:
        resp = self.engine.query(question)
        meta = getattr(resp, "metadata", {}) or {}
        return {
            "text": str(resp),
            "sql": meta.get("sql_query"),
            "engine": meta.get("engine_name"),
        }
