"""LangChain / LangGraph 完整实现（可选依赖）。

    pip install langchain-core langchain-openai langchain-community langgraph sqlalchemy

这个模块不是"适配壳"，而是一套**平行实现**：
    语义解析 → LCEL + with_structured_output
    工具调用 → StructuredTool + LangGraph prebuilt ReAct
    多轮记忆 → RunnableWithMessageHistory
    结果执行 → 复用本项目的语义层编译器（保证两条路产出同样的 SQL）

同一个问题，原生状态机和 LangChain Agent 会走完全不同的代码路径，
但最终都落到 `compile_query()` 上 —— 这是做 A/B 对比的前提。

注意：当前开发机离线，本文件**未在本机运行验证**，装好依赖后需自行跑一遍。
"""
from __future__ import annotations

import json
from typing import Any

from query_data.query import run_sql
from query_data.compiler import compile_query
from query_data.loader import MetricCatalog, load_catalog
from query_data.models import Filter, SemanticQuery
from chains.tools import build_tools


def _require(pkg: str, hint: str) -> Any:
    try:
        return __import__(pkg, fromlist=["*"])
    except ImportError as exc:  # pragma: no cover
        raise ImportError(f"缺少依赖 {pkg}：{hint}") from exc


# ==========================================================================
# 1) 基础组件
# ==========================================================================
def build_llm(temperature: float = 0.0):
    _require("langchain_openai", "pip install langchain-openai")
    from langchain_openai import ChatOpenAI

    from configs import config

    return ChatOpenAI(
        model=config.LLM_MODEL,
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_BASE_URL,
        temperature=temperature,
        timeout=config.LLM_TIMEOUT,
    )


def slot_schema():
    """语义槽位的结构化输出模型。"""
    _require("pydantic", "pip install pydantic")
    from pydantic import BaseModel, Field

    class FilterItem(BaseModel):
        dimension: str
        op: str = "eq"
        value: Any = None

    class SlotExtraction(BaseModel):
        """把自然语言问题解析成结构化槽位。"""

        metrics: list[str] = []
        dimensions: list[str] = []
        filters: list[FilterItem] = []
        start: str | None = None
        end: str | None = None
        grain: str = "day"
        compare: str | None = None
        limit: int | None = None

    return SlotExtraction


# ==========================================================================
# 2) 语义解析链（LCEL）
# ==========================================================================
def build_parser_chain(catalog: MetricCatalog | None = None):
    _require("langchain_core", "pip install langchain-core")
    from langchain_core.prompts import ChatPromptTemplate

    catalog = catalog or load_catalog()
    Schema = slot_schema()
    llm = build_llm().with_structured_output(Schema)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "你是指标查询的语义解析器。只输出结构化结果，不要解释。\n"
         "规则：只能使用给定指标和维度；用户没说的字段留空；相对时间按【今天】换算。\n\n"
         "可用指标：\n{metrics}\n\n可用维度：\n{dims}"),
        ("human", "今天：{today}\n问题：{question}"),
    ])
    return prompt | llm


# ==========================================================================
# 3) 工具：注册表 -> LangChain StructuredTool
# ==========================================================================
def build_langchain_tools(catalog: MetricCatalog | None = None) -> list[Any]:
    _require("langchain_core", "pip install langchain-core")
    from langchain_core.tools import StructuredTool

    catalog = catalog or load_catalog()
    tools = []
    for spec in build_tools(catalog).values():
        tools.append(StructuredTool.from_function(
            func=spec.func,
            name=spec.name,
            description=spec.description,
        ))
    return tools


# ==========================================================================
# 4) ReAct Agent（LangGraph prebuilt）
# ==========================================================================
AGENT_PROMPT = """你是「智能指标助手」，帮用户用自然语言查询业务指标。

工作方式：
1. 先用 query_metric 查数，参数是 semantic query 的字段（metrics/dimensions/filters/start/end）；
2. 指标不清楚时先调 list_metrics 或 get_metric_definition 确认；
3. 概念类问题用 search_knowledge；
4. 拿到结果后用一两句话说明结论，附上关键数字。

铁律：不要自己编数字，所有数值必须来自 query_metric 的返回。
"""


def build_react_agent(catalog: MetricCatalog | None = None, checkpointer: Any = None):
    """ReAct Agent。

    多轮记忆用 LangGraph 官方的 checkpointer + thread_id，
    而不是 RunnableWithMessageHistory —— Agent 自己管理 messages 列表，
    再套一层历史注入会重复。
    """
    _require("langgraph", "pip install langgraph")
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.prebuilt import create_react_agent

    catalog = catalog or load_catalog()
    return create_react_agent(
        model=build_llm(),
        tools=build_langchain_tools(catalog),
        prompt=AGENT_PROMPT,
        checkpointer=checkpointer or MemorySaver(),
    )


# ==========================================================================
# 5) 带记忆的会话（LangGraph checkpointer + thread_id）
# ==========================================================================
def build_conversational_agent(catalog: MetricCatalog | None = None):
    return build_react_agent(catalog)


class ConversationalChatBI:
    """按 thread_id 维护多轮上下文的薄封装。

        bot = ConversationalChatBI()
        bot.ask("各套餐上个月的收入")
        bot.ask("那上个月呢")          # 同一个 thread_id，自动带上历史
    """

    def __init__(self, catalog: MetricCatalog | None = None):
        self.graph = build_conversational_agent(catalog)

    def ask(self, question: str, thread_id: str = "default") -> str:
        out = self.graph.invoke(
            {"messages": [("user", question)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        return out["messages"][-1].content


# ==========================================================================
# 6) 平行实现：LangChain 版 ChatBI
# ==========================================================================
class LangChainChatBI:
    """和 `chains.chatbi_chain.ChatBIAgent` 同接口，用于 A/B 对比。

        bot = LangChainChatBI()
        print(bot.answer("各套餐上个月的收入"))
    """

    def __init__(self, catalog: MetricCatalog | None = None):
        self.catalog = catalog or load_catalog()
        self._chain = build_parser_chain(self.catalog)

    def _to_query(self, slots: Any) -> SemanticQuery:
        filters = [
            Filter(dimension=f.dimension, op=f.op or "eq", value=f.value)
            for f in (slots.filters or [])
        ]
        return SemanticQuery(
            metrics=list(slots.metrics or []),
            dimensions=list(slots.dimensions or []),
            start=slots.start,
            end=slots.end,
            grain=slots.grain or "day",
            filters=filters,
            limit=slots.limit,
            compare=slots.compare,
        )

    def answer(self, question: str, today: str | None = None) -> dict:
        from datetime import date

        today = today or date.today().isoformat()
        slots = self._chain.invoke({
            "question": question,
            "today": today,
            "metrics": "\n".join(f"- {m.name}（{m.title}）" for m in self.catalog.metrics.values()),
            "dims": "\n".join(f"- {d.name}（{d.title}）" for d in self.catalog.dimensions.values()),
        })

        query = self._to_query(slots)
        if not query.metrics:
            return {"text": "没识别到指标，请补充要查哪个指标。", "sql": None, "rows": []}

        compiled = compile_query(query, self.catalog)
        result = run_sql(compiled.sql, compiled.params)
        return {
            "text": f"查询返回 {result.row_count} 行。",
            "sql": compiled.sql,
            "columns": result.columns,
            "rows": result.rows,
            "slots": json.loads(slots.model_dump_json()),
        }

    def ask_agent(self, question: str, thread_id: str = "default") -> str:
        """走完整的 ReAct Agent（会自主调工具，带多轮记忆）。"""
        return ConversationalChatBI(self.catalog).ask(question, thread_id)
