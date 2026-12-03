"""可选编排/检索后端适配层。

主链路完全零依赖（chains/graph.py）；
这里放的是 LangChain / LangGraph / LlamaIndex 的第二套实现，
装了对应包才生效，用于 A/B 对比和面试演示。

    from integrations.langchain_backend import build_langgraph_agent
    from integrations.llamaindex_backend import build_nl_sql_engine
"""
