# chatbi-agent · 指标语义层驱动的对话式数据分析

> 基于 [dynamiclu/Langchain-ChatBI](https://github.com/dynamiclu/Langchain-ChatBI) 的思路二开：
> 保留"自然语言问数"的目标和工程骨架，把核心链路重写成 **指标语义层 + Agent 编排**。

核心主张：**不让大模型直接写 SQL，而是让它填「语义查询 DSL」，再由确定性编译器生成 SQL。**
口径可控、结果可测、出错可定位。

---

## 快速开始

### 第一次拿到代码（clone 后必做）

```powershell
git clone https://github.com/zhangqianbpeng/chatbi-agent.git
cd chatbi-agent

python main_webui.py --seed      # ① 生成演示数据库（data/chatbi.db）
python main_webui.py             # ② 启动，浏览器打开 http://127.0.0.1:8080
```

> 仓库里**不含** `data/chatbi.db`（二进制文件不入库），所以必须先跑一次 `--seed`，它会用固定随机种子生成 13,176 行 2024 年全年的 SaaS 演示数据。

### 配置大模型（可选）

```powershell
Copy-Item .env.example .env
# 编辑 .env，填入 CHATBI_LLM_API_KEY
```

不配也能跑，走规则解析；配了自动切换到语义解析。

### 日常命令

```powershell
python main_webui.py                          # 启动 Web 界面（默认 8080）
python main_webui.py "各套餐上个月的收入"      # 单次问答
python main_webui.py -i                       # 命令行交互
python main_webui.py --port 9000              # 换端口
python main_webui.py --seed                   # 重建演示数据
```

PyCharm：打开项目 → 解释器选本机 Python → 右键 `main_webui.py` → Run。

---

## 目录结构

```
chatbi-agent/
├── chains/                  # 链路层
│   ├── chatbi_chain.py        Agent 状态机（意图→解析→编译→执行→生成）
│   ├── intent.py              意图识别 + 槽位抽取（规则）
│   ├── llm_parser.py          槽位抽取（大模型，可选）
│   ├── timeparse.py           中文时间解析
│   ├── present.py             结果摘要 + 图表配置
│   └── tools.py               工具注册表
├── common/                  # 公共
│   ├── web.py                 HTTP 服务（标准库）
│   ├── cli.py                 命令行渲染
│   └── session.py             多轮会话（槽位继承）
├── configs/
│   └── config.py              配置（.env 自动加载）
├── knowledge/               # 知识
│   ├── metrics/*.yaml         指标定义（加指标 = 加文件）
│   ├── docs/*.md              口径文档（RAG 语料）
│   └── retriever.py           口径检索
├── models/
│   └── llm_client.py          OpenAI 兼容客户端（urllib 实现）
├── query_data/              # 数据
│   ├── models.py              Metric / Dimension / SemanticQuery
│   ├── loader.py              指标加载 + 别名归一
│   ├── compiler.py            DSL → SQL
│   ├── query.py               只读执行 + 安全守卫
│   └── seed.py                演示数据生成
├── integrations/            # 可选：LangChain / LlamaIndex 平行实现
├── eval/                    # 评测
├── tests/
├── static/index.html
├── data/chatbi.db
└── main_webui.py            # 唯一入口
```

---

## 链路

```
用户问题
   │
   ▼
[意图识别] ──闲聊──▶ 直接回复
   │        └─知识──▶ [口径检索] ──▶ 回复（附来源）
   ▼
[语义解析]  规则解析 + LLM 结构化抽取
   │        产出：指标 / 维度 / 过滤 / 时间 / 对比
   ▼
[语义查询 DSL]  SemanticQuery
   │
   ▼
[校验] 能力不匹配 ──▶ 澄清追问
   ▼
[SQL 编译器]  DSL ⇄ 确定性 SQL（参数化）
   ▼
[只读执行]  白名单 + 强制 LIMIT + mode=ro
   │        失败 ──▶ 自愈重试（放宽排序 → 放宽过滤 → 退化为总量）
   ▼
[结果生成]  自然语言摘要 + 图表配置
```

---

## 关键设计

### 1. 为什么让模型填 DSL，而不是直接写 SQL

| | 直接 Text2SQL | 语义层 + DSL |
|---|---|---|
| 口径一致性 | 每次生成的 SQL 可能不同 | 表达式固定，结果稳定 |
| 可测试性 | 只能端到端看结果 | 编译器可单测 |
| 出错定位 | 只能看 SQL | 能区分"识别错"还是"编译错" |
| 权限控制 | 要解析 SQL | 只允许查已定义的指标 |

### 2. 主链路为什么自己写

这条链路是确定性 DAG，自己写 200 行能一行行讲清楚；套框架会把调用栈藏起来。
但 `integrations/` 里有两套**完整的平行实现**（LCEL + ReAct Agent / LlamaIndex 路由引擎），
三套共用同一个编译器，可以跑同一套题对比：

```powershell
python -m eval.compare --all
```

> 这两套需要 `pip install` 依赖，当前开发机离线，**未运行验证**。

### 3. 比率指标不能跨时间累加

人均收入的"总计"没有意义。`knowledge/metrics/arpu.yaml` 标了 `additive: false`，
摘要会输出"区间均值"而不是"合计"。

### 4. 多轮不拼聊天记录，继承结构化槽位

```
你：各套餐上个月的收入     → 2024年11月 按套餐拆分
你：那上个月呢            → 继承 指标+维度，只换时间
你：换成企业版            → 继承指标，过滤换掉，放弃分组
你：再按区域拆            → 继承指标+过滤，分组换成区域
```

---

## 评测

```powershell
python -m eval.run_eval          # 规则解析
python -m eval.run_eval --llm    # 大模型解析（需 Key）
python -m unittest discover -s tests -v
```

当前 18 条回归用例全通过，18 条单测全通过。

**已知不足**（故意留着，面试要能讲）：
- 时间表达不支持"上半年""Q3""双十一"
- 不支持多实体对比（"专业版和企业版哪个收入高"）
- 条件过滤只支持等值，"收入超过70万"会被忽略
- 多轮只支持槽位继承，不支持跨轮指代

---

## 加一个指标

新建 `knowledge/metrics/sessions_per_user.yaml`：

```yaml
name: sessions_per_user
title: 人均会话次数
expression: SUM(sessions) * 1.0 / NULLIF(SUM(active_users), 0)
source: fact_usage
unit: 次/人
aliases: [人均会话, 使用深度]
description: 会话数 / 活跃用户数，衡量产品使用深度
dimensions: [plan, channel, region]
precision: 2
additive: false
```

不用改代码，重启后就能问"各套餐的人均会话次数"。

---

## 演示数据

`data/chatbi.db` 是脚本生成的 SaaS 增长数据，非真实业务：

- 2024-01-01 ~ 2024-12-31，13,176 行
- 套餐（免费/专业/企业）× 渠道（官网/销售/伙伴）× 区域（华东/华北/华南/西南）
- 指标：收入、活跃用户数、会话数、升级订单数、人均收入、升级转化率
- 生成逻辑见 `query_data/seed.py`，固定随机种子，可重复执行
