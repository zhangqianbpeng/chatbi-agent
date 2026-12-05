"""验证 LangChain 后端是否真的能跑通。

    python scripts/verify_langchain.py

三步验证，从浅到深：
  A. 结构化槽位（1 次 API 调用）—— 能不能把问题变成槽位
  B. 完整问答（槽位 → DSL → SQL → 结果）
  C. ReAct Agent 多轮（多次 API 调用，会自己选工具）

全绿 = LangChain 后端可用。
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import config  # noqa: E402

TOTAL = 0
PASSED = 0


def ok(name: str, detail: str = "") -> None:
    global TOTAL, PASSED
    TOTAL += 1
    PASSED += 1
    print(f"  [PASS] {name}" + (f"  ({detail})" if detail else ""))


def fail(name: str, exc: BaseException) -> None:
    global TOTAL
    TOTAL += 1
    print(f"  [FAIL] {name}")
    print("         " + f"{type(exc).__name__}: {exc}".replace("\n", "\n         "))


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

    print("=" * 64)
    print("LangChain 后端验证")
    print(f"  模型    {config.LLM_MODEL}")
    print(f"  地址    {config.LLM_BASE_URL}")
    print(f"  Key     {'已配置' if config.LLM_API_KEY else '未配置 ← 先填 .env'}")
    print("=" * 64)

    if not config.LLM_API_KEY:
        print("\n没有 API Key，后面的测试都会失败。先在 .env 里填 CHATBI_LLM_API_KEY。")
        return 1

    # ---------------- A. 结构化槽位 ----------------
    print("\nA. 结构化槽位提取（with_structured_output）")
    try:
        t0 = time.perf_counter()
        from integrations.langchain_backend import LangChainChatBI

        bot = LangChainChatBI()
        out = bot.answer("各套餐上个月的收入", today="2024-12-31")
        ms = (time.perf_counter() - t0) * 1000
        if not out.get("sql"):
            raise RuntimeError(f"没有生成 SQL，返回：{out}")
        ok("槽位 → DSL → SQL", f"{ms:.0f}ms, {len(out.get('rows') or [])} 行")
        print(f"         SQL: {out['sql'][:110]}")
    except Exception as exc:
        fail("槽位 → DSL → SQL", exc)
        traceback.print_exc()
        print("\n后面的测试依赖这一步，先修这个。")
        return 1

    # ---------------- B. 一道真实问题 ----------------
    print("\nB. 口语化问题（规则做不到的那种）")
    try:
        t0 = time.perf_counter()
        out = bot.answer("这个月赚了多少钱", today="2024-12-31")
        ms = (time.perf_counter() - t0) * 1000
        rows = out.get("rows") or []
        if not rows:
            raise RuntimeError(f"没有查到数据：{out}")
        ok("口语 → 指标映射", f"{ms:.0f}ms, {rows[0]}")
    except Exception as exc:
        fail("口语 → 指标映射", exc)

    # ---------------- C. ReAct Agent 多轮 ----------------
    print("\nC. ReAct Agent（自主调工具，多轮记忆）")
    try:
        from integrations.langchain_backend import ConversationalChatBI

        conv = ConversationalChatBI()
        t0 = time.perf_counter()
        a1 = conv.ask("各套餐上个月的收入", thread_id="verify")
        ms1 = (time.perf_counter() - t0) * 1000
        ok("第 1 轮", f"{ms1:.0f}ms")
        print("         答：" + a1[:100].replace("\n", " "))

        t0 = time.perf_counter()
        a2 = conv.ask("那上个月呢", thread_id="verify")
        ms2 = (time.perf_counter() - t0) * 1000
        ok("第 2 轮（带记忆）", f"{ms2:.0f}ms")
        print("         答：" + a2[:100].replace("\n", " "))
    except Exception as exc:
        fail("ReAct Agent 多轮", exc)
        print("         注意：这一步失败不影响 A/B，A/B 才是主链路。")

    # ---------------- 汇总 ----------------
    print("\n" + "=" * 64)
    print(f"结果：{PASSED}/{TOTAL} 通过")
    if PASSED == TOTAL:
        print("LangChain 后端可用。可以跑：python -m eval.compare --all")
    print("=" * 64)
    return 0 if PASSED == TOTAL else 1


if __name__ == "__main__":
    raise SystemExit(main())
