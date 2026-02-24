"""
Demo: 错误自修正 - 故意给模糊任务，展示 Agent 面对执行错误时的自我修正能力

展示 Agent 能力:
- 面对故意的模糊/困难任务，LLM 可能生成有 bug 的代码
- 沙箱执行报错后，Agent 将错误信息反馈给 LLM
- LLM 分析错误原因，生成修复后的代码
- 循环重试直到成功或达到最大次数

这是 Agent 最核心的特征之一: 自我修正 (Self-correction)

工作流:
  create → generate → execute ─┬─ 失败 → generate（重试循环）
                                └─ 成功 → analyze → cleanup
"""

import asyncio
from typing import TypedDict

from langgraph.graph import END, StateGraph
from opensandbox import Sandbox

from shared import (
    build_llm,
    clean_code_block,
    create_sandbox_instance,
    format_execution,
    safe_cleanup,
)


class ErrorRecoveryState(TypedDict):
    sandbox: Sandbox | None
    task: str
    code: str
    run_output: str
    analysis: str
    attempt: int
    max_attempts: int
    success: bool
    history: list  # 记录每次尝试的代码和错误，便于观察自修正过程


async def create(state: ErrorRecoveryState) -> ErrorRecoveryState:
    print("\n🔧 [create] 创建沙箱...")
    sandbox = await create_sandbox_instance()
    return {**state, "sandbox": sandbox}


async def generate(state: ErrorRecoveryState) -> ErrorRecoveryState:
    """LLM 生成或修复代码"""
    attempt = state["attempt"]
    last_output = state.get("run_output", "")
    history = state.get("history", [])

    llm = build_llm()

    if attempt == 0:
        print(f"\n🧠 [generate] 第 1 次尝试，生成代码...")
        prompt = f"""你是 Python 编程专家。请根据以下任务生成代码。

任务: {state['task']}

环境限制:
- 只有 Python 标准库可用（没有 requests、pandas、numpy 等第三方包）
- 网络功能请使用 urllib.request
- 数据处理请使用 csv、json、collections 等标准库

要求:
1. 直接返回可执行的 Python 代码
2. 用 print() 输出结果
3. 不要 markdown 代码块标记

【重要】只返回纯 Python 代码，第一行必须是 import 或 Python 语句。绝对不要写任何中文解释:"""
    else:
        print(f"\n🧠 [generate] 第 {attempt + 1} 次尝试，修复代码...")

        # 构建历史记录供 LLM 参考
        history_text = ""
        for i, h in enumerate(history):
            history_text += f"\n--- 第 {i + 1} 次尝试 ---\n代码:\n{h['code'][:300]}\n错误:\n{h['error'][:300]}\n"

        prompt = f"""代码执行失败了。请仔细分析错误并修复。

任务: {state['task']}

环境限制:
- 只有 Python 标准库可用（没有 requests、pandas、numpy、tabulate 等第三方包）
- 如果之前 import 某个库失败，说明该库不可用，必须换用标准库替代
- 网络功能用 urllib.request，数据处理用 csv/json/collections

历次尝试记录:
{history_text}

最新一次的完整错误输出:
{last_output}

请仔细分析失败原因，特别注意 ModuleNotFoundError 表示该模块不可用。
返回修复后的完整 Python 代码。
【重要】只返回修复后的纯 Python 代码，第一行必须是 import 或 Python 语句。不要任何中文解释:"""

    response = await llm.ainvoke(prompt)
    code = clean_code_block(response.content)

    print(f"   生成的代码:\n   {code[:200]}{'...' if len(code) > 200 else ''}")
    return {**state, "code": code, "attempt": attempt + 1}


async def execute(state: ErrorRecoveryState) -> ErrorRecoveryState:
    """在沙箱中执行代码"""
    attempt = state["attempt"]
    print(f"\n⚡ [execute] 执行代码（第 {attempt} 次）...")

    sandbox = state["sandbox"]
    if sandbox is None:
        raise RuntimeError("沙箱未初始化")

    await sandbox.files.write_file("/tmp/task.py", state["code"])
    execution = await sandbox.commands.run("python3 /tmp/task.py")
    output, success = format_execution(execution)

    print(f"   输出: {output[:400]}{'...' if len(output) > 400 else ''}")
    print(f"   状态: {'✅ 成功' if success else '❌ 失败'}")

    # 记录历史
    history = list(state.get("history", []))
    history.append({
        "attempt": attempt,
        "code": state["code"],
        "output": output,
        "error": output if not success else "",
        "success": success,
    })

    return {**state, "run_output": output, "success": success, "history": history}


def decide_next(state: ErrorRecoveryState) -> str:
    if not state["success"] and state["attempt"] < state["max_attempts"]:
        print(f"\n🔄 [decide] 第 {state['attempt']} 次失败，还有 {state['max_attempts'] - state['attempt']} 次机会，重试...")
        return "retry"

    if state["success"]:
        print(f"\n✅ [decide] 第 {state['attempt']} 次尝试成功！")
    else:
        print(f"\n⛔ [decide] 已达最大尝试次数 {state['max_attempts']}，放弃")
    return "analyze"


async def analyze(state: ErrorRecoveryState) -> ErrorRecoveryState:
    """分析整个自修正过程"""
    print("\n📊 [analyze] 分析自修正过程...")

    llm = build_llm()
    history = state.get("history", [])

    history_summary = ""
    for h in history:
        status = "成功" if h["success"] else "失败"
        history_summary += f"第 {h['attempt']} 次（{status}）: {h['output'][:200]}\n"

    prompt = f"""请用中文分析这个 Agent 的自修正过程。

任务: {state['task']}
总尝试次数: {state['attempt']}
最终结果: {'成功' if state['success'] else '失败'}

各次尝试记录:
{history_summary}

请分析:
1. 每次失败的原因是什么？
2. Agent 是如何修复的？
3. 这体现了 Agent 的什么能力？

用 3-5 句话总结:"""

    response = await llm.ainvoke(prompt)
    analysis = response.content.strip()
    print(f"   分析: {analysis}")

    return {**state, "analysis": analysis}


async def cleanup(state: ErrorRecoveryState) -> ErrorRecoveryState:
    print("\n🧹 [cleanup] 清理沙箱...")
    await safe_cleanup(state.get("sandbox"))
    return {**state, "sandbox": None}


def build_workflow():
    graph = StateGraph(ErrorRecoveryState)

    graph.add_node("create", create)
    graph.add_node("generate", generate)
    graph.add_node("execute", execute)
    graph.add_node("analyze", analyze)
    graph.add_node("cleanup", cleanup)

    graph.set_entry_point("create")
    graph.add_edge("create", "generate")
    graph.add_edge("generate", "execute")

    graph.add_conditional_edges(
        "execute",
        decide_next,
        {"retry": "generate", "analyze": "analyze"},
    )

    graph.add_edge("analyze", "cleanup")
    graph.add_edge("cleanup", END)

    return graph.compile()


async def main():
    print("=" * 60)
    print("🔄 Demo: 错误自修正 - Agent 面对困难任务的自我修复能力")
    print("=" * 60)

    # 给一个更容易触发错误的任务：涉及网络请求（沙箱无网络）+ 复杂逻辑
    task = (
        "用 requests 库从 https://jsonplaceholder.typicode.com/posts 获取数据，"
        "解析 JSON，统计每个 userId 的帖子数量，"
        "然后把结果按帖子数量降序排列并用表格格式打印。"
        "注意：如果网络请求失败，改用自己模拟的数据完成同样的分析。"
    )

    print(f"\n📝 任务（故意给的模糊/复杂任务）:\n   {task}")
    print("-" * 60)

    app = build_workflow()
    initial: ErrorRecoveryState = {
        "sandbox": None,
        "task": task,
        "code": "",
        "run_output": "",
        "analysis": "",
        "attempt": 0,
        "max_attempts": 4,  # 给更多次机会
        "success": False,
        "history": [],
    }

    final = initial
    try:
        async for state in app.astream(initial, stream_mode="values"):
            final = state
    except Exception as e:
        print(f"\n❌ 出错: {e}")
        await safe_cleanup(final.get("sandbox"))
        raise

    print("\n" + "=" * 60)
    print("📊 最终结果")
    print("=" * 60)
    print(f"\n任务: {final['task']}")
    print(f"\n尝试次数: {final['attempt']} / {final['max_attempts']}")
    print(f"最终状态: {'✅ 成功' if final['success'] else '❌ 失败'}")
    print(f"\n执行输出:\n{final['run_output']}")
    print(f"\n自修正过程分析:\n{final['analysis']}")

    # 打印详细历史
    print(f"\n{'=' * 60}")
    print("📜 尝试历史")
    print("=" * 60)
    for h in final.get("history", []):
        status = "✅ 成功" if h["success"] else "❌ 失败"
        print(f"\n--- 第 {h['attempt']} 次 [{status}] ---")
        print(f"代码:\n{h['code'][:300]}{'...' if len(h['code']) > 300 else ''}")
        print(f"输出: {h['output'][:200]}")


if __name__ == "__main__":
    asyncio.run(main())
