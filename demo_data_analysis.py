"""
Demo: 多步骤数据分析 - Agent 在同一个沙箱中执行多轮代码（生成→处理→统计）

展示沙箱能力:
- 同一个沙箱内多次代码执行（状态/文件持久化）
- 第一步生成数据 → 第二步处理 → 第三步统计分析
- 文件在沙箱内跨步骤共享

与 main.py 的核心区别:
- main.py 只有 1 次代码生成+执行
- 本 demo 有 3 轮连续的代码生成+执行，每一轮基于上一轮的产出

工作流:
  create → step1_generate → step1_exec → step2_generate → step2_exec → step3_generate → step3_exec → summarize → cleanup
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


class DataState(TypedDict):
    sandbox: Sandbox | None
    topic: str           # 分析主题
    step: int            # 当前步骤 (1, 2, 3)
    step1_code: str
    step1_output: str
    step2_code: str
    step2_output: str
    step3_code: str
    step3_output: str
    summary: str
    success: bool


async def create(state: DataState) -> DataState:
    print("\n🔧 [create] 创建沙箱...")
    sandbox = await create_sandbox_instance()
    return {**state, "sandbox": sandbox}


async def step1_generate(state: DataState) -> DataState:
    """第一步：LLM 生成数据创建代码"""
    print("\n🧠 [step1-gen] 生成数据创建代码...")

    llm = build_llm()
    prompt = f"""你是 Python 数据分析专家。

主题: {state['topic']}

这是三步分析的第一步：生成模拟数据。
请生成 Python 代码来创建模拟数据，并保存为 CSV 文件 /tmp/data.csv。

要求:
1. 使用 Python 标准库（csv, random）生成数据，不要用 pandas
2. 数据要合理、有意义，至少 50 行
3. 保存到 /tmp/data.csv
4. print() 输出数据基本信息（行数、列名、前 3 行预览）

【重要】只返回纯 Python 代码，第一行必须是 import 语句或 Python 代码。绝对不要写任何中文解释。"""

    response = await llm.ainvoke(prompt)
    code = clean_code_block(response.content)

    print(f"   代码预览: {code[:150]}...")
    return {**state, "step1_code": code}


async def step1_exec(state: DataState) -> DataState:
    """执行第一步"""
    print("\n⚡ [step1-exec] 执行数据生成...")

    sandbox = state["sandbox"]
    if sandbox is None:
        raise RuntimeError("沙箱未初始化")

    await sandbox.files.write_file("/tmp/step1.py", state["step1_code"])
    execution = await sandbox.commands.run("python3 /tmp/step1.py")
    output, success = format_execution(execution)

    print(f"   输出: {output[:300]}")
    print(f"   状态: {'✅' if success else '❌'}")

    # 验证文件存在
    check = await sandbox.commands.run("wc -l /tmp/data.csv 2>/dev/null || echo 'FILE NOT FOUND'")
    check_out, _ = format_execution(check)
    print(f"   数据文件: {check_out.strip()}")

    return {**state, "step1_output": output, "success": success}


async def step2_generate(state: DataState) -> DataState:
    """第二步：LLM 生成数据处理代码"""
    print("\n🧠 [step2-gen] 生成数据处理代码...")

    llm = build_llm()
    prompt = f"""你是 Python 数据分析专家。

主题: {state['topic']}

第一步已生成数据并保存在 /tmp/data.csv。
第一步的输出: {state['step1_output'][:500]}

这是第二步：数据清洗和处理。
请生成 Python 代码来读取 /tmp/data.csv，进行数据处理，并保存处理后的结果到 /tmp/processed.csv。

要求:
1. 使用标准库（csv）读取数据
2. 进行有意义的处理（去重、计算新列、过滤异常值等）
3. 保存处理结果到 /tmp/processed.csv
4. print() 输出处理统计（处理前后行数对比、新增了什么列等）

【重要】只返回纯 Python 代码，第一行必须是 import 语句或 Python 代码。绝对不要写任何中文解释。"""

    response = await llm.ainvoke(prompt)
    code = clean_code_block(response.content)

    print(f"   代码预览: {code[:150]}...")
    return {**state, "step2_code": code}


async def step2_exec(state: DataState) -> DataState:
    """执行第二步"""
    print("\n⚡ [step2-exec] 执行数据处理...")

    sandbox = state["sandbox"]
    if sandbox is None:
        raise RuntimeError("沙箱未初始化")

    await sandbox.files.write_file("/tmp/step2.py", state["step2_code"])
    execution = await sandbox.commands.run("python3 /tmp/step2.py")
    output, success = format_execution(execution)

    print(f"   输出: {output[:300]}")
    print(f"   状态: {'✅' if success else '❌'}")

    return {**state, "step2_output": output, "success": success}


async def step3_generate(state: DataState) -> DataState:
    """第三步：LLM 生成统计分析代码"""
    print("\n🧠 [step3-gen] 生成统计分析代码...")

    llm = build_llm()
    prompt = f"""你是 Python 数据分析专家。

主题: {state['topic']}

前两步已完成:
- 第一步（生成数据）: {state['step1_output'][:300]}
- 第二步（数据处理）: {state['step2_output'][:300]}

处理后的数据在 /tmp/processed.csv。

这是第三步：统计分析 + 生成报告。
请生成 Python 代码来分析 /tmp/processed.csv，并输出统计报告。

要求:
1. 使用标准库读取 /tmp/processed.csv
2. 计算：均值、中位数、最大/最小值、标准差等统计量
3. 找出数据中的有趣模式或规律
4. 生成一个文本报告保存到 /tmp/report.txt
5. print() 输出完整报告内容

【重要】只返回纯 Python 代码，第一行必须是 import 语句或 Python 代码。绝对不要写任何中文解释。"""

    response = await llm.ainvoke(prompt)
    code = clean_code_block(response.content)

    print(f"   代码预览: {code[:150]}...")
    return {**state, "step3_code": code}


async def step3_exec(state: DataState) -> DataState:
    """执行第三步"""
    print("\n⚡ [step3-exec] 执行统计分析...")

    sandbox = state["sandbox"]
    if sandbox is None:
        raise RuntimeError("沙箱未初始化")

    await sandbox.files.write_file("/tmp/step3.py", state["step3_code"])
    execution = await sandbox.commands.run("python3 /tmp/step3.py")
    output, success = format_execution(execution)

    print(f"   输出: {output[:500]}")
    print(f"   状态: {'✅' if success else '❌'}")

    # 读取报告
    try:
        report = await sandbox.files.read_file("/tmp/report.txt")
        print(f"   报告文件: {len(report)} bytes")
    except Exception:
        print("   报告文件: 未生成")

    return {**state, "step3_output": output, "success": success}


async def summarize(state: DataState) -> DataState:
    """LLM 总结整个三步分析"""
    print("\n📊 [summarize] 总结分析全流程...")

    llm = build_llm()
    prompt = f"""请用中文总结这个三步数据分析流程的结果。

主题: {state['topic']}

第一步（数据生成）输出:
{state['step1_output'][:300]}

第二步（数据处理）输出:
{state['step2_output'][:300]}

第三步（统计分析）输出:
{state['step3_output'][:500]}

用 3-4 句话总结整个流程和关键发现:"""

    response = await llm.ainvoke(prompt)
    summary = response.content.strip()
    print(f"   总结: {summary}")

    return {**state, "summary": summary}


async def cleanup(state: DataState) -> DataState:
    print("\n🧹 [cleanup] 清理沙箱...")
    await safe_cleanup(state.get("sandbox"))
    return {**state, "sandbox": None}


def build_workflow():
    graph = StateGraph(DataState)

    graph.add_node("create", create)
    graph.add_node("step1_gen", step1_generate)
    graph.add_node("step1_exec", step1_exec)
    graph.add_node("step2_gen", step2_generate)
    graph.add_node("step2_exec", step2_exec)
    graph.add_node("step3_gen", step3_generate)
    graph.add_node("step3_exec", step3_exec)
    graph.add_node("summarize", summarize)
    graph.add_node("cleanup", cleanup)

    graph.set_entry_point("create")
    graph.add_edge("create", "step1_gen")
    graph.add_edge("step1_gen", "step1_exec")
    graph.add_edge("step1_exec", "step2_gen")
    graph.add_edge("step2_gen", "step2_exec")
    graph.add_edge("step2_exec", "step3_gen")
    graph.add_edge("step3_gen", "step3_exec")
    graph.add_edge("step3_exec", "summarize")
    graph.add_edge("summarize", "cleanup")
    graph.add_edge("cleanup", END)

    return graph.compile()


async def main():
    print("=" * 60)
    print("📈 Demo: 多步骤数据分析 - 同一沙箱内三轮代码执行")
    print("=" * 60)

    topic = "某班级 50 名学生的期末考试成绩（语文、数学、英语三科）"

    print(f"\n📝 分析主题: {topic}")
    print("-" * 60)

    app = build_workflow()
    initial: DataState = {
        "sandbox": None,
        "topic": topic,
        "step": 0,
        "step1_code": "",
        "step1_output": "",
        "step2_code": "",
        "step2_output": "",
        "step3_code": "",
        "step3_output": "",
        "summary": "",
        "success": False,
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
    print("📊 三步分析完成")
    print("=" * 60)
    print(f"\n主题: {final['topic']}")
    print(f"\n流程总结:\n{final['summary']}")
    print(f"\n状态: {'✅ 成功' if final['success'] else '❌ 失败'}")


if __name__ == "__main__":
    asyncio.run(main())
