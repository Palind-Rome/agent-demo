"""
Demo: 文件操作 - Agent 在沙箱中创建项目结构、读写多个文件

展示沙箱能力:
- files.write_file() 写入文件
- files.read_file() 读取文件
- commands.run() 执行 shell 命令（ls, cat, tree）
- Agent 动态生成多文件项目

工作流:
  create → generate_project → write_files → verify → analyze → cleanup
"""

import asyncio
import json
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


# ==================== 状态定义 ====================

class FileOpsState(TypedDict):
    sandbox: Sandbox | None
    task: str
    file_plan: str          # LLM 生成的文件规划 (JSON)
    files_written: list     # 已写入的文件路径列表
    verify_output: str      # 验证输出
    analysis: str
    success: bool


# ==================== 节点 ====================

async def create(state: FileOpsState) -> FileOpsState:
    print("\n🔧 [create] 创建沙箱...")
    sandbox = await create_sandbox_instance()
    return {**state, "sandbox": sandbox}


async def generate_project(state: FileOpsState) -> FileOpsState:
    """让 LLM 规划一个 Python 项目的文件结构"""
    print("\n🧠 [generate] LLM 规划项目结构...")

    llm = build_llm()
    prompt = f"""你是一个 Python 项目架构师。请根据以下需求，规划一个小型 Python 项目的文件结构。

需求: {state['task']}

请以 JSON 数组格式返回，每个元素包含 path 和 content:
[
  {{"path": "/project/main.py", "content": "...完整代码..."}},
  {{"path": "/project/utils.py", "content": "...完整代码..."}},
  {{"path": "/project/README.md", "content": "...文档内容..."}}
]

要求:
1. 至少包含 3 个文件（main.py + 至少一个模块 + README.md）
2. main.py 是入口文件，可直接运行，用 print() 输出结果
3. 模块之间要有 import 关系
4. 代码要能正确运行
5. 只返回 JSON 数组，第一个字符必须是 [，最后一个字符必须是 ]
6. 绝对不要写任何中文解释、说明文字"""

    response = await llm.ainvoke(prompt)
    file_plan = clean_code_block(response.content)

    # 尝试提取 JSON
    if not file_plan.startswith("["):
        # 找到第一个 [ 和最后一个 ]
        start = file_plan.find("[")
        end = file_plan.rfind("]")
        if start != -1 and end != -1:
            file_plan = file_plan[start:end + 1]

    print(f"   规划文件数: {file_plan.count('path')}")
    return {**state, "file_plan": file_plan}


async def write_files(state: FileOpsState) -> FileOpsState:
    """将规划的文件写入沙箱"""
    print("\n📝 [write] 写入文件到沙箱...")

    sandbox = state["sandbox"]
    if sandbox is None:
        raise RuntimeError("沙箱未初始化")

    try:
        files = json.loads(state["file_plan"])
    except json.JSONDecodeError as e:
        print(f"   ❌ JSON 解析失败: {e}")
        return {**state, "files_written": [], "success": False}

    written = []
    for f in files:
        path = f["path"]
        content = f["content"]

        # 确保目录存在
        dir_path = "/".join(path.split("/")[:-1])
        if dir_path:
            await sandbox.commands.run(f"mkdir -p {dir_path}")

        await sandbox.files.write_file(path, content)
        written.append(path)
        print(f"   ✅ 写入: {path} ({len(content)} bytes)")

    return {**state, "files_written": written}


async def verify(state: FileOpsState) -> FileOpsState:
    """验证：列出文件树 + 运行 main.py"""
    print("\n🔍 [verify] 验证项目...")

    sandbox = state["sandbox"]
    if sandbox is None:
        raise RuntimeError("沙箱未初始化")

    outputs = []

    # 1. 列出项目文件
    ls_exec = await sandbox.commands.run("find /project -type f 2>/dev/null || ls -la /project/")
    ls_out, _ = format_execution(ls_exec)
    outputs.append(f"=== 文件列表 ===\n{ls_out}")
    print(f"   文件列表:\n{ls_out}")

    # 2. 读取每个文件的内容
    for fpath in state["files_written"]:
        try:
            content = await sandbox.files.read_file(fpath)
            outputs.append(f"\n=== {fpath} ===\n{content}")
            print(f"   读取 {fpath}: {len(content)} bytes")
        except Exception as e:
            outputs.append(f"\n=== {fpath} === [读取失败: {e}]")

    # 3. 运行 main.py
    main_path = next(
        (f for f in state["files_written"] if f.endswith("main.py")),
        state["files_written"][0] if state["files_written"] else None,
    )

    if main_path:
        print(f"\n   ▶ 运行 {main_path}...")
        # 切换到项目目录执行，确保 import 能找到同目录模块
        project_dir = "/".join(main_path.split("/")[:-1])
        run_exec = await sandbox.commands.run(f"cd {project_dir} && python3 {main_path}")
        run_out, success = format_execution(run_exec)
        outputs.append(f"\n=== 运行输出 ===\n{run_out}")
        print(f"   运行输出: {run_out[:300]}")
    else:
        success = False
        outputs.append("\n=== 无可运行文件 ===")

    return {**state, "verify_output": "\n".join(outputs), "success": success}


async def analyze(state: FileOpsState) -> FileOpsState:
    """LLM 分析文件操作结果"""
    print("\n📊 [analyze] 分析结果...")

    llm = build_llm()
    prompt = f"""请用中文简洁分析这次文件操作的结果。

任务: {state['task']}
写入的文件: {state['files_written']}
验证输出:
{state['verify_output'][:1500]}

用 2-3 句话总结：项目结构是否合理？代码是否能正确运行？"""

    response = await llm.ainvoke(prompt)
    analysis = response.content.strip()
    print(f"   分析: {analysis}")

    return {**state, "analysis": analysis}


async def cleanup(state: FileOpsState) -> FileOpsState:
    print("\n🧹 [cleanup] 清理沙箱...")
    await safe_cleanup(state.get("sandbox"))
    return {**state, "sandbox": None}


# ==================== 构建工作流 ====================

def build_workflow():
    graph = StateGraph(FileOpsState)

    graph.add_node("create", create)
    graph.add_node("generate_project", generate_project)
    graph.add_node("write_files", write_files)
    graph.add_node("verify", verify)
    graph.add_node("analyze", analyze)
    graph.add_node("cleanup", cleanup)

    graph.set_entry_point("create")
    graph.add_edge("create", "generate_project")
    graph.add_edge("generate_project", "write_files")
    graph.add_edge("write_files", "verify")
    graph.add_edge("verify", "analyze")
    graph.add_edge("analyze", "cleanup")
    graph.add_edge("cleanup", END)

    return graph.compile()


# ==================== 主函数 ====================

async def main():
    print("=" * 60)
    print("📁 Demo: Agent 文件操作 - 在沙箱中生成完整项目")
    print("=" * 60)

    task = "创建一个简单的 Python 计算器项目：包含加减乘除运算模块、主程序调用演示、README 文档"

    print(f"\n📝 任务: {task}")
    print("-" * 60)

    app = build_workflow()
    initial_state: FileOpsState = {
        "sandbox": None,
        "task": task,
        "file_plan": "",
        "files_written": [],
        "verify_output": "",
        "analysis": "",
        "success": False,
    }

    final = initial_state
    try:
        async for state in app.astream(initial_state, stream_mode="values"):
            final = state
    except Exception as e:
        print(f"\n❌ 出错: {e}")
        await safe_cleanup(final.get("sandbox"))
        raise

    print("\n" + "=" * 60)
    print("📊 最终结果")
    print("=" * 60)
    print(f"任务: {final['task']}")
    print(f"写入文件: {final['files_written']}")
    print(f"分析: {final['analysis']}")
    print(f"状态: {'✅ 成功' if final['success'] else '❌ 失败'}")


if __name__ == "__main__":
    asyncio.run(main())
