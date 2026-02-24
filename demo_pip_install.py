"""
Demo: 动态包安装 - Agent 生成需要第三方库的代码，沙箱内 pip install 后执行

展示沙箱能力:
- commands.run("pip install ...") 在沙箱内安装第三方包
- 代码依赖第三方库（numpy, matplotlib 等）
- Agent 能在代码中自动 import 并使用这些库
- 沙箱环境独立，安装不影响宿主机

工作流:
  create → plan → install_packages → generate_code → execute → analyze → cleanup

与 main.py 的区别:
- 多了 plan 节点（LLM 决定需要哪些包）
- 多了 install_packages 节点（在沙箱内 pip install）
- 代码会使用第三方库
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
    ensure_pip,
    format_execution,
    pip_install,
    safe_cleanup,
    with_python_env,
)


class PipInstallState(TypedDict):
    sandbox: Sandbox | None
    task: str
    packages: list          # 需要安装的包
    install_output: str     # pip install 输出
    code: str
    run_output: str
    analysis: str
    attempt: int
    max_attempts: int
    success: bool


async def create(state: PipInstallState) -> PipInstallState:
    print("\n🔧 [create] 创建沙箱...")
    sandbox = await create_sandbox_instance()
    return {**state, "sandbox": sandbox}


async def plan(state: PipInstallState) -> PipInstallState:
    """LLM 分析任务需要哪些第三方包"""
    print("\n📦 [plan] LLM 分析所需依赖...")

    llm = build_llm()
    prompt = f"""分析以下 Python 任务需要安装哪些第三方包（pip install 的包名）。

任务: {state['task']}

以 JSON 数组格式返回包名列表，例如: ["numpy", "pandas"]
如果不需要第三方包就返回空数组: []
只返回 JSON 数组，不要其他文字:"""

    response = await llm.ainvoke(prompt)
    text = clean_code_block(response.content)

    try:
        packages = json.loads(text)
        if not isinstance(packages, list):
            packages = []
    except json.JSONDecodeError:
        packages = []

    print(f"   需要安装: {packages if packages else '(无需额外包)'}")
    return {**state, "packages": packages}


async def install_packages(state: PipInstallState) -> PipInstallState:
    """在沙箱内安装第三方包（参考官方 rl-training 示例）"""
    packages = state["packages"]
    if not packages:
        print("\n📦 [install] 无需安装额外包，跳过")
        return {**state, "install_output": "无需安装"}

    print(f"\n📦 [install] 安装: {' '.join(packages)}...")

    sandbox = state["sandbox"]
    if sandbox is None:
        raise RuntimeError("沙箱未初始化")

    # 第一步：确保 pip 可用
    print("   ⚙️ 检查/bootstrap pip...")
    if not await ensure_pip(sandbox):
        print("   ❌ pip bootstrap 失败")
        return {**state, "install_output": "pip 不可用"}
    print("   ✅ pip 已就绪")

    # 第二步：安装目标包
    output, success = await pip_install(sandbox, packages)
    if success:
        print(f"   ✅ 安装成功")
    else:
        print(f"   ⚠️ 安装输出: {output[:300]}")

    # 第三步：验证安装
    for pkg in packages:
        check = await sandbox.commands.run(
            with_python_env(f"python3 -c 'import {pkg}; print(\"{pkg} OK\")')")
        )
        check_out, _ = format_execution(check)
        print(f"   验证 {pkg}: {check_out.strip()}")

    return {**state, "install_output": output}


async def generate_code(state: PipInstallState) -> PipInstallState:
    """LLM 生成使用第三方库的代码"""
    print("\n🧠 [generate] 生成代码...")

    llm = build_llm()
    attempt = state["attempt"]
    last_output = state.get("run_output", "")

    installed = ", ".join(state["packages"]) if state["packages"] else "无"

    if attempt == 0:
        prompt = f"""你是 Python 编程专家。请根据以下任务生成代码。

任务: {state['task']}

已安装的第三方包: {installed}

要求:
1. 充分利用已安装的第三方包
2. 使用 print() 输出关键结果
3. 如果涉及图表，保存为文件而不是显示（plt.savefig('/tmp/output.png')）
4. 直接返回可执行的 Python 代码

【重要】只返回 Python 代码，不要任何中文解释、说明文字。第一行必须是 import 或 Python 语句。"""
    else:
        prompt = f"""代码执行失败，请修复。

任务: {state['task']}
已安装的包: {installed}
上次错误: {last_output}

【重要】只返回纯 Python 代码，不要任何中文解释。第一行必须是 import 或 Python 语句:"""

    response = await llm.ainvoke(prompt)
    code = clean_code_block(response.content)

    print(f"   生成的代码:\n   {code[:200]}{'...' if len(code) > 200 else ''}")
    return {**state, "code": code, "attempt": attempt + 1}


async def execute(state: PipInstallState) -> PipInstallState:
    """在沙箱中执行代码"""
    print("\n⚡ [execute] 执行代码...")

    sandbox = state["sandbox"]
    if sandbox is None:
        raise RuntimeError("沙箱未初始化")

    await sandbox.files.write_file("/tmp/task.py", state["code"])
    # 必须在激活 Python 环境后执行，否则第三方包不可用
    execution = await sandbox.commands.run(with_python_env("python3 /tmp/task.py"))
    output, success = format_execution(execution)

    print(f"   输出: {output[:400]}{'...' if len(output) > 400 else ''}")
    print(f"   状态: {'✅ 成功' if success else '❌ 失败'}")

    # 检查是否生成了文件
    ls_exec = await sandbox.commands.run("ls -la /tmp/output* 2>/dev/null || echo '(无输出文件)'")
    ls_out, _ = format_execution(ls_exec)
    if "(无输出文件)" not in ls_out:
        output += f"\n[生成的文件]\n{ls_out}"
        print(f"   生成文件: {ls_out.strip()}")

    return {**state, "run_output": output, "success": success}


def decide_next(state: PipInstallState) -> str:
    if not state["success"] and state["attempt"] < state["max_attempts"]:
        print("\n🔄 [decide] 失败，重试...")
        return "retry"
    print("\n➡️ [decide] 继续分析...")
    return "analyze"


async def analyze(state: PipInstallState) -> PipInstallState:
    print("\n📊 [analyze] 分析结果...")

    llm = build_llm()
    prompt = f"""用中文简洁分析结果。

任务: {state['task']}
安装的包: {state['packages']}
代码执行输出:
{state['run_output'][:1000]}

用 2-3 句话总结:"""

    response = await llm.ainvoke(prompt)
    analysis = response.content.strip()
    print(f"   分析: {analysis}")
    return {**state, "analysis": analysis}


async def cleanup(state: PipInstallState) -> PipInstallState:
    print("\n🧹 [cleanup] 清理沙箱...")
    await safe_cleanup(state.get("sandbox"))
    return {**state, "sandbox": None}


def build_workflow():
    graph = StateGraph(PipInstallState)

    graph.add_node("create", create)
    graph.add_node("plan", plan)
    graph.add_node("install", install_packages)
    graph.add_node("generate", generate_code)
    graph.add_node("execute", execute)
    graph.add_node("analyze", analyze)
    graph.add_node("cleanup", cleanup)

    graph.set_entry_point("create")
    graph.add_edge("create", "plan")
    graph.add_edge("plan", "install")
    graph.add_edge("install", "generate")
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
    print("📦 Demo: 动态包安装 - Agent 使用第三方库完成任务")
    print("=" * 60)

    task = "使用 numpy 生成一个 5x5 的随机矩阵，计算其特征值和特征向量，并验证分解的正确性（A·v = λ·v）"

    print(f"\n📝 任务: {task}")
    print("-" * 60)

    app = build_workflow()
    initial: PipInstallState = {
        "sandbox": None,
        "task": task,
        "packages": [],
        "install_output": "",
        "code": "",
        "run_output": "",
        "analysis": "",
        "attempt": 0,
        "max_attempts": 3,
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
    print("📊 最终结果")
    print("=" * 60)
    print(f"任务: {final['task']}")
    print(f"安装的包: {final['packages']}")
    print(f"执行输出:\n{final['run_output']}")
    print(f"分析: {final['analysis']}")
    print(f"状态: {'✅ 成功' if final['success'] else '❌ 失败'}")


if __name__ == "__main__":
    asyncio.run(main())
