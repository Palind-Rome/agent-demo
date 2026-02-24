"""
LangGraph + OpenSandbox 完整示例

基于官方示例修改，支持多种 LLM 提供商（DeepSeek、通义千问、OpenAI）。

运行前确保:
1. OpenSandbox Server 正在运行
2. 已配置 .env 文件中的 API Key

运行: python main.py
"""

import os
from datetime import timedelta
from typing import TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig

# 加载环境变量
load_dotenv()


# ==================== LLM 配置 ====================

def build_llm():
    """根据配置创建 LLM 客户端"""
    provider = os.getenv("LLM_PROVIDER", "deepseek").lower()
    
    if provider == "deepseek":
        return ChatOpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        )
    elif provider == "dashscope":
        # 通义千问使用 OpenAI 兼容接口
        return ChatOpenAI(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model=os.getenv("DASHSCOPE_MODEL", "qwen-turbo"),
        )
    elif provider == "openai":
        base_url = os.getenv("OPENAI_BASE_URL")
        kwargs = {
            "api_key": os.getenv("OPENAI_API_KEY"),
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        }
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs)
    else:
        raise ValueError(f"不支持的 LLM 提供商: {provider}")


# ==================== 状态定义 ====================

class WorkflowState(TypedDict):
    """工作流状态"""
    sandbox: Sandbox | None       # 沙箱实例
    task: str                     # 用户任务
    code: str                     # 生成的代码
    run_output: str               # 执行输出
    analysis: str                 # 结果分析
    attempt: int                  # 当前尝试次数
    max_attempts: int             # 最大尝试次数
    success: bool                 # 是否成功


# ==================== 工作流节点 ====================

async def create_sandbox(state: WorkflowState) -> WorkflowState:
    """创建沙箱"""
    print("\n🔧 [create] 创建沙箱...")
    
    domain = os.getenv("SANDBOX_DOMAIN", "localhost:8080")
    image = os.getenv("SANDBOX_IMAGE", "opensandbox/code-interpreter:v1.0.1")
    
    config = ConnectionConfig(
        domain=domain,
        request_timeout=timedelta(seconds=120),
    )
    
    sandbox = await Sandbox.create(image, connection_config=config)
    print(f"   ✅ 沙箱已创建: {sandbox.id}")
    
    return {**state, "sandbox": sandbox}


async def generate_code(state: WorkflowState) -> WorkflowState:
    """使用 LLM 生成代码"""
    print("\n🧠 [generate] 生成代码...")
    
    task = state["task"]
    attempt = state["attempt"]
    last_output = state.get("run_output", "")
    
    llm = build_llm()
    
    # 构建提示词
    if attempt == 0:
        prompt = f"""你是一个 Python 编程专家。请根据以下任务生成 Python 代码。

任务: {task}

要求:
1. 只返回可以直接执行的 Python 代码
2. 使用 print() 输出结果
3. 不要包含 markdown 代码块标记
4. 代码要简洁清晰

【重要】只返回纯 Python 代码，第一行必须是 import 或 Python 语句。绝对不要写任何中文解释:"""
    else:
        prompt = f"""之前的代码执行失败了，请修复。

任务: {task}

上次执行的输出/错误:
{last_output}

【重要】只返回修复后的纯 Python 代码，第一行必须是 import 或 Python 语句。不要任何中文解释:"""
    
    response = await llm.ainvoke(prompt)
    code = response.content.strip()
    
    # 清理 LLM 返回内容中的 markdown 标记和多余解释
    from shared import clean_code_block
    code = clean_code_block(code)
    
    print(f"   生成的代码:\n   {code[:200]}{'...' if len(code) > 200 else ''}")
    
    return {**state, "code": code, "attempt": attempt + 1}


async def execute_code(state: WorkflowState) -> WorkflowState:
    """在沙箱中执行代码"""
    print("\n⚡ [execute] 执行代码...")
    
    sandbox = state["sandbox"]
    code = state["code"]
    
    if sandbox is None:
        raise RuntimeError("沙箱未初始化")
    
    # 写入代码文件
    await sandbox.files.write_file("/tmp/task.py", code)
    
    # 执行代码
    execution = await sandbox.commands.run("python3 /tmp/task.py")
    
    # 格式化输出
    stdout = "\n".join(msg.text for msg in execution.logs.stdout) if execution.logs.stdout else ""
    stderr = "\n".join(msg.text for msg in execution.logs.stderr) if execution.logs.stderr else ""
    
    output = stdout
    if stderr:
        output += f"\n[错误]\n{stderr}"
    if execution.error:
        output += f"\n[执行错误] {execution.error.name}: {execution.error.value}"
    
    success = execution.error is None and not stderr
    
    print(f"   输出: {output[:300]}{'...' if len(output) > 300 else ''}")
    print(f"   状态: {'✅ 成功' if success else '❌ 失败'}")
    
    return {**state, "run_output": output, "success": success}


def decide_next(state: WorkflowState) -> str:
    """决定下一步：重试还是分析结果"""
    if not state["success"] and state["attempt"] < state["max_attempts"]:
        print("\n🔄 [decide] 执行失败，重试...")
        return "retry"
    
    print("\n➡️ [decide] 继续分析结果...")
    return "analyze"


async def analyze_results(state: WorkflowState) -> WorkflowState:
    """分析执行结果"""
    print("\n📊 [analyze] 分析结果...")
    
    llm = build_llm()
    
    prompt = f"""请分析以下代码执行的结果，用中文简洁总结。

任务: {state['task']}

执行的代码:
{state['code']}

执行输出:
{state['run_output']}

请用 1-2 句话总结执行结果:"""
    
    response = await llm.ainvoke(prompt)
    analysis = response.content.strip()
    
    print(f"   分析: {analysis}")
    
    return {**state, "analysis": analysis}


async def cleanup_sandbox(state: WorkflowState) -> WorkflowState:
    """清理沙箱"""
    print("\n🧹 [cleanup] 清理沙箱...")
    
    sandbox = state.get("sandbox")
    if sandbox is not None:
        await sandbox.kill()
        await sandbox.close()
    
    print("   ✅ 已清理")
    return {**state, "sandbox": None}


# ==================== 构建工作流 ====================

def build_workflow():
    """构建 LangGraph 工作流"""
    graph = StateGraph(WorkflowState)
    
    # 添加节点
    graph.add_node("create", create_sandbox)
    graph.add_node("generate", generate_code)
    graph.add_node("execute", execute_code)
    graph.add_node("analyze", analyze_results)
    graph.add_node("cleanup", cleanup_sandbox)
    
    # 设置入口
    graph.set_entry_point("create")
    
    # 添加边
    graph.add_edge("create", "generate")
    graph.add_edge("generate", "execute")
    
    # 条件边：根据执行结果决定下一步
    graph.add_conditional_edges(
        "execute",
        decide_next,
        {
            "retry": "generate",   # 失败则重新生成
            "analyze": "analyze",  # 成功则分析
        },
    )
    
    graph.add_edge("analyze", "cleanup")
    graph.add_edge("cleanup", END)
    
    return graph.compile()


# ==================== 主函数 ====================

async def main():
    print("=" * 60)
    print("🤖 LangGraph + OpenSandbox Agent 示例")
    print("=" * 60)
    
    # 检查配置
    provider = os.getenv("LLM_PROVIDER", "deepseek")
    print(f"\n📋 配置:")
    print(f"   LLM 提供商: {provider}")
    print(f"   Sandbox: {os.getenv('SANDBOX_DOMAIN', 'localhost:8080')}")
    
    # 构建工作流
    app = build_workflow()
    
    # 定义任务
    task = "计算 1 到 100 的所有质数，并统计共有多少个"
    
    print(f"\n📝 任务: {task}")
    print("-" * 60)
    
    # 初始状态
    initial_state: WorkflowState = {
        "sandbox": None,
        "task": task,
        "code": "",
        "run_output": "",
        "analysis": "",
        "attempt": 0,
        "max_attempts": 3,
        "success": False,
    }
    
    # 执行工作流
    final_state = initial_state
    try:
        async for state in app.astream(initial_state, stream_mode="values"):
            final_state = state
    except Exception as e:
        print(f"\n❌ 执行出错: {e}")
        # 确保清理沙箱
        if final_state.get("sandbox"):
            await final_state["sandbox"].kill()
            await final_state["sandbox"].close()
        raise
    
    # 输出最终结果
    print("\n" + "=" * 60)
    print("📊 最终结果")
    print("=" * 60)
    print(f"\n任务: {final_state['task']}")
    print(f"\n执行输出:\n{final_state['run_output']}")
    print(f"\n分析: {final_state['analysis']}")
    print(f"\n状态: {'✅ 成功' if final_state['success'] else '❌ 失败'}")
    print(f"尝试次数: {final_state['attempt']}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
