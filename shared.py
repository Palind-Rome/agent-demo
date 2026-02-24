"""
共享工具模块 - 提供 LLM 客户端和沙箱创建的公共函数

所有 demo 复用此模块，避免重复代码。
"""

import os
from datetime import timedelta

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig

load_dotenv()


def build_llm() -> ChatOpenAI:
    """根据 .env 配置创建 LLM 客户端"""
    provider = os.getenv("LLM_PROVIDER", "deepseek").lower()

    if provider == "deepseek":
        return ChatOpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        )
    elif provider == "dashscope":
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


async def create_sandbox_instance() -> Sandbox:
    """创建沙箱实例"""
    domain = os.getenv("SANDBOX_DOMAIN", "localhost:8080")
    image = os.getenv("SANDBOX_IMAGE", "opensandbox/code-interpreter:v1.0.1")

    config = ConnectionConfig(
        domain=domain,
        request_timeout=timedelta(seconds=120),
    )

    sandbox = await Sandbox.create(image, connection_config=config)
    print(f"   ✅ 沙箱已创建: {sandbox.id}")
    return sandbox


async def safe_cleanup(sandbox: Sandbox | None) -> None:
    """安全清理沙箱"""
    if sandbox is not None:
        await sandbox.kill()
        await sandbox.close()
        print("   ✅ 沙箱已清理")


def format_execution(execution) -> tuple[str, bool]:
    """格式化执行结果，返回 (output, success)"""
    stdout = "\n".join(msg.text for msg in execution.logs.stdout) if execution.logs.stdout else ""
    stderr = "\n".join(msg.text for msg in execution.logs.stderr) if execution.logs.stderr else ""

    output = stdout
    if stderr:
        output += f"\n[stderr]\n{stderr}"
    if execution.error:
        output += f"\n[error] {execution.error.name}: {execution.error.value}"

    success = execution.error is None and not stderr
    return output, success


def with_python_env(command: str, version: str = "3.13") -> str:
    """包装命令，先激活 code-interpreter 的 Python 环境
    
    官方镜像的 Python 是通过 uv 安装在 /opt/python/versions 下的，
    必须先 source env.sh 激活才能使用 pip 等工具。
    参考官方示例: OpenSandbox/examples/rl-training/main.py
    """
    return (
        "bash -lc '"
        "source /opt/opensandbox/code-interpreter-env.sh "
        f"python {version} >/dev/null "
        "&& "
        f"{command}"
        "'"
    )


async def ensure_pip(sandbox: Sandbox) -> bool:
    """确保沙箱内 pip 可用（参考官方 rl-training 示例的降级策略）"""
    bootstrap_commands = [
        with_python_env("python3 -m pip --version"),
        with_python_env("python3 -m ensurepip --upgrade"),
        "apt-get update && apt-get install -y python3-pip",
    ]
    for cmd in bootstrap_commands:
        execution = await sandbox.commands.run(cmd)
        _, ok = format_execution(execution)
        if ok:
            return True
    return False


async def pip_install(sandbox: Sandbox, packages: list[str]) -> tuple[str, bool]:
    """在沙箱内安装 Python 包（自动处理环境激活和 --break-system-packages）"""
    pkg_str = " ".join(packages)
    install_commands = [
        with_python_env(f"python3 -m pip install --no-cache-dir --break-system-packages {pkg_str}"),
        with_python_env(f"python3 -m pip install {pkg_str}"),
        f"pip3 install --no-cache-dir {pkg_str}",
    ]
    for cmd in install_commands:
        execution = await sandbox.commands.run(cmd)
        output, ok = format_execution(execution)
        if ok:
            return output, True
    return output, False


def clean_code_block(text: str) -> str:
    """清理 LLM 返回内容中的 markdown 代码块标记和多余的解释文字
    
    DeepSeek 等模型经常在代码前后加中文解释，必须彻底清理。
    策略：优先提取 ```python...``` 代码块，如果没有则尝试去掉非代码行。
    """
    import re
    
    text = text.strip()
    
    # 策略1：提取 ```python ... ``` 代码块（最可靠）
    pattern = r'```python\s*\n(.*?)```'
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        # 取最长的匹配（通常是完整代码）
        return max(matches, key=len).strip()
    
    # 策略2：提取 ``` ... ``` 代码块
    pattern = r'```\s*\n(.*?)```'
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return max(matches, key=len).strip()
    
    # 策略3：如果没有代码块标记，去掉开头的非代码行（中文解释）
    lines = text.split('\n')
    code_lines = []
    started = False
    for line in lines:
        # 跳过开头的纯中文/解释行
        if not started:
            stripped = line.strip()
            # 判断是否像代码行：以 import/from/def/class/# 等开头，或者是空行
            if (stripped.startswith(('import ', 'from ', 'def ', 'class ', '#', 'if ', 'for ',
                                     'while ', 'try:', 'with ', 'print(', 'result', 'data',
                                     'async ', 'await ', '@'))
                or re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*\s*[=(]', stripped)
                or stripped == ''):
                started = True
            else:
                continue  # 跳过这行
        if started:
            code_lines.append(line)
    
    if code_lines:
        return '\n'.join(code_lines).strip()
    
    # 兜底：原样返回
    return text
