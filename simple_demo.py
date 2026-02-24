"""
简单示例：理解 Sandbox 的基本交互

这个示例展示了 Agent 与 Sandbox 交互的核心流程，不依赖 LLM。
用于理解 OpenSandbox 的基本使用方法。

运行: python simple_demo.py
"""

import asyncio
from datetime import timedelta

from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig


async def main():
    print("=" * 60)
    print("🚀 OpenSandbox 基础交互示例")
    print("=" * 60)
    
    # ===== 步骤 1: 连接配置 =====
    print("\n📌 步骤 1: 配置 Sandbox 连接")
    config = ConnectionConfig(
        domain="localhost:8080",  # OpenSandbox Server 地址
        request_timeout=timedelta(seconds=120),  # 增加超时时间
    )
    print(f"   服务器地址: {config.domain}")
    
    # ===== 步骤 2: 创建沙箱 =====
    print("\n📌 步骤 2: 创建沙箱实例")
    print("   (首次启动可能需要 1-2 分钟，请耐心等待...)")
    sandbox = await Sandbox.create(
        "opensandbox/code-interpreter:v1.0.1",  # Docker 镜像
        connection_config=config,
        ready_timeout=timedelta(seconds=120),  # 增加健康检查超时
    )
    print(f"   沙箱 ID: {sandbox.id}")
    print("   ✅ 沙箱已创建（这是一个隔离的 Docker 容器）")
    
    try:
        # ===== 步骤 3: 执行命令 =====
        print("\n📌 步骤 3: 在沙箱中执行命令")
        
        # 3.1 执行简单命令
        print("\n   3.1 执行: echo 'Hello from Sandbox!'")
        result = await sandbox.commands.run("echo 'Hello from Sandbox!'")
        output = result.logs.stdout[0].text if result.logs.stdout else "(无输出)"
        print(f"   输出: {output}")
        
        # 3.2 查看 Python 版本
        print("\n   3.2 执行: python3 --version")
        result = await sandbox.commands.run("python3 --version")
        output = result.logs.stdout[0].text if result.logs.stdout else "(无输出)"
        print(f"   输出: {output}")
        
        # 3.3 查看当前目录
        print("\n   3.3 执行: pwd && ls -la")
        result = await sandbox.commands.run("pwd && ls -la /tmp")
        for line in result.logs.stdout:
            print(f"   {line.text}")
        
        # ===== 步骤 4: 文件操作 =====
        print("\n📌 步骤 4: 文件操作")
        
        # 4.1 写入文件
        code = '''
def fibonacci(n):
    """计算第 n 个斐波那契数"""
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(n - 1):
        a, b = b, a + b
    return b

# 计算前 10 个斐波那契数
result = [fibonacci(i) for i in range(10)]
print(f"斐波那契数列: {result}")
print(f"第 10 个斐波那契数: {fibonacci(10)}")
'''
        await sandbox.files.write_file("/tmp/fib.py", code)
        print("   ✅ 已写入 /tmp/fib.py")
        
        # 4.2 读取文件
        content = await sandbox.files.read_file("/tmp/fib.py")
        print(f"   文件内容预览:\n   {content[:100]}...")
        
        # ===== 步骤 5: 执行 Python 代码 =====
        print("\n📌 步骤 5: 执行 Python 代码")
        result = await sandbox.commands.run("python3 /tmp/fib.py")
        
        print("   执行结果:")
        for line in result.logs.stdout:
            print(f"   {line.text}")
        
        if result.logs.stderr:
            print("   错误输出:")
            for line in result.logs.stderr:
                print(f"   [stderr] {line.text}")
        
        # ===== 步骤 6: 更复杂的交互 =====
        print("\n📌 步骤 6: 多步交互（模拟 Agent 行为）")
        
        # Agent 可能的工作流：
        # 1. 安装包
        # 2. 写入代码
        # 3. 执行代码
        # 4. 分析结果
        
        print("   6.1 安装 numpy")
        # 官方镜像的 Python 通过 uv 安装，需先激活环境
        env_cmd = (
            "bash -lc 'source /opt/opensandbox/code-interpreter-env.sh python 3.13 >/dev/null "
            "&& python3 -m pip install --break-system-packages numpy -q'"
        )
        result = await sandbox.commands.run(env_cmd)
        print("   ✅ 依赖安装完成")
        
        print("   6.2 写入数据处理代码")
        data_code = '''
import numpy as np

# 生成随机数据
data = np.random.randn(100)

# 统计分析
print(f"数据量: {len(data)}")
print(f"平均值: {data.mean():.4f}")
print(f"标准差: {data.std():.4f}")
print(f"最大值: {data.max():.4f}")
print(f"最小值: {data.min():.4f}")
'''
        await sandbox.files.write_file("/tmp/analysis.py", data_code)
        print("   ✅ 代码已写入")
        
        print("   6.3 执行数据分析")
        # 必须在激活环境后执行，否则找不到 numpy
        run_cmd = (
            "bash -lc 'source /opt/opensandbox/code-interpreter-env.sh python 3.13 >/dev/null "
            "&& python3 /tmp/analysis.py'"
        )
        result = await sandbox.commands.run(run_cmd)
        print("   分析结果:")
        for line in result.logs.stdout:
            print(f"   {line.text}")
        
    finally:
        # ===== 步骤 7: 清理 =====
        print("\n📌 步骤 7: 清理沙箱")
        await sandbox.kill()
        await sandbox.close()
        print("   ✅ 沙箱已销毁")
    
    print("\n" + "=" * 60)
    print("✅ 示例完成！")
    print("=" * 60)
    print("""
关键理解：
1. Sandbox 是一个隔离的 Docker 容器
2. 你可以在里面执行任何命令、读写文件
3. 即使执行危险命令也不会影响你的电脑
4. Agent 的工作就是：决定执行什么 → 执行 → 分析结果 → 继续
""")


if __name__ == "__main__":
    asyncio.run(main())
