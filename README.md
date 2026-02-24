# Code Agent + OpenSandbox

基于 [alibaba/OpenSandbox](https://github.com/alibaba/OpenSandbox) 构造的 Code Agent 示例集。使用 LangGraph 编排 Agent 工作流，Agent 与 Docker 沙箱进行多种复杂交互。

## 项目结构

```
my-agent-demo/
├── shared.py                   # 公共模块（LLM 客户端、沙箱工具函数）
├── simple_demo.py              # 沙箱基础功能测试（不需要 LLM）
├── main.py                     # 基础 Code Agent
├── demo_file_ops.py            # 文件操作：Agent 生成多文件项目写入沙箱
├── demo_pip_install.py         # 动态包安装：Agent 分析依赖 → pip install → 执行
├── demo_data_analysis.py       # 多步骤任务：同一沙箱内三轮代码执行
├── demo_error_recovery.py      # 错误自修正：展示 Agent 自我修复能力
├── .env.example                # 环境变量模板
├── requirements.txt            # Python 依赖
├── .gitignore
└── README.md
```

## 各 Demo 说明

| Demo | 核心展示 | Agent 特征 | 沙箱交互 |
|------|---------|-----------|---------|
| `simple_demo.py` | 沙箱基础 API | 无（纯 SDK 调用） | shell 命令、文件读写 |
| `main.py` | 基础 Code Agent | LLM 生成代码 + 自动重试 | 代码执行 |
| `demo_file_ops.py` | 文件密集操作 | LLM 规划项目结构 | 多文件写入/读取、目录创建 |
| `demo_pip_install.py` | 运行时包安装 | LLM 分析依赖 + 生成代码 | pip install、import 验证 |
| `demo_data_analysis.py` | 多步骤连续任务 | 3 轮 LLM 生成+执行 | 同一沙箱内文件持久化 |
| `demo_error_recovery.py` | 错误自修正 | 错误反馈→LLM 修复→重试循环 | 错误捕获、多次执行 |

## 技术栈

- **Agent 框架**: LangGraph (LangChain 生态)
- **沙箱**: OpenSandbox (alibaba) + Docker
- **LLM**: 硅基流动 (SiliconFlow) / DeepSeek-V3（OpenAI 兼容接口）

## 环境要求

- Python 3.10+
- Docker Desktop 运行中
- opensandbox-server 运行中（端口 8080）

## 快速开始

```bash
# 1. 配置 server
uv pip install opensandbox-server
opensandbox-server init-config ~/.sandbox.toml --example docker-zh

# 如果遇到如下问题，
# ```
# Failed to write config template: Missing example config template
# ```
# 可以手动修复，
# ```powershell
# Invoke-WebRequest -Uri "https://raw.githubusercontent.com/alibaba/OpenSandbox/main/server/example.config.zh.toml" -OutFile "$HOME\.sandbox.toml"
# ```

# 2. 启动 opensandbox-server
opensandbox-server

# 3. 配置 .env（参考 .env.example，填入 API Key）
cp .env.example .env

# 4. 运行各 demo
python simple_demo.py          # 先验证沙箱连通性
python main.py                 # 基础 Agent
python demo_file_ops.py        # 文件操作
python demo_pip_install.py     # 包安装
python demo_data_analysis.py   # 多步骤分析
python demo_error_recovery.py  # 错误自修正
```

如果 demo 无法正常运行，观察 OpenSandbox GitHub 仓库的 issue，发现[此 bug 报告](https://github.com/alibaba/OpenSandbox/issues/225) ，观察 GitHub 仓库的 PR，发现 2 周前的`opensandbox-server 0.1.2` 在 Windows 上有路径 bug，[此 PR 解决了问题](https://github.com/alibaba/OpenSandbox/pull/234)。但 PyPI 上的 `0.1.2` 版本还没包含这个修复。所以

```powershell
uv pip uninstall opensandbox-server
uv pip install "opensandbox-server @ git+https://github.com/alibaba/OpenSandbox.git#subdirectory=server"
```

重启，

```powershell
opensandbox-server
```

重新运行 demo。

## 工作流架构

所有 demo 共享同一模式：LangGraph StateGraph 定义节点和边。

**main.py 工作流图:**
```
create → generate → execute ─┬─ 失败 → generate（重试）
                              └─ 成功 → analyze → cleanup → END
```

**demo_data_analysis.py 工作流图（三步连续执行）:**
```
create → step1_gen → step1_exec → step2_gen → step2_exec → step3_gen → step3_exec → summarize → cleanup → END
```

---

# 实践记录

## 一、概述

基于 [alibaba/OpenSandbox](https://github.com/alibaba/OpenSandbox) 官方 LangGraph 示例，构造了 6 个不同场景的 Code Agent demo，展示 Agent 与代码执行沙箱的多种交互模式。

**技术栈：**

- **Agent 框架**：LangGraph
- **LLM**：DeepSeek-V3，买了 SiliconFlow API
- **沙箱**：OpenSandbox + Docker（`opensandbox/code-interpreter:v1.0.1`）

---

## 二、架构

### 2.1 整体通信链路

```
 Agent（Python）
    │
    │  HTTP API（RESTful）
    ▼
opensandbox-server（FastAPI，端口 8080）
    │
    │  Docker API（/var/run/docker.sock）
    ▼
Docker 容器（opensandbox/code-interpreter:v1.0.1）
    │
    │  HTTP（端口 44772）
    ▼
execd（Go 编写的执行守护进程，被注入到容器中）
```

### 2.2 LangGraph

LangGraph 是 LangChain 开发的**有状态工作流编排框架**，核心思想：把 Agent 的执行流程建模为**有向图**，节点是操作，边是流转逻辑，解决了 LangChain Chain（链）无法表达**循环和分支**的问题。

**核心概念对应关系：**

| LangGraph        | 含义             | 代码中的体现                           |
| ---------------- | ---------------- | -------------------------------------- |
| `StateGraph`     | 有状态有向图     | `StateGraph(WorkflowState)`            |
| `TypedDict`      | 共享状态类型     | `WorkflowState`                        |
| Node             | `async def` 函数 | `create_sandbox`, `generate_code` 等   |
| Edge             | 固定连接         | `graph.add_edge("create", "generate")` |
| Conditional Edge | 条件分支         | `graph.add_conditional_edges(...)`     |
| `END`            | 终止标记         | `graph.add_edge("cleanup", END)`       |

### 2.3 Sandbox.create() 的完整过程

```
SDK: Sandbox.create("image")
  → POST /sandboxes to opensandbox-server
    → server: docker create container
    → server: docker cp execd binary into container
    → server: docker start container
    → server: docker exec ./execd (启动执行守护进程)
  → SDK: 轮询 GET /health (到 execd 的 44772 端口)
  → 健康检查通过 → 返回 Sandbox 实例
```

### 2.4 官方镜像重要细节

`opensandbox/code-interpreter:v1.0.1` 基于 Ubuntu 24.04，预装了：

- Python 3.10-3.14（通过 `uv` 安装在 `/opt/python/versions/`）
- Java 8/11/17/21、Node.js 18/20/22、Go 1.23-1.25

**关键：** Python 不在默认 PATH 里，必须先激活环境：

```bash
source /opt/opensandbox/code-interpreter-env.sh python 3.13
```

pip 安装需要加 `--break-system-packages`（Ubuntu 24.04 PEP 668）。

---

## 三、各 Demo

### 3.1 simple_demo.py — 沙箱基础操作

**不使用 LLM**，纯 SDK 调用，验证沙箱连通性。

展示的 API：

- `sandbox.commands.run(cmd)` — 执行 shell 命令
- `sandbox.files.write_file(path, content)` — 写入文件
- `sandbox.files.read_file(path)` — 读取文件
- `sandbox.kill()` / `sandbox.close()` — 销毁沙箱

### 3.2 main.py — 基础 Code Agent

**LangGraph 工作流：**

```
create → generate → execute ─┬─ 失败 → generate（重试）
                              └─ 成功 → analyze → cleanup → END
```

- LLM 根据自然语言任务动态生成 Python 代码
- 沙箱执行代码并捕获 stdout/stderr
- 失败时将错误反馈给 LLM 重新生成
- LLM 分析执行结果给出总结

### 3.3 demo_file_ops.py — 文件密集操作

**工作流：** create → generate_project → write_files → verify → analyze → cleanup

LLM 规划完整的项目文件结构（JSON 格式），Agent 逐个写入沙箱，然后运行验证。

**展示的沙箱交互：** 目录创建（`mkdir -p`）、多文件写入/读取、项目级代码执行。

### 3.4 demo_pip_install.py — 动态包安装

**工作流：** create → plan → install → generate → execute → analyze → cleanup

**踩坑记录：**

1. 沙箱内直接 `pip install` 会报 `No module named pip`
2. 必须先 `source /opt/opensandbox/code-interpreter-env.sh python 3.13` 激活环境
3. 安装时必须加 `--break-system-packages`
4. 参考了官方 `examples/rl-training/main.py` 的降级策略

**解决方案：** `shared.py` 中的 `with_python_env()` + `ensure_pip()` + `pip_install()` 三个函数。

### 3.5 demo_data_analysis.py — 多步骤连续任务

**工作流（三轮代码执行）：**

```
create → step1_gen → step1_exec → step2_gen → step2_exec → step3_gen → step3_exec → summarize → cleanup
```

**核心特点：** 同一个沙箱内执行三轮代码，每一轮基于上一轮的产出。文件在沙箱内跨步骤持久化（`/tmp/data.csv` → `/tmp/processed.csv` → `/tmp/report.txt`）。

### 3.6 demo_error_recovery.py — 错误自修正

**工作流：** 与 main.py 相同，但任务设计专门用来触发失败重试。

**设计思路：** 任务要求用 `requests` 库请求网络 API，但沙箱环境可能没有该库。Agent 需要识别 `ModuleNotFoundError` 并换用标准库 `urllib.request`。

**实际表现：** 提示词中明确了环境限制后，LLM 直接选用了 `urllib.request`，展示了预防性规划能力。

---

## 四、问题解决记录

### 4.1 Failed to write config template: Missing example config template

**现象：** `Failed to write config template: Missing example config template`

**解决：** 手动修复，

```powershell
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/alibaba/OpenSandbox/main/server/example.config.zh.toml" -OutFile "$HOME\.sandbox.toml"
```

### 4.2 simple_demo 无法正常运行

**现象：** 完成 simple_demo 的构建后，无法正常运行。

**解决：** 观察 GitHub 仓库的 issue，发现[此 bug 报告](https://github.com/alibaba/OpenSandbox/issues/225) ，观察 GitHub 仓库的 PR，发现 2 周前的`opensandbox-server 0.1.2` 在 Windows 上有路径 bug，[此 PR 解决了问题](https://github.com/alibaba/OpenSandbox/pull/234)。但 PyPI 上的 `0.1.2` 版本还没包含这个修复。所以

```powershell
uv pip uninstall opensandbox-server
uv pip install "opensandbox-server @ git+https://github.com/alibaba/OpenSandbox.git#subdirectory=server"
```

重启，

```powershell
opensandbox-server
```

### 4.3 LLM 在代码中混入中文解释

**现象：** DeepSeek-V3 返回的内容经常是 "以下是代码：\n```python\n..." 格式，直接写入文件执行会 SyntaxError。

**解决：** 增强 `clean_code_block()` 函数：

1. 优先用正则提取 ` ```python ... ``` ` 代码块
2. 如果没有代码块标记，跳过开头的非代码行
3. 所有提示词增加强制约束："【重要】只返回纯 Python 代码，第一行必须是 import 或 Python 语句"

### 4.4 沙箱内 pip 不可用

**现象：** `python3 -m pip: No module named pip`

**根因：** 镜像的 Python 通过 `uv` 安装在 `/opt/python/versions/`，不在默认 PATH 中。

**解决：** 参考官方 rl-training 示例，先 `source /opt/opensandbox/code-interpreter-env.sh python 3.13` 激活环境。
