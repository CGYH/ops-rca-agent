# 微服务故障根因诊断 Agent

一个基于 Python 和大语言模型的单 Agent 微服务故障调查项目。Agent 可以根据调查结果选择只读工具，检查服务指标、日志和调用链，再提交带证据引用的诊断，或在证据不足时拒答。

本仓库面向学习和技术交流，使用 RCAEval 的历史故障数据离线回放。项目没有包含数据集。真实模型调用、独立留出集和生产环境效果尚未验证。

## 功能

- 使用异常指标规则对服务进行初筛。
- 提供 6 个只读调查工具，覆盖服务列表、异常排序、指标比较、日志搜索、慢调用查询和调用链详情。
- 使用 Pydantic 校验模型动作和诊断结构。
- 为工具结果保留调用快照，按调用编号与字段路径核验诊断引用。
- 设置工具调用次数、模型请求次数、Token 估算和运行时长限制，并处理重复查询、重试及失败降级。
- 支持离线脚本模型流程回放，以及显式配置后调用 DeepSeek API。

## 调查流程

1. 从告警时间窗计算服务异常候选。
2. 模型根据当前证据选择一个只读工具，或提交诊断与引用。
3. 后端检查每条引用是否对应本次调查中的真实工具结果及有效字段。
4. 证据通过后接受诊断。模型无效输出、预算耗尽或证据不足时，保留规则候选或拒答，并标记停止原因。

## 技术栈

Python 3.11 及以上、Pydantic、pandas、PyArrow、NumPy、SQLite、pytest。真实模型适配器通过 OpenAI 兼容接口调用 DeepSeek。

## 安装

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

macOS 或 Linux：

```bash
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## 准备 RCAEval 数据

数据集需从 [RCAEval 项目页](https://huggingface.co/datasets/phamquiluan/RCAEval) 单独获取并按项目原有目录结构解压。根目录应包含 `cases.parquet`，每个案例目录中应包含 `metrics.parquet`、`logs.parquet` 和 `traces.parquet`。数据文件不随本仓库发布。

将数据放在仓库下的 `data/raw/RCAEval` 后，可导入默认的 RE2-OB 第一轮 30 个案例：

```bash
python -m ops_rca.ingest \
  --raw-dir data/raw/RCAEval \
  --db-path data/ops.db \
  --summary-path data/ingest-summary.json
```

导入程序会重建目标 SQLite 数据库中的表。运行前请确认 `--db-path` 指向可覆盖的输出文件。

## 运行离线流程

```bash
python -m ops_rca.eval \
  --model fake \
  --limit 5 \
  --raw-dir data/raw/RCAEval \
  --output-root runs
```

`fake` 用于检查流程和结果结构，不代表大语言模型的诊断能力，也不能用来计算 Agent 准确率。每次运行需要新的实验编号，或使用程序自动生成的编号。

如需调用真实 DeepSeek API，请在本机设置 `DEEPSEEK_API_KEY` 环境变量，再将 `--model fake` 改为 `--model deepseek`。不要把 API Key 写入源码或提交到 Git。

## 评测口径

项目的规则初筛在开发集 30 个案例中命中根因服务 25 次 Top-1、30 次 Top-3。这是规则候选排序结果，不是 Agent 或大模型最终诊断准确率。仓库中的脚本模型只验证调查流程，不提供模型效果结论。

## 目录

```text
prompts/v1/       Agent 系统提示词
src/ops_rca/      数据导入、回放、工具、证据核验、模型适配和评测流程
tests/            单元测试与边界用例
data/             本地数据和数据库，不纳入版本控制
runs/             本地评测产物，不纳入版本控制
```

## 测试

```bash
python -m pytest -q
```

