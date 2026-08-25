# Mini AutoSTAT Agent

一个轻量级统计自动分析 Agent：输入一条自然语言统计问题和数据文件，自动完成数据检查、方法选择、代码生成与执行、结果验证，并输出结构化分析报告。

## 环境要求

- Python 3.11+
- 一个 OpenAI 兼容的大模型 API（默认配置为 DeepSeek，可在 `config.yaml` 中切换）

## 安装

```powershell
git clone https://github.com/xueyi-everyday/mini-autostat-agent.git
cd mini-autostat-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 配置 API Key

密钥通过环境变量提供，不写入代码：

```powershell
$env:OPENAI_API_KEY = "sk-你的密钥"
```

模型、API 地址、最大步骤数、显著性水平等都在 `config.yaml` 中配置：

| 配置项 | 说明 | 默认值 |
|---|---|---|
| max_steps | 最大执行步数（终止机制） | 12 |
| significance_level | 显著性水平 | 0.05 |
| model_name | 模型名称 | deepseek-chat |
| api_base | API 地址 | https://api.deepseek.com |
| api_key_env | 读取密钥的环境变量名 | OPENAI_API_KEY |
| temperature | 生成温度 | 0 |
| timeout_seconds | 超时秒数 | 60 |

## 启动命令（一条命令）

正常案例：

```powershell
python src/main.py --data data/iris.data --no-header --columns "sepal_length,sepal_width,petal_length,petal_width,species" --question "三种鸢尾花的花瓣长度是否存在显著差异？"
```

失败恢复案例（展示结果不合理时模型修改方案并重新执行）：

```powershell
python src/main.py --data data/failure_demo.csv --question "x 与 z 之间是否存在显著相关？"
```

## 目录结构

```
.
├── config.yaml            # 配置文件
├── requirements.txt       # 依赖清单
├── data/                  # 示例数据
│   ├── iris.data
│   └── failure_demo.csv
├── src/
│   ├── main.py            # 主程序：Agent 流程编排
│   ├── data_loader.py     # 数据读取与质量检查
│   ├── planner.py         # 大模型：方案选择与修改
│   ├── code_generator.py  # 生成统计代码
│   ├── executor.py        # 真实执行生成的代码
│   ├── reporter.py        # 大模型：生成报告
│   ├── llm_client.py      # 大模型 API 调用封装
│   └── logger.py          # JSONL 运行日志
├── logs/                  # 运行日志（JSONL）
└── outputs/               # 每次运行的代码、结果、图表与报告
```

## 输入与输出格式

输入：CSV / Excel（.xlsx/.xls）/ TXT / DATA。带表头的文件直接读取；无表头的文件加 `--no-header`，并用 `--columns "列1,列2,..."` 指定列名。

输出（每次运行生成一个带时间戳的目录）：

- `outputs/<run_id>/analysis.py`：自动生成的分析代码
- `outputs/<run_id>/results.json`：关键统计结果
- `outputs/<run_id>/plot.png`：图表
- `outputs/<run_id>/report.md`：结构化分析报告（数据说明、方法、结果、不确定性、限制、不应得出的结论）
- `logs/run_<时间>.jsonl`：完整运行日志（每一步的决策、工具调用与结果）

## 运行记录

- `logs/run_20260824_205229.jsonl`：失败恢复案例。初始对常数列 z 做相关分析得到 NaN，程序检测到结果不合理，模型修改方案改用 y 列，重新执行成功。
- `logs/run_20260824_205703.jsonl`：正常案例。iris 花瓣长度组间比较，Levene 检验表明方差不齐，自动改用 Kruskal-Wallis 检验。

## 已知限制

- 目前只支持三类分析：组间比较（ANOVA / Kruskal-Wallis）、相关分析（Pearson / Spearman）、线性回归（OLS）。
- 异常值只报告、不自动处理。
- 自然语言解析和方案选择依赖大模型，极端情况下可能需要重跑。
- 结论仅供学习参考，正式研究需人工复核统计假设与结果。

## 生成式 AI 使用说明

本项目使用生成式 AI（Codex）辅助编码、调试与文档撰写。系统架构和统计代码模板由人工设计；大模型在运行时承担自然语言解析、方法选择、方案修正与报告撰写。
