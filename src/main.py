from pathlib import Path
import argparse
import json
import math
from datetime import datetime

import pandas as pd
import yaml

from code_generator import generate_analysis_script
from data_loader import load_dataset, check_data_quality
from executor import run_script
from logger import RunLogger
from planner import make_plan, revise_plan
from reporter import write_report

parser = argparse.ArgumentParser(description="Mini AutoSTAT Agent")

parser.add_argument("--data", required=True, help="待分析的数据文件路径，例如 data/iris.data")
parser.add_argument("--question", required=True, help="用户的自然语言统计问题")
parser.add_argument("--no-header", action="store_true", help="数据文件没有列名时使用此参数")
parser.add_argument("--columns", default=None, help="无表头时用逗号分隔指定列名，例如 a,b,c")

args = parser.parse_args()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

OUTPUT_DIR = PROJECT_ROOT / config["output_dir"]
LOG_DIR = PROJECT_ROOT / config["log_dir"]
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

run_logger = RunLogger(LOG_DIR)
max_steps = config["max_steps"]
step_count = 0


def take_step(step_count, max_steps, run_logger):
    """步骤计数：超过最大步数就终止，避免无限循环。"""
    step_count += 1
    if step_count > max_steps:
        run_logger.log(step="terminated", status="failed", message="达到最大步骤数，Agent 终止。")
        print("已达到最大步骤数，Agent 终止。")
        raise SystemExit(1)
    return step_count


def check_results(results):
    """结果合理性检查：关键字段存在，所有数值必须是有效数且范围合理。"""
    for key in ("method", "analysis_type"):
        if key not in results:
            return False, f"结果缺少字段：{key}"
    for key, value in results.items():
        if isinstance(value, float) and not math.isfinite(value):
            return False, f"结果字段 {key} 不是有效数值：{value}（可能是变量没有变异或数据异常）"
    if "p_value" in results:
        p_value = results["p_value"]
        if not (0 <= p_value <= 1):
            return False, f"p 值不在 [0,1] 范围内：{p_value}"
    return True, "通过"


run_logger.log(
    step="agent_started",
    status="success",
    message="Mini AutoSTAT Agent 已启动。",
    question=args.question,
    data_path=args.data,
    max_steps=max_steps,
    significance_level=config["significance_level"],
)

print("Mini AutoSTAT Agent 已启动")
print(f"最大执行步数：{max_steps}")
print(f"显著性水平：{config['significance_level']}")
print(f"运行日志：{run_logger.log_path}")

DATA_PATH = PROJECT_ROOT / args.data

# ---------- 步骤 1：读取数据 ----------
step_count = take_step(step_count, max_steps, run_logger)
try:
    run_logger.log(
        step="load_dataset",
        status="started",
        message="开始调用数据读取工具。",
        data_path=str(DATA_PATH),
        has_header=not args.no_header,
    )

    dataframe = load_dataset(
        data_path=DATA_PATH,
        has_header=not args.no_header,
        column_names=args.columns,
    )

    run_logger.log(
        step="load_dataset",
        status="success",
        message="数据读取成功。",
        rows=int(dataframe.shape[0]),
        columns=int(dataframe.shape[1]),
        column_names=dataframe.columns.tolist(),
    )

    print(f"用户问题：{args.question}")
    print(f"数据文件：{DATA_PATH}")
    print(f"数据规模：{dataframe.shape[0]} 行，{dataframe.shape[1]} 列")

except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
    run_logger.log(
        step="load_dataset",
        status="failed",
        message="数据读取失败。",
        error_type=type(error).__name__,
        error_message=str(error),
    )
    print(f"数据读取失败：{error}")
    raise SystemExit(1)

# ---------- 步骤 2：数据质量检查（变量类型、缺失值、异常值） ----------
step_count = take_step(step_count, max_steps, run_logger)
run_logger.log(step="check_data", status="started", message="开始检查数据质量。")
try:
    quality = check_data_quality(dataframe)
    run_logger.log(step="check_data", status="success", message="数据质量检查完成。", quality=quality)
    print("数据检查：")
    print(f"  变量类型：{quality['dtypes']}")
    print(f"  缺失值：{quality['missing']}")
    print(f"  重复行：{quality['duplicates']}")
    print(f"  异常值（IQR）：{quality['outliers']}")
except Exception as error:
    run_logger.log(
        step="check_data",
        status="failed",
        message="数据质量检查失败。",
        error_type=type(error).__name__,
        error_message=str(error),
    )
    print(f"数据质量检查失败：{error}")
    raise SystemExit(1)

data_summary = (
    f"行数：{quality['shape'][0]}，列数：{quality['shape'][1]}\n"
    f"列信息（变量类型）：{quality['dtypes']}\n"
    f"缺失值：{quality['missing']}\n"
    f"重复行：{quality['duplicates']}\n"
    f"异常值（IQR 规则）：{quality['outliers']}\n"
    f"前3行样例：{dataframe.head(3).to_dict('records')}"
)

# ---------- 步骤 3：让模型选择分析方法并说明适用条件 ----------
step_count = take_step(step_count, max_steps, run_logger)
try:
    run_logger.log(step="make_plan", status="started", message="开始调用大模型生成分析计划。")
    plan = make_plan(question=args.question, data_summary=data_summary, config=config)
    run_logger.log(step="make_plan", status="success", message="分析计划生成成功。", plan=plan)
    print("分析计划：", plan)
except Exception as error:
    run_logger.log(
        step="make_plan",
        status="failed",
        message="生成分析计划失败。",
        error_type=type(error).__name__,
        error_message=str(error),
    )
    print(f"生成分析计划失败：{error}")
    raise SystemExit(1)

# ---------- 步骤 4~6：生成代码 → 执行 → 检查；不合理就让模型改方案重跑 ----------
run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir = OUTPUT_DIR / run_id
run_dir.mkdir(parents=True, exist_ok=True)

attempt = 0
results = {}
issue = ""
final_results = None

# 循环不设固定次数，靠 max_steps 兜底：每次尝试消耗一个步骤，步骤用完自动终止
while True:
    step_count = take_step(step_count, max_steps, run_logger)

    if attempt > 0:
        run_logger.log(step="revise_plan", status="started", message="结果不合理，请求大模型修改方案。")
        try:
            plan = revise_plan(
                question=args.question,
                data_summary=data_summary,
                plan=plan,
                results=results,
                issue=issue,
                config=config,
            )
            run_logger.log(step="revise_plan", status="success", message="方案修改成功。", plan=plan)
            print("修改后的方案：", plan)
        except Exception as error:
            run_logger.log(
                step="revise_plan",
                status="failed",
                message="修改方案失败。",
                error_type=type(error).__name__,
                error_message=str(error),
            )
            print(f"修改方案失败：{error}")
            raise SystemExit(1)

    try:
        run_logger.log(step="generate_code", status="started", message="开始生成分析代码。")
        script_path = generate_analysis_script(
            plan=plan,
            data_path=str(DATA_PATH),
            has_header=not args.no_header,
            columns=args.columns,
            run_dir=run_dir,
            config=config,
        )
        run_logger.log(
            step="generate_code",
            status="success",
            message="分析代码生成成功。",
            script_path=str(script_path),
        )
        print("已生成分析代码：", script_path)
    except Exception as error:
        run_logger.log(
            step="generate_code",
            status="failed",
            message="生成分析代码失败。",
            error_type=type(error).__name__,
            error_message=str(error),
        )
        print(f"生成分析代码失败：{error}")
        raise SystemExit(1)

    run_logger.log(step="execute_code", status="started", message="开始调用 Python 执行分析代码。")
    exec_result = run_script(script_path, timeout_seconds=config.get("timeout_seconds", 120))

    if exec_result["exit_code"] != 0:
        run_logger.log(
            step="execute_code",
            status="failed",
            message="分析代码执行失败。",
            exit_code=exec_result["exit_code"],
            stderr=exec_result["stderr"][-1000:],
        )
        print("分析代码执行失败：")
        print(exec_result["stderr"][-1000:])
        issue = f"分析代码执行失败，错误信息：{exec_result['stderr'][-500:]}"
        attempt += 1
        continue

    run_logger.log(
        step="execute_code",
        status="success",
        message="分析代码执行成功。",
        exit_code=exec_result["exit_code"],
        stdout=exec_result["stdout"][-1000:],
    )
    print("分析代码执行成功")

    results_path = run_dir / "results.json"
    with open(results_path, "r", encoding="utf-8") as file:
        results = json.load(file)

    run_logger.log(step="collect_results", status="success", message="结果收集成功。", results=results)
    print("关键结果：")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("图表文件：", run_dir / "plot.png")

    run_logger.log(step="verify", status="started", message="开始检查结果合理性。")
    ok, issue = check_results(results)
    if ok:
        run_logger.log(step="verify", status="success", message="结果检查通过。", check_message=issue)
        print("结果检查通过：", issue)
        final_results = results
        break

    run_logger.log(step="verify", status="failed", message="结果检查未通过。", reason=issue)
    print(f"结果检查未通过：{issue}")
    attempt += 1

results = final_results

# ---------- 步骤 7：生成报告 ----------
step_count = take_step(step_count, max_steps, run_logger)
try:
    run_logger.log(step="write_report", status="started", message="开始调用大模型撰写报告。")
    report_text = write_report(
        question=args.question,
        data_summary=data_summary,
        plan=plan,
        results=results,
        config=config,
    )
    report_path = run_dir / "report.md"
    report_path.write_text(report_text, encoding="utf-8")
    run_logger.log(step="write_report", status="success", message="报告生成成功。", report_path=str(report_path))
    print("报告已生成：", report_path)
except Exception as error:
    run_logger.log(
        step="write_report",
        status="failed",
        message="生成报告失败。",
        error_type=type(error).__name__,
        error_message=str(error),
    )
    print(f"生成报告失败：{error}")
    raise SystemExit(1)

run_logger.log(step="finished", status="success", message="Mini AutoSTAT Agent 运行完成。")
print("运行完成：结果、图表与报告已保存到", run_dir)