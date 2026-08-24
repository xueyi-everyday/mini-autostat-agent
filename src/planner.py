import json
from llm_client import chat


def make_plan(question: str, data_summary: str, config: dict) -> dict:
    """让大模型根据问题返回分析计划（JSON），包含方法与适用条件。"""
    system_prompt = (
        "你是一个统计方法选择助手。根据用户的问题和数据结构，只输出一个 JSON 对象，"
        "不要输出任何其他文字或解释。JSON 必须包含以下字段：\n"
        '1. analysis_type：只能是 "group_comparison"（比较组间差异）、'
        '"correlation"（相关分析）、"regression"（回归分析）之一\n'
        '2. response：主要的数值列名（组间比较的被比较变量；回归的因变量）\n'
        '3. group：分组列名；仅 group_comparison 需要，其他填 null\n'
        '4. secondary：第二个数值列名（相关的另一个变量；回归的自变量）；其他填 null\n'
        '5. method：拟采用的方法名称，例如 "Kruskal-Wallis 检验"\n'
        '6. condition：该方法的适用条件\n'
        '7. why：为什么选择这个方法\n'
        '8. unreliable_when：该方法在什么情况下可能不可靠\n'
    )
    user_prompt = f"数据结构：\n{data_summary}\n\n用户问题：{question}"
    text = chat(system_prompt, user_prompt, config)

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"模型输出不是 JSON：{text}")
    return json.loads(text[start : end + 1])


def revise_plan(question: str, data_summary: str, plan: dict, results: dict, issue: str, config: dict) -> dict:
    """结果不合理或执行失败时，让大模型修改分析计划。"""
    system_prompt = (
        "你是一个统计方法修正助手。当前分析结果不合理或执行失败，"
        "请根据用户问题、数据概况、旧计划和问题描述，输出一个新的 JSON 计划。"
        "你可以根据用户问题，在数据现有的列中挑选其他更合适的列，"
        "用来替换 response、secondary 或 group，不必沿用旧计划里的列。"
        "JSON 格式必须与之前完全一样：analysis_type、response、group、secondary、"
        "method、condition、why、unreliable_when。"
        "不要输出任何其他文字或解释。"
    )
    user_prompt = (
        f"用户问题：{question}\n\n"
        f"数据概况：\n{data_summary}\n\n"
        f"旧计划：{plan}\n\n"
        f"旧结果：{results}\n\n"
        f"遇到的问题：{issue}"
    )
    text = chat(system_prompt, user_prompt, config)

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"模型输出不是 JSON：{text}")
    return json.loads(text[start : end + 1])