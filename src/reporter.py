from llm_client import chat


def write_report(question, data_summary, plan, results, config):
    """让大模型根据分析结果写结构化报告，返回报告文本。"""
    system_prompt = (
        "你是一个统计报告撰写助手。根据给定的数据概况、分析计划和结果，"
        "写一份中文分析报告，必须包含以下六个章节：\n"
        "一、数据说明\n二、方法\n三、结果\n四、不确定性\n五、限制\n六、不应得出的结论\n"
        "语言简洁客观，不要编造结果中没有的数字。"
    )
    user_prompt = (
        f"用户问题：{question}\n\n"
        f"数据概况：\n{data_summary}\n\n"
        f"分析计划：{plan}\n\n"
        f"分析结果：{results}\n"
    )
    return chat(system_prompt, user_prompt, config)