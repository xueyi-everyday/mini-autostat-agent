import os
from openai import OpenAI


def chat(system_prompt: str, user_prompt: str, config: dict) -> str:
    """调用大模型 API，返回回复文本。"""
    client = OpenAI(
        api_key=os.environ[config["api_key_env"]],
        base_url=config["api_base"],
        timeout=config["timeout_seconds"],
    )
    resp = client.chat.completions.create(
        model=config["model_name"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=config["temperature"],
    )
    return resp.choices[0].message.content