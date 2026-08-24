import json
from datetime import datetime
from pathlib import Path


class RunLogger:
    """将 Agent 的每一步运行过程记录为 JSONL 日志。"""

    def __init__(self, log_dir: Path):
        log_dir.mkdir(parents=True, exist_ok=True)

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = log_dir / f"run_{run_id}.jsonl"

    def log(
        self,
        step: str,
        status: str,
        message: str,
        **details,
    ) -> None:
        """记录一条日志；JSONL 文件中每一行都是一条 JSON 记录。"""

        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "step": step,
            "status": status,
            "message": message,
            "details": details,
        }

        with open(self.log_path, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")