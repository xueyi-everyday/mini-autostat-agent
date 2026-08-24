from pathlib import Path

import pandas as pd


SUPPORTED_SUFFIXES = {".csv", ".xlsx", ".xls", ".txt", ".data"}


def load_dataset(
    data_path: str | Path,
    has_header: bool = True,
    column_names: str | None = None,
) -> pd.DataFrame:
    """读取数据文件，支持 CSV / Excel / TXT / DATA。"""
    path = Path(data_path)
    suffix = path.suffix.lower()
    header = 0 if has_header else None

    if not path.exists():
        raise FileNotFoundError(f"未找到数据文件：{path}")

    if path.stat().st_size == 0:
        raise ValueError(f"数据文件为空：{path}")

    if suffix not in SUPPORTED_SUFFIXES:
        supported = "、".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(f"暂不支持 {suffix} 格式。支持的格式：{supported}")

    if suffix == ".csv":
        dataframe = pd.read_csv(path, header=header)
    elif suffix in {".xlsx", ".xls"}:
        dataframe = pd.read_excel(path, header=header)
    else:
        dataframe = pd.read_csv(path, sep=None, engine="python", header=header)

    if column_names is not None:
        names = [name.strip() for name in column_names.split(",")]
        if len(names) != dataframe.shape[1]:
            raise ValueError(
                f"列名数量（{len(names)}）与数据列数（{dataframe.shape[1]}）不一致"
            )
        dataframe.columns = names

    if dataframe.empty:
        raise ValueError("文件读取成功，但其中没有有效数据。")

    return dataframe


def check_data_quality(dataframe: pd.DataFrame) -> dict:
    """检查变量类型、缺失值与异常值，返回一个可直接写日志/给模型的字典。"""
    quality = {
        "shape": [int(dataframe.shape[0]), int(dataframe.shape[1])],
        "dtypes": {column: str(dtype) for column, dtype in dataframe.dtypes.items()},
        "missing": {column: int(count) for column, count in dataframe.isnull().sum().items()},
        "duplicates": int(dataframe.duplicated().sum()),
        "outliers": {},
    }

    # 用 IQR 规则检查每个数值列的异常值
    for column in dataframe.select_dtypes(include=["number"]).columns:
        series = dataframe[column].dropna()
        if series.empty:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_values = series[(series < lower) | (series > upper)]
        quality["outliers"][column] = {
            "count": int(len(outlier_values)),
            "lower_bound": float(lower),
            "upper_bound": float(upper),
        }

    return quality