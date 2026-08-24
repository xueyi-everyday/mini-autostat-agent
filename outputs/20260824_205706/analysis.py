import json
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_PATH = "D:/mini-autostat-agent/data/iris.data"
HAS_HEADER = False
COLUMNS = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
ANALYSIS_TYPE = "group_comparison"
RESPONSE = 'petal_length'
GROUP = 'species'
SECONDARY = None
SIGNIFICANCE = 0.05
RESULTS_PATH = "D:/mini-autostat-agent/outputs/20260824_205706/results.json"
PLOT_PATH = "D:/mini-autostat-agent/outputs/20260824_205706/plot.png"

# 读取数据（自动识别分隔符）
if str(DATA_PATH).lower().endswith((".csv", ".data", ".txt")):
    df = pd.read_csv(DATA_PATH, sep=None, engine="python", header=0 if HAS_HEADER else None)
else:
    df = pd.read_excel(DATA_PATH, header=0 if HAS_HEADER else None)

if COLUMNS is not None:
    df.columns = COLUMNS

# 只保留分析需要的行
keep = [RESPONSE] + [c for c in [GROUP, SECONDARY] if c]
df = df.dropna(subset=keep)

results = {
    "analysis_type": ANALYSIS_TYPE,
    "response": RESPONSE,
    "n": int(len(df)),
}

if ANALYSIS_TYPE == "group_comparison":
    if GROUP is None:
        raise ValueError("group_comparison 需要 group 列。")
    groups = [g.dropna().astype(float) for _, g in df.groupby(GROUP)[RESPONSE]]
    if len(groups) < 2:
        raise ValueError("分组列至少需要两个类别。")

    results["group_stats"] = df.groupby(GROUP)[RESPONSE].agg(["count", "mean", "std"]).round(4).to_dict()

    levene_stat, levene_p = stats.levene(*groups)
    results["levene_statistic"] = float(levene_stat)
    results["levene_p"] = float(levene_p)

    if levene_p >= SIGNIFICANCE:
        results["method"] = "ANOVA"
        f_stat, p_value = stats.f_oneway(*groups)
        results["note"] = "Levene 检验表明方差齐（p=%.4f），使用单因素 ANOVA。" % levene_p
    else:
        results["method"] = "Kruskal-Wallis"
        f_stat, p_value = stats.kruskal(*groups)
        results["note"] = "Levene 检验表明方差不齐（p=%.4f），改用非参数 Kruskal-Wallis 检验。" % levene_p

    results["statistic"] = float(f_stat)
    results["p_value"] = float(p_value)

    df.boxplot(column=RESPONSE, by=GROUP)
    plt.suptitle("")
    plt.title(f"{RESPONSE} by {GROUP}")
    plt.savefig(PLOT_PATH)
    plt.close()

elif ANALYSIS_TYPE == "correlation":
    if SECONDARY is None:
        raise ValueError("correlation 需要 secondary 列。")
    x = df[RESPONSE].astype(float)
    y = df[SECONDARY].astype(float)

    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, spearman_p = stats.spearmanr(x, y)
    results["method"] = "Pearson / Spearman"
    results["pearson_r"] = float(pearson_r)
    results["pearson_p"] = float(pearson_p)
    results["spearman_r"] = float(spearman_r)
    results["spearman_p"] = float(spearman_p)
    results["note"] = "同时报告 Pearson（线性相关）与 Spearman（秩相关）。"

    plt.scatter(x, y, alpha=0.6)
    plt.xlabel(RESPONSE)
    plt.ylabel(SECONDARY)
    plt.title(f"{RESPONSE} vs {SECONDARY}")
    plt.savefig(PLOT_PATH)
    plt.close()

elif ANALYSIS_TYPE == "regression":
    import statsmodels.api as sm
    if SECONDARY is None:
        raise ValueError("regression 需要 secondary 列。")
    x = df[SECONDARY].astype(float)
    y = df[RESPONSE].astype(float)

    model = sm.OLS(y, sm.add_constant(x)).fit()
    results["method"] = "OLS 线性回归"
    results["r_squared"] = float(model.rsquared)
    results["coef"] = {str(k): float(v) for k, v in model.params.items()}
    results["p_values"] = {str(k): float(v) for k, v in model.pvalues.items()}
    results["f_pvalue"] = float(model.f_pvalue)
    results["note"] = "线性回归，p 值来自 OLS 估计。"

    plt.scatter(x, y, alpha=0.6)
    plt.plot(x, model.fittedvalues, color="red")
    plt.xlabel(SECONDARY)
    plt.ylabel(RESPONSE)
    plt.title(f"{RESPONSE} ~ {SECONDARY}")
    plt.savefig(PLOT_PATH)
    plt.close()

else:
    raise ValueError(f"暂不支持的分析类型：{ANALYSIS_TYPE}")

# 保存结果并打印
with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps(results, ensure_ascii=False, indent=2))
