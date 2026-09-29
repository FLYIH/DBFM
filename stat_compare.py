"""
比較 FM 與其他模型 (MSECG / DiSR-ECG / DCAESR / SRECG) 在 10x chapman 上的評估指標。

流程:
1. 依 id (去除前綴如 JS) 對齊兩組資料 -> 配對樣本 (paired)
2. 對每個 metric 的差值 (FM - other) 做常態性檢定
   - n 較小 (<=5000): Shapiro-Wilk
   - n 較大: D'Agostino K^2 (scipy.stats.normaltest), 因 Shapiro 在大樣本下效力不穩定
3. 依常態性結果選擇檢定:
   - 差值近似常態 -> 配對 t 檢定 (paired t-test)
   - 差值非常態    -> Wilcoxon signed-rank test
4. 多重比較校正: 在每個「FM vs 其他模型」的比較家族內 (7 個 metric),
   以 Benjamini-Hochberg (FDR) 校正 p 值 (較 Bonferroni 不保守,適合指標間相關的情況)
5. Effect size: paired t-test 用 Cohen's d (paired); Wilcoxon 用
   rank-biserial correlation r = 1 - 2*W/(n*(n+1)/2), 讓 n 很大時仍能反映差異大小
6. 印出每個 metric 的平均差、常態性 p 值、選用的檢定、原始 p 值、FDR 校正後 p 值、
   effect size、結論

使用方式:
  /home/fanyi000/.conda/envs/msecg/bin/python -s /home/fanyi000/FM/stat_compare.py
"""
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

DATASETS = {
    "chapman": {
        "fm_path": "/home/fanyi000/FM/fm_no_color_chapman12.csv",
        "comparisons": {
            "MSECG": "/home/fanyi000/MSECG/msecg_10x_chapman.csv",
            "DiSR-ECG": "/home/fanyi000/DiSR-ECG/DISRECG_10x_chapman.csv",
            "DCAESR": "/home/fanyi000/DCAESR/dcaesr_10x_chapman.csv",
            "SRECG": "/home/fanyi000/SRECG/srecg_10x_chapman.csv",
        },
    },
    "noisy": {
        "fm_path": "/home/fanyi000/FM/FM_mix_pow2_1.csv",
        "comparisons": {
            "MSECG": "/home/fanyi000/MSECG/msecg_10x_noisy.csv",
            "Linear": "/home/fanyi000/MSECG/linear_10x_noisy.csv",
            "DiSR-ECG": "/home/fanyi000/DiSR-ECG/DISRECG_10x_noisy.csv",
            "DCAESR": "/home/fanyi000/DCAESR/dcaesr_10x_noisy.csv",
            "SRECG": "/home/fanyi000/SRECG/srecg_10x_noisy.csv",
        },
    },
}

METRICS = ["MSE", "RMSE", "SSIM", "SNR", "PSNR", "COS", "MAD"]
ALPHA = 0.05


def normalize_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.extract(r"(\d+)$")[0].astype(int)


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["_key"] = normalize_id(df["id"])
    return df.set_index("_key")


def normality_test(x: np.ndarray):
    x = np.asarray(x)
    x = x[~np.isnan(x)]
    if len(x) <= 5000:
        stat, p = stats.shapiro(x)
        name = "Shapiro-Wilk"
    else:
        stat, p = stats.normaltest(x)
        name = "D'Agostino K^2"
    return name, stat, p


def rank_biserial(diff: np.ndarray) -> float:
    """Wilcoxon 對應的 effect size。正值代表 diff>0 (即 a>b) 傾向較強。"""
    d = diff[diff != 0]
    ranks = stats.rankdata(np.abs(d))
    w_pos = ranks[d > 0].sum()
    w_neg = ranks[d < 0].sum()
    total = w_pos + w_neg
    return (w_pos - w_neg) / total if total > 0 else 0.0


def cohens_d_paired(diff: np.ndarray) -> float:
    return diff.mean() / diff.std(ddof=1)


def compare(fm: pd.DataFrame, other: pd.DataFrame, label: str, dataset: str):
    common = fm.index.intersection(other.index)
    print(f"\n=== [{dataset}] FM vs {label} (n paired = {len(common)}) ===")
    fm_c = fm.loc[common]
    ot_c = other.loc[common]

    rows = []
    for m in METRICS:
        a = fm_c[m].to_numpy()
        b = ot_c[m].to_numpy()
        diff = a - b

        norm_name, norm_stat, norm_p = normality_test(diff)
        is_normal = norm_p > ALPHA

        if is_normal:
            test_name = "paired t-test"
            stat, p = stats.ttest_rel(a, b)
            effect_size = cohens_d_paired(diff)
            effect_name = "Cohen's d (paired)"
        else:
            test_name = "Wilcoxon signed-rank"
            # zsplit 避免差值為 0 造成 wilcoxon 報錯
            stat, p = stats.wilcoxon(a, b, zero_method="wilcox", correction=False)
            effect_size = rank_biserial(diff)
            effect_name = "rank-biserial r"

        rows.append({
            "metric": m,
            "mean_FM": a.mean(),
            "mean_other": b.mean(),
            "mean_diff(FM-other)": diff.mean(),
            "normality_test": norm_name,
            "normality_p": norm_p,
            "is_normal": is_normal,
            "test_used": test_name,
            "test_stat": stat,
            "p_value": p,
            "effect_size": effect_size,
            "effect_type": effect_name,
        })

    res = pd.DataFrame(rows)

    # Benjamini-Hochberg (FDR) 校正: 在此比較家族內的 7 個 metric 一起校正
    reject, p_fdr, _, _ = multipletests(res["p_value"].to_numpy(), alpha=ALPHA, method="fdr_bh")
    res["p_value_fdr_bh"] = p_fdr
    res["significant_fdr"] = reject

    with pd.option_context("display.float_format", "{:.4g}".format, "display.width", 200):
        print(res.to_string(index=False))
    return res


def main():
    all_results = {}
    for dataset, cfg in DATASETS.items():
        fm = load(cfg["fm_path"])
        all_results[dataset] = {}
        for label, path in cfg["comparisons"].items():
            other = load(path)
            all_results[dataset][label] = compare(fm, other, label, dataset)
    return all_results


if __name__ == "__main__":
    main()
