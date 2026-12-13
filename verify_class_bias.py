# -*- coding: utf-8 -*-
"""
Systematic bias in recall and precision for each class (increase / unchanged / decrease)
between high- and low-activity periods
========================================================================================
Key question: The "unchanged" class is poorly identified during high-activity periods -
do the "increase" and "decrease" classes also show systematic bias?
Analysis:
  1. Recall and precision of the three classes at each activity level
  2. Forecast frequency vs actual frequency (over-/under-prediction of a class)
  3. Directional bias: is increase vs decrease symmetric?
  4. Side-by-side confusion matrices for high- and low-activity periods
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
rcParams["font.family"] = "sans-serif"
rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))

# ---- Data loading ----
def load_flux(path, col):
    d = pd.read_csv(path); d.columns = ["date", col]
    d["date"] = pd.to_datetime(d["date"].astype(str), format="%Y%m%d")
    return d

obs = load_flux(os.path.join(BASE,"solarflux_observed.csv"),"obs")
f1  = load_flux(os.path.join(BASE,"solarflux_1day.csv"),"f1")
f2  = load_flux(os.path.join(BASE,"solarflux_2day.csv"),"f2")
f3  = load_flux(os.path.join(BASE,"solarflux_3day.csv"),"f3")
df = obs.merge(f1,on="date",how="left").merge(f2,on="date",how="left").merge(f3,on="date",how="left")
df = df.dropna(subset=["obs"]).copy()
df["p1"] = df["obs"].shift(1); df["p2"] = df["obs"].shift(2); df["p3"] = df["obs"].shift(3)

def level(v):
    if v<70: return "低(<70)"
    elif v<=120: return "中(70-120)"
    else: return "高(>120)"
df["level"] = df["obs"].map(level)
LEVEL_ORDER = ["低(<70)","中(70-120)","高(>120)"]
HORIZONS = [("f1","p1","1天"),("f2","p2","2天"),("f3","p3","3天")]
THR = 0
LABELS = [-1, 0, 1]
LABEL_NAME = {-1:"变小", 0:"不变", 1:"变大"}

def categorize(change, thr):
    change = np.asarray(change, dtype=float)
    return np.where(change > thr, 1, np.where(change < -thr, -1, 0))

def confusion(a, f):
    cm = np.zeros((3,3), dtype=int)
    for ai,fi in zip(a,f):
        cm[LABELS.index(ai), LABELS.index(fi)] += 1
    return cm

def cm_metrics(cm):
    n = cm.sum()
    if n==0: return None
    res = {}
    for i,lab in enumerate(LABELS):
        tp = cm[i,i]
        fp = cm[:,i].sum() - tp
        fn = cm[i,:].sum() - tp
        res[lab] = dict(
            actual_n = cm[i,:].sum(),     # Number of actual samples in this class
            fcst_n   = cm[:,i].sum(),     # Number of forecast samples in this class
            recall   = tp/(tp+fn) if (tp+fn)>0 else np.nan,
            precision= tp/(tp+fp) if (tp+fp)>0 else np.nan,
            f1       = 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn)>0 else np.nan,
            bias     = cm[:,i].sum()/cm[i,:].sum() if cm[i,:].sum()>0 else np.nan,  # Frequency ratio > 1 means over-forecasting
        )
    acc = np.trace(cm)/n
    hss = (np.trace(cm) - np.sum(cm.sum(1)*cm.sum(0))/n)/(n - np.sum(cm.sum(1)*cm.sum(0))/n)
    return dict(per_class=res, acc=acc, hss=hss, n=n, cm=cm)

# ============================================================
# 1. Main table: recall / precision / F1 / frequency bias by activity level x class
# ============================================================
print("="*88)
print(f"各类别(变大/不变/变小)在高/中/低活动期的召回率/精确率/偏差对比 (阈值={THR} sfu)")
print("="*88)

print("\n(a) 召回率 Recall (实际为X类中, 预报对的比例)")
print(f"{'预报':>6}{'活动水平':>12}{'变大recall':>12}{'不变recall':>12}{'变小recall':>12}{'整体acc':>10}{'HSS':>8}")
rows_main = []
for lv in LEVEL_ORDER:
    for col, pcol, nm in HORIZONS:
        sub = df[df["level"]==lv].dropna(subset=[col, pcol])
        a_cat = categorize(sub["obs"].values - sub[pcol].values, THR)
        f_cat = categorize(sub[col].values   - sub[pcol].values, THR)
        cm = confusion(a_cat, f_cat); m = cm_metrics(cm)
        pc = m["per_class"]
        print(f"{nm:>6}{lv:>12}{pc[1]['recall']:>12.4f}{pc[0]['recall']:>12.4f}{pc[-1]['recall']:>12.4f}"
              f"{m['acc']:>10.4f}{m['hss']:>8.4f}")
        for lab in LABELS:
            rows_main.append(dict(预报=nm, 活动水平=lv, 类别=LABEL_NAME[lab],
                                  recall=pc[lab]["recall"], precision=pc[lab]["precision"],
                                  f1=pc[lab]["f1"], bias=pc[lab]["bias"],
                                  actual_n=pc[lab]["actual_n"], fcst_n=pc[lab]["fcst_n"]))
    print("-"*88)

print("\n(b) 精确率 Precision (预报为X类中, 实际确实是X类的比例)")
print(f"{'预报':>6}{'活动水平':>12}{'变大prec':>12}{'不变prec':>12}{'变小prec':>12}")
for lv in LEVEL_ORDER:
    for col, pcol, nm in HORIZONS:
        sub = df[df["level"]==lv].dropna(subset=[col, pcol])
        a_cat = categorize(sub["obs"].values - sub[pcol].values, THR)
        f_cat = categorize(sub[col].values   - sub[pcol].values, THR)
        cm = confusion(a_cat, f_cat); m = cm_metrics(cm); pc = m["per_class"]
        print(f"{nm:>6}{lv:>12}{pc[1]['precision']:>12.4f}{pc[0]['precision']:>12.4f}{pc[-1]['precision']:>12.4f}")
    print("-"*88)

print("\n(c) 频率偏差 BIAS = 预报该类数 / 实际该类数  (>1=过度预报, <1=不足预报)")
print(f"{'预报':>6}{'活动水平':>12}{'变大bias':>12}{'不变bias':>12}{'变小bias':>12}")
for lv in LEVEL_ORDER:
    for col, pcol, nm in HORIZONS:
        sub = df[df["level"]==lv].dropna(subset=[col, pcol])
        a_cat = categorize(sub["obs"].values - sub[pcol].values, THR)
        f_cat = categorize(sub[col].values   - sub[pcol].values, THR)
        cm = confusion(a_cat, f_cat); m = cm_metrics(cm); pc = m["per_class"]
        print(f"{nm:>6}{lv:>12}{pc[1]['bias']:>12.3f}{pc[0]['bias']:>12.3f}{pc[-1]['bias']:>12.3f}")
    print("-"*88)

# ============================================================
# 2. Directional symmetry: increase vs decrease differences
# ============================================================
print("\n"+"="*88)
print("方向对称性: 变大 vs 变小 (recall差 / bias差)")
print("="*88)
print(f"{'预报':>6}{'活动水平':>12}{'变大recall':>12}{'变小recall':>12}{'差(大-小)':>12}"
      f"{'变大bias':>10}{'变小bias':>10}{'差(大-小)':>12}")
for lv in LEVEL_ORDER:
    for col, pcol, nm in HORIZONS:
        sub = df[df["level"]==lv].dropna(subset=[col, pcol])
        a_cat = categorize(sub["obs"].values - sub[pcol].values, THR)
        f_cat = categorize(sub[col].values   - sub[pcol].values, THR)
        cm = confusion(a_cat, f_cat); m = cm_metrics(cm); pc = m["per_class"]
        r_up = pc[1]["recall"]; r_dn = pc[-1]["recall"]
        b_up = pc[1]["bias"];   b_dn = pc[-1]["bias"]
        print(f"{nm:>6}{lv:>12}{r_up:>12.4f}{r_dn:>12.4f}{r_up-r_dn:>12.4f}{b_up:>10.3f}{b_dn:>10.3f}{b_up-b_dn:>12.3f}")
    print("-"*88)

# ============================================================
# 3. Side-by-side confusion matrices: high vs low activity periods
# ============================================================
print("\n"+"="*88)
print("高活动期 vs 低活动期 混淆矩阵对比 (3天预报)")
print("="*88)
for lv in ["低(<70)","高(>120)"]:
    col, pcol, nm = "f3","p3","3天"
    sub = df[df["level"]==lv].dropna(subset=[col, pcol])
    a_cat = categorize(sub["obs"].values - sub[pcol].values, THR)
    f_cat = categorize(sub[col].values   - sub[pcol].values, THR)
    cm = confusion(a_cat, f_cat)
    print(f"\n[{lv}活动期, 3天预报, n={cm.sum()}]")
    print(f"{'实际\\预报':>10}" + "".join([f"{LABEL_NAME[l]:>10}" for l in LABELS]) + f"{'实际合计':>10}")
    for i,lab in enumerate(LABELS):
        print(f"{LABEL_NAME[lab]:>10}" + "".join([f"{cm[i,j]:>10}" for j in range(3)]) + f"{cm[i,:].sum():>10}")
    print(f"{'预报合计':>10}" + "".join([f"{cm[:,j].sum():>10}" for j in range(3)]) + f"{cm.sum():>10}")

# ============================================================
# 4. Visualization
# ============================================================
out_dir = os.path.join(BASE, "各类别评估结果")
main_df = pd.DataFrame(rows_main)

# Fig. 17: Recall by class and activity level (three subplots, one per lead time)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, nm in zip(axes, ["1天","2天","3天"]):
    piv = main_df[main_df["预报"]==nm].pivot(index="活动水平", columns="类别", values="recall").reindex(LEVEL_ORDER)[["变大","不变","变小"]]
    piv.plot(kind="bar", ax=ax, color=["#d62728","#7f7f7f","#1f77b4"])
    ax.set_title(f"{nm}预报: 各类别召回率按活动水平"); ax.set_ylabel("召回率 Recall")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0); ax.set_ylim(0,1)
    ax.legend(title="类别")
plt.suptitle("召回率对比: 各类别在高/中/低活动期的表现", y=1.02, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图17_各类别召回率按活动水平.png"),dpi=130,bbox_inches="tight"); plt.close()

# Fig. 18: Precision by class and activity level
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, nm in zip(axes, ["1天","2天","3天"]):
    piv = main_df[main_df["预报"]==nm].pivot(index="活动水平", columns="类别", values="precision").reindex(LEVEL_ORDER)[["变大","不变","变小"]]
    piv.plot(kind="bar", ax=ax, color=["#d62728","#7f7f7f","#1f77b4"])
    ax.set_title(f"{nm}预报: 各类别精确率按活动水平"); ax.set_ylabel("精确率 Precision")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0); ax.set_ylim(0,1)
    ax.legend(title="类别")
plt.suptitle("精确率对比: 各类别在高/中/低活动期的表现", y=1.02, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图18_各类别精确率按活动水平.png"),dpi=130,bbox_inches="tight"); plt.close()

# Fig. 19: Frequency bias (BIAS) by activity level
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, nm in zip(axes, ["1天","2天","3天"]):
    piv = main_df[main_df["预报"]==nm].pivot(index="活动水平", columns="类别", values="bias").reindex(LEVEL_ORDER)[["变大","不变","变小"]]
    piv.plot(kind="bar", ax=ax, color=["#d62728","#7f7f7f","#1f77b4"])
    ax.axhline(1.0, color="k", lw=1, ls="--", label="无偏差(=1)")
    ax.set_title(f"{nm}预报: 频率偏差BIAS按活动水平"); ax.set_ylabel("BIAS (>1过度预报, <1不足预报)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title="类别")
plt.suptitle("频率偏差对比: 各类别在高/中/低活动期 (>1过度预报, <1不足预报)", y=1.02, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图19_各类别频率偏差.png"),dpi=130,bbox_inches="tight"); plt.close()

# Fig. 20: Confusion matrices for high vs low activity periods (3-day forecast)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, lv in zip(axes, ["低(<70)","高(>120)"]):
    col, pcol, nm = "f3","p3","3天"
    sub = df[df["level"]==lv].dropna(subset=[col, pcol])
    a_cat = categorize(sub["obs"].values - sub[pcol].values, THR)
    f_cat = categorize(sub[col].values   - sub[pcol].values, THR)
    cm = confusion(a_cat, f_cat)
    cm_pct = cm/cm.sum()*100
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues", ax=ax,
                xticklabels=[LABEL_NAME[l] for l in LABELS],
                yticklabels=[LABEL_NAME[l] for l in LABELS], cbar_kws={"label":"占比(%)"})
    acc = np.trace(cm)/cm.sum()
    ax.set_xlabel("预报"); ax.set_ylabel("实际")
    ax.set_title(f"{lv}活动期 3天预报 (n={cm.sum()}, acc={acc:.3f})")
plt.suptitle("高/低活动期混淆矩阵对比 (3天预报, 阈值=0)", y=1.02, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图20_高低活动期混淆矩阵对比.png"),dpi=130,bbox_inches="tight"); plt.close()

# Save results
main_df.to_csv(os.path.join(out_dir,"13_各类别高低活动期对比.csv"), index=False, encoding="utf-8-sig")
print("\n结果已保存: 13_各类别高低活动期对比.csv, 图17-20.png")

# ============================================================
# 5. English charts + CSV data export (Fig. 17-Fig. 20)
# ============================================================
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# Translation mappings
HORIZON_EN = {"1天": "1-day", "2天": "2-day", "3天": "3-day"}
LEVEL_EN = {"低(<70)": "Low", "中(70-120)": "Medium", "高(>120)": "High"}
LEVEL_ORDER_EN = ["Low", "Medium", "High"]
CLASS_EN = {"变大": "Increasing", "不变": "Steady", "变小": "Decreasing"}
CLASS_ORDER_EN = ["Increasing", "Steady", "Decreasing"]  # Corresponds to the original increase / unchanged / decrease

# Build English-version data from the already computed main_df
en_df = main_df.copy()
en_df["forecast_horizon"] = en_df["预报"].map(HORIZON_EN)
en_df["activity_level"] = en_df["活动水平"].map(LEVEL_EN)
en_df["class"] = en_df["类别"].map(CLASS_EN)

# ---- Fig17: Per-class recall by activity level ----
csv17 = en_df[["forecast_horizon", "activity_level", "class", "recall"]].copy()
csv17.to_csv(os.path.join(out_dir, "Fig17_recall_by_activity_level.csv"),
             index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, nm in zip(axes, ["1天", "2天", "3天"]):
    piv = (en_df[en_df["预报"] == nm]
           .pivot(index="activity_level", columns="class", values="recall")
           .reindex(LEVEL_ORDER_EN)[CLASS_ORDER_EN])
    piv.plot(kind="bar", ax=ax, color=["#d62728", "#7f7f7f", "#1f77b4"])
    ax.set_title(f"{HORIZON_EN[nm]} forecast: Per-class recall by activity level")
    ax.set_ylabel("Recall")
    ax.set_xlabel("Activity level")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.set_ylim(0, 1)
    ax.legend(title="Class")
plt.suptitle("Recall comparison: per class across Low/Medium/High activity levels",
             y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Fig17_recall_by_activity_level.png"),
            dpi=130, bbox_inches="tight")
plt.close()

# ---- Fig18: Per-class precision by activity level ----
csv18 = en_df[["forecast_horizon", "activity_level", "class", "precision"]].copy()
csv18.to_csv(os.path.join(out_dir, "Fig18_precision_by_activity_level.csv"),
             index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, nm in zip(axes, ["1天", "2天", "3天"]):
    piv = (en_df[en_df["预报"] == nm]
           .pivot(index="activity_level", columns="class", values="precision")
           .reindex(LEVEL_ORDER_EN)[CLASS_ORDER_EN])
    piv.plot(kind="bar", ax=ax, color=["#d62728", "#7f7f7f", "#1f77b4"])
    ax.set_title(f"{HORIZON_EN[nm]} forecast: Per-class precision by activity level")
    ax.set_ylabel("Precision")
    ax.set_xlabel("Activity level")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.set_ylim(0, 1)
    ax.legend(title="Class")
plt.suptitle("Precision comparison: per class across Low/Medium/High activity levels",
             y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Fig18_precision_by_activity_level.png"),
            dpi=130, bbox_inches="tight")
plt.close()

# ---- Fig19: Per-class frequency bias by activity level ----
csv19 = en_df[["forecast_horizon", "activity_level", "class", "bias"]].copy()
csv19.to_csv(os.path.join(out_dir, "Fig19_frequency_bias.csv"),
             index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, nm in zip(axes, ["1天", "2天", "3天"]):
    piv = (en_df[en_df["预报"] == nm]
           .pivot(index="activity_level", columns="class", values="bias")
           .reindex(LEVEL_ORDER_EN)[CLASS_ORDER_EN])
    piv.plot(kind="bar", ax=ax, color=["#d62728", "#7f7f7f", "#1f77b4"])
    ax.axhline(1.0, color="k", lw=1, ls="--", label="No bias (=1)")
    ax.set_title(f"{HORIZON_EN[nm]} forecast: Frequency bias by activity level")
    ax.set_ylabel("BIAS (>1 over-forecast, <1 under-forecast)")
    ax.set_xlabel("Activity level")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title="Class")
plt.suptitle("Frequency bias comparison: per class across Low/Medium/High activity levels "
             "(>1 over-forecast, <1 under-forecast)", y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Fig19_frequency_bias.png"),
            dpi=130, bbox_inches="tight")
plt.close()

# ---- Fig20: High vs Low activity confusion matrix (3-day forecast) ----
# Recompute the 3-day forecast confusion matrix for Low/High activity periods and prepare CSV data
rows20 = []
cm_store = {}
for lv in ["低(<70)", "高(>120)"]:
    col, pcol, nm = "f3", "p3", "3天"
    sub = df[df["level"] == lv].dropna(subset=[col, pcol])
    a_cat = categorize(sub["obs"].values - sub[pcol].values, THR)
    f_cat = categorize(sub[col].values - sub[pcol].values, THR)
    cm = confusion(a_cat, f_cat)
    cm_pct = cm / cm.sum() * 100
    cm_store[lv] = (cm, cm_pct)
    lv_en = LEVEL_EN[lv]
    for i, a_lab in enumerate(LABELS):
        for j, f_lab in enumerate(LABELS):
            rows20.append(dict(
                activity_level=lv_en,
                actual_class=CLASS_EN[LABEL_NAME[a_lab]],
                forecast_class=CLASS_EN[LABEL_NAME[f_lab]],
                count=int(cm[i, j]),
                percentage=float(cm_pct[i, j])
            ))

csv20 = pd.DataFrame(rows20)[["activity_level", "actual_class",
                              "forecast_class", "count", "percentage"]]
csv20.to_csv(os.path.join(out_dir, "Fig20_high_low_confusion_matrix.csv"),
             index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, lv in zip(axes, ["低(<70)", "高(>120)"]):
    cm, cm_pct = cm_store[lv]
    lv_en = LEVEL_EN[lv]
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues", ax=ax,
                xticklabels=[CLASS_EN[LABEL_NAME[l]] for l in LABELS],
                yticklabels=[CLASS_EN[LABEL_NAME[l]] for l in LABELS],
                cbar_kws={"label": "Proportion (%)"})
    acc = np.trace(cm) / cm.sum()
    ax.set_xlabel("Forecast")
    ax.set_ylabel("Actual")
    ax.set_title(f"{lv_en} activity, 3-day forecast (n={cm.sum()}, acc={acc:.3f})")
plt.suptitle("High vs Low activity confusion matrix (3-day forecast, threshold=0)",
             y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Fig20_high_low_confusion_matrix.png"),
            dpi=130, bbox_inches="tight")
plt.close()

print("\n英文版图表与CSV已保存: Fig17-20.png, Fig17-20.csv")
