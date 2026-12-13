# -*- coding: utf-8 -*-
"""
Evaluation of F10.7 forecast ability to capture change trends
============================================================
Tests whether forecasts capture the direction of F10.7 change (increase / unchanged / decrease).
- Forecast issue day D, target day D+n (n=1,2,3)
- Actual change   = obs(D+n) - obs(D)   (relative to the observation on the issue day)
- Forecast change = f_n(D+n) - obs(D)
- Three classes: increase (>threshold) / unchanged (|delta|<=threshold) / decrease (<-threshold)
Builds a 3x3 confusion matrix and computes trend capture rate, direction accuracy, HSS, etc.
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
rcParams["font.family"] = "sans-serif"
rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# 1. Data loading and alignment
# ============================================================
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
df["year"] = df["date"].dt.year
df["p1"] = df["obs"].shift(1)   # obs(D) corresponds to the issue day of the 1-day forecast
df["p2"] = df["obs"].shift(2)   # obs(D) corresponds to the issue day of the 2-day forecast
df["p3"] = df["obs"].shift(3)   # obs(D) corresponds to the issue day of the 3-day forecast

# Decades
def decade(y):
    if 1996<=y<=2005: return "D1(1996-2005)"
    elif 2006<=y<=2015: return "D2(2006-2015)"
    else: return "D3(2016-2025)"
df["decade"] = df["year"].map(decade)
DEC_ORDER = ["D1(1996-2005)","D2(2006-2015)","D3(2016-2025)"]

# Activity level
def level(v):
    if v<70: return "低(<70)"
    elif v<=120: return "中(70-120)"
    else: return "高(>120)"
df["level"] = df["obs"].map(level)
LEVEL_ORDER = ["低(<70)","中(70-120)","高(>120)"]

HORIZONS = [("f1","p1","1天"),("f2","p2","2天"),("f3","p3","3天")]

# ============================================================
# 2. Trend classification and confusion matrix
# ============================================================
def categorize(change, thr):
    """thr: unchanged threshold (inclusive). >thr=increase (1), <-thr=decrease (-1), otherwise unchanged (0)"""
    change = np.asarray(change, dtype=float)
    cat = np.where(change > thr, 1, np.where(change < -thr, -1, 0))
    return cat

LABELS = [-1, 0, 1]
LABEL_NAME = {-1:"变小", 0:"不变", 1:"变大"}

def confusion(actual, forecast):
    """3x3 confusion matrix, rows = actual, columns = forecast"""
    cm = np.zeros((3,3), dtype=int)
    for a,f in zip(actual, forecast):
        cm[LABELS.index(a), LABELS.index(f)] += 1
    return cm

def metrics_from_cm(cm):
    """Compute metrics from the confusion matrix"""
    n = cm.sum()
    # Overall accuracy
    acc = np.trace(cm)/n if n>0 else np.nan
    # Per-class precision / recall / f1
    prec, rec, f1 = {}, {}, {}
    for i,lab in enumerate(LABELS):
        tp = cm[i,i]
        fp = cm[:,i].sum() - tp
        fn = cm[i,:].sum() - tp
        prec[lab] = tp/(tp+fp) if (tp+fp)>0 else np.nan
        rec[lab]  = tp/(tp+fn) if (tp+fn)>0 else np.nan
        f1[lab]   = 2*prec[lab]*rec[lab]/(prec[lab]+rec[lab]) if (prec[lab]+rec[lab])>0 else np.nan
    # Heidke skill score HSS (3 classes)
    row = cm.sum(axis=1); col = cm.sum(axis=0)
    expected = np.sum(row*col)/n if n>0 else 0
    hss = (np.trace(cm) - expected)/(n - expected) if (n-expected)!=0 else np.nan
    # Peirce skill score PSS
    pss = np.trace(cm)/n - expected/n if n>0 else np.nan
    return dict(n=n, acc=acc, prec=prec, rec=rec, f1=f1, hss=hss, pss=pss, cm=cm)

def binary_direction(actual, forecast):
    """For samples whose actual class is not unchanged, check whether the direction is correct (increase->increase / decrease->decrease)"""
    m = actual != 0
    a, f = actual[m], forecast[m]
    if len(a)==0: return dict(n=0, dir_acc=np.nan, up_cap=np.nan, down_cap=np.nan)
    correct = (a==f)
    dir_acc = np.mean(correct)
    up_mask = a==1; dn_mask = a==-1
    up_cap = np.mean(f[up_mask]==1) if up_mask.sum()>0 else np.nan
    down_cap = np.mean(f[dn_mask]==-1) if dn_mask.sum()>0 else np.nan
    return dict(n=len(a), dir_acc=dir_acc, up_cap=up_cap, down_cap=down_cap)

# ============================================================
# 3. Overall evaluation (threshold = 0)
# ============================================================
THR = 0
print("="*78)
print(f"F10.7 预报变化趋势捕捉评估  (不变阈值={THR} sfu)")
print("="*78)

overall_rows = []
for col, pcol, nm in HORIZONS:
    sub = df.dropna(subset=[col, pcol])
    actual_change = sub["obs"].values - sub[pcol].values      # obs(D+n)-obs(D)
    fc_change     = sub[col].values   - sub[pcol].values      # f_n(D+n)-obs(D)
    a_cat = categorize(actual_change, THR)
    f_cat = categorize(fc_change, THR)
    cm = confusion(a_cat, f_cat)
    mt = metrics_from_cm(cm)
    bd = binary_direction(a_cat, f_cat)
    overall_rows.append(dict(预报=nm, **{k:v for k,v in mt.items() if k!="cm"}, **{f"dir_{k}" if k=="n" else k:v for k,v in bd.items()}))
    # Print confusion matrix
    print(f"\n--- {nm}预报 (n={mt['n']}) ---")
    print("混淆矩阵 (行=实际, 列=预报):")
    print(f"{'':>8}" + "".join([f"{LABEL_NAME[l]:>8}" for l in LABELS]))
    for i,lab in enumerate(LABELS):
        print(f"{LABEL_NAME[lab]:>8}" + "".join([f"{cm[i,j]:>8}" for j in range(3)]))
    print(f"  整体准确率={mt['acc']:.4f}  HSS={mt['hss']:.4f}  PSS={mt['pss']:.4f}")
    for lab in LABELS:
        print(f"  [{LABEL_NAME[lab]}] 精确率={mt['prec'][lab]:.4f} 召回率(捕捉率)={mt['rec'][lab]:.4f} F1={mt['f1'][lab]:.4f}")
    print(f"  方向准确率(剔除不变, n={bd['n']}): {bd['dir_acc']:.4f}  "
          f"变大捕捉率={bd['up_cap']:.4f}  变小捕捉率={bd['down_cap']:.4f}")

# ============================================================
# 4. Threshold sensitivity analysis
# ============================================================
print("\n"+"="*78)
print("阈值敏感性: 方向准确率随'不变'阈值变化")
print("="*78)
print(f"{'预报':>6} {'阈值':>6} {'变大占比':>8} {'不变占比':>8} {'变小占比':>8} {'方向准确率':>10} {'变大捕捉':>8} {'变小捕捉':>8} {'HSS':>8}")
for thr in [0, 3, 5, 10]:
    for col, pcol, nm in HORIZONS:
        sub = df.dropna(subset=[col, pcol])
        a_cat = categorize(sub["obs"].values - sub[pcol].values, thr)
        f_cat = categorize(sub[col].values   - sub[pcol].values, thr)
        cm = confusion(a_cat, f_cat); mt = metrics_from_cm(cm); bd = binary_direction(a_cat, f_cat)
        n = len(a_cat)
        up_r = np.mean(a_cat==1); flat_r = np.mean(a_cat==0); dn_r = np.mean(a_cat==-1)
        print(f"{nm:>6} {thr:>6} {up_r:>8.3f} {flat_r:>8.3f} {dn_r:>8.3f} "
              f"{bd['dir_acc']:>10.4f} {bd['up_cap']:>8.4f} {bd['down_cap']:>8.4f} {mt['hss']:>8.4f}")
    print("-"*78)

# ============================================================
# 5. Evaluation by decade (threshold = 0)
# ============================================================
print("\n"+"="*78)
print(f"按年代评估趋势捕捉 (阈值={THR})")
print("="*78)
print(f"{'年代':>16}{'预报':>6} {'整体准确':>8} {'方向准确':>8} {'变大捕捉':>8} {'变小捕捉':>8} {'HSS':>8}")
dec_rows=[]
for d in DEC_ORDER:
    for col, pcol, nm in HORIZONS:
        sub = df[(df["decade"]==d)].dropna(subset=[col, pcol])
        a_cat = categorize(sub["obs"].values - sub[pcol].values, THR)
        f_cat = categorize(sub[col].values   - sub[pcol].values, THR)
        cm = confusion(a_cat, f_cat); mt = metrics_from_cm(cm); bd = binary_direction(a_cat, f_cat)
        print(f"{d:>16}{nm:>6} {mt['acc']:>8.4f} {bd['dir_acc']:>8.4f} {bd['up_cap']:>8.4f} {bd['down_cap']:>8.4f} {mt['hss']:>8.4f}")
        dec_rows.append(dict(年代=d, 预报=nm, 整体准确=mt['acc'], 方向准确=bd['dir_acc'],
                             变大捕捉=bd['up_cap'], 变小捕捉=bd['down_cap'], HSS=mt['hss']))
    print("-"*78)

# ============================================================
# 6. Evaluation by activity level (threshold = 0)
# ============================================================
print("\n"+"="*78)
print(f"按活动水平评估趋势捕捉 (阈值={THR})")
print("="*78)
print(f"{'活动水平':>12}{'预报':>6} {'整体准确':>8} {'方向准确':>8} {'变大捕捉':>8} {'变小捕捉':>8} {'HSS':>8}")
lv_rows=[]
for lv in LEVEL_ORDER:
    for col, pcol, nm in HORIZONS:
        sub = df[(df["level"]==lv)].dropna(subset=[col, pcol])
        a_cat = categorize(sub["obs"].values - sub[pcol].values, THR)
        f_cat = categorize(sub[col].values   - sub[pcol].values, THR)
        cm = confusion(a_cat, f_cat); mt = metrics_from_cm(cm); bd = binary_direction(a_cat, f_cat)
        print(f"{lv:>12}{nm:>6} {mt['acc']:>8.4f} {bd['dir_acc']:>8.4f} {bd['up_cap']:>8.4f} {bd['down_cap']:>8.4f} {mt['hss']:>8.4f}")
        lv_rows.append(dict(活动水平=lv, 预报=nm, 整体准确=mt['acc'], 方向准确=bd['dir_acc'],
                            变大捕捉=bd['up_cap'], 变小捕捉=bd['down_cap'], HSS=mt['hss']))
    print("-"*78)

# ============================================================
# 7. Baseline comparison: trend "capture" by the persistence forecast
# ============================================================
print("\n"+"="*78)
print("对比: 持续性预报(预报=发布日观测值)的趋势捕捉 (阈值=0)")
print("持续性预报预测变化恒为0(不变), 故仅'不变'类有召回")
print("="*78)
for col, pcol, nm in HORIZONS:
    sub = df.dropna(subset=[pcol])
    a_cat = categorize(sub["obs"].values - sub[pcol].values, THR)
    # Persistence: predicted change = 0 -> all classified as "unchanged"
    f_cat = np.zeros(len(a_cat), dtype=int)
    cm = confusion(a_cat, f_cat); mt = metrics_from_cm(cm)
    bd = binary_direction(a_cat, f_cat)
    print(f"  {nm}: 整体准确={mt['acc']:.4f}(=不变占比) 方向准确={bd['dir_acc']:.4f} HSS={mt['hss']:.4f}")

# ============================================================
# 8. Visualization
# ============================================================
out_dir = os.path.join(BASE, "评估结果")
THR_PLOT = 0

# Fig. 12: Confusion matrix heatmaps for the three lead times
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for ax, (col, pcol, nm) in zip(axes, HORIZONS):
    sub = df.dropna(subset=[col, pcol])
    a_cat = categorize(sub["obs"].values - sub[pcol].values, THR_PLOT)
    f_cat = categorize(sub[col].values   - sub[pcol].values, THR_PLOT)
    cm = confusion(a_cat, f_cat)
    cm_pct = cm / cm.sum() * 100
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues", ax=ax,
                xticklabels=[LABEL_NAME[l] for l in LABELS],
                yticklabels=[LABEL_NAME[l] for l in LABELS], cbar_kws={"label":"占比(%)"})
    ax.set_xlabel("预报趋势"); ax.set_ylabel("实际趋势")
    acc = np.trace(cm)/cm.sum()
    ax.set_title(f"{nm}预报 趋势混淆矩阵 (准确率={acc:.3f})")
plt.suptitle(f"F10.7 变化趋势混淆矩阵 (阈值={THR_PLOT} sfu, 行=实际, 列=预报)", y=1.02, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图12_趋势混淆矩阵.png"),dpi=130,bbox_inches="tight"); plt.close()

# Fig. 13: Direction accuracy versus threshold
fig, ax = plt.subplots(figsize=(10, 5.5))
thrs = [0,1,2,3,5,8,10,15,20]
for col, pcol, nm in HORIZONS:
    sub = df.dropna(subset=[col, pcol])
    das = []
    for t in thrs:
        a_cat = categorize(sub["obs"].values - sub[pcol].values, t)
        f_cat = categorize(sub[col].values   - sub[pcol].values, t)
        bd = binary_direction(a_cat, f_cat)
        das.append(bd["dir_acc"])
    ax.plot(thrs, das, marker="o", ms=5, lw=1.5, label=f"{nm}预报")
ax.set_xlabel("不变阈值 (sfu)"); ax.set_ylabel("方向准确率 (剔除不变样本)")
ax.set_title("趋势方向准确率随'不变'阈值变化")
ax.legend(); ax.set_ylim(0.5, 1.0)
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图13_方向准确率随阈值.png"),dpi=130); plt.close()

# Fig. 14: Increase/decrease capture rates by decade
dec_df = pd.DataFrame(dec_rows)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, metric, title in zip(axes, ["变大捕捉","变小捕捉"], ["变大趋势捕捉率(召回率)","变小趋势捕捉率(召回率)"]):
    piv = dec_df.pivot(index="年代", columns="预报", values=metric).reindex(DEC_ORDER)[["1天","2天","3天"]]
    piv.plot(kind="bar", ax=ax, color=["#2ca02c","#1f77b4","#d62728"])
    ax.set_title(title); ax.set_ylabel("捕捉率")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0); ax.set_ylim(0,1)
    ax.legend(title="预报时效")
plt.suptitle("各年代趋势捕捉率对比", y=1.02, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图14_年代趋势捕捉.png"),dpi=130,bbox_inches="tight"); plt.close()

# Fig. 15: Direction accuracy by activity level
lv_df = pd.DataFrame(lv_rows)
fig, ax = plt.subplots(figsize=(10, 5.5))
piv = lv_df.pivot(index="活动水平", columns="预报", values="方向准确").reindex(LEVEL_ORDER)[["1天","2天","3天"]]
piv.plot(kind="bar", ax=ax, color=["#2ca02c","#1f77b4","#d62728"])
ax.set_title("趋势方向准确率按活动水平"); ax.set_ylabel("方向准确率")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0); ax.set_ylim(0,1)
ax.legend(title="预报时效")
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图15_活动水平方向准确.png"),dpi=130); plt.close()

# Save results
pd.DataFrame(overall_rows).to_csv(os.path.join(out_dir,"10_趋势整体评估.csv"), index=False, encoding="utf-8-sig")
dec_df.to_csv(os.path.join(out_dir,"11_趋势按年代评估.csv"), index=False, encoding="utf-8-sig")
lv_df.to_csv(os.path.join(out_dir,"12_趋势按活动水平评估.csv"), index=False, encoding="utf-8-sig")

print("\n结果已保存: 10/11/12_趋势*.csv, 图12-15.png")

# ============================================================
# 9. English charts and CSV data export
# ============================================================
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# English mappings
EN_HORIZON = {"1天":"1-day", "2天":"2-day", "3天":"3-day"}
EN_LABEL = {-1:"Decreasing", 0:"Steady", 1:"Increasing"}
EN_DECADE = {"D1(1996-2005)":"D1", "D2(2006-2015)":"D2", "D3(2016-2025)":"D3"}
EN_LEVEL = {"低(<70)":"Low", "中(70-120)":"Medium", "高(>120)":"High"}

# --- Fig12: Trend confusion matrix (3 heatmaps, 1/2/3-day) ---
cm_rows = []
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for ax, (col, pcol, nm) in zip(axes, HORIZONS):
    sub = df.dropna(subset=[col, pcol])
    a_cat = categorize(sub["obs"].values - sub[pcol].values, THR_PLOT)
    f_cat = categorize(sub[col].values   - sub[pcol].values, THR_PLOT)
    cm = confusion(a_cat, f_cat)
    cm_pct = cm / cm.sum() * 100 if cm.sum() > 0 else cm.astype(float)
    for i, a_lab in enumerate(LABELS):
        for j, f_lab in enumerate(LABELS):
            cm_rows.append(dict(
                forecast_horizon=EN_HORIZON[nm],
                actual_trend=a_lab,
                forecast_trend=f_lab,
                count=int(cm[i, j]),
                percentage=float(cm_pct[i, j])
            ))
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues", ax=ax,
                xticklabels=[EN_LABEL[l] for l in LABELS],
                yticklabels=[EN_LABEL[l] for l in LABELS],
                cbar_kws={"label":"Proportion (%)"})
    ax.set_xlabel("Forecast trend"); ax.set_ylabel("Actual trend")
    acc = np.trace(cm)/cm.sum() if cm.sum() > 0 else np.nan
    ax.set_title(f"{EN_HORIZON[nm]} forecast Trend confusion matrix (accuracy={acc:.3f})")
plt.suptitle(f"F10.7 trend confusion matrix (threshold={THR_PLOT} sfu, rows=actual, cols=forecast)", y=1.02, fontsize=13)
plt.tight_layout()
pd.DataFrame(cm_rows).to_csv(os.path.join(out_dir, "Fig12_trend_confusion_matrix.csv"), index=False, encoding="utf-8-sig")
plt.savefig(os.path.join(out_dir, "Fig12_trend_confusion_matrix.png"), dpi=130, bbox_inches="tight")
plt.close()

# --- Fig13: Direction accuracy vs steady threshold ---
thrs = [0, 1, 2, 3, 5, 8, 10, 15, 20]
thr_rows = []
fig, ax = plt.subplots(figsize=(10, 5.5))
for col, pcol, nm in HORIZONS:
    sub = df.dropna(subset=[col, pcol])
    das = []
    for t in thrs:
        a_cat = categorize(sub["obs"].values - sub[pcol].values, t)
        f_cat = categorize(sub[col].values   - sub[pcol].values, t)
        bd = binary_direction(a_cat, f_cat)
        das.append(bd["dir_acc"])
        thr_rows.append(dict(threshold=t, forecast_horizon=EN_HORIZON[nm], direction_accuracy=bd["dir_acc"]))
    ax.plot(thrs, das, marker="o", ms=5, lw=1.5, label=f"{EN_HORIZON[nm]} forecast")
ax.set_xlabel("Steady threshold (sfu)")
ax.set_ylabel("Direction accuracy (excluding steady samples)")
ax.set_title("Direction accuracy vs steady threshold")
ax.legend(title="Forecast horizon"); ax.set_ylim(0, 1)
plt.tight_layout()
pd.DataFrame(thr_rows).to_csv(os.path.join(out_dir, "Fig13_direction_accuracy_vs_threshold.csv"), index=False, encoding="utf-8-sig")
plt.savefig(os.path.join(out_dir, "Fig13_direction_accuracy_vs_threshold.png"), dpi=130)
plt.close()

# --- Fig14: Trend capture rate by decade (2 bar charts) ---
dec_rows_en = []
for _, r in dec_df.iterrows():
    dec_rows_en.append(dict(
        decade=EN_DECADE[r["年代"]],
        forecast_horizon=EN_HORIZON[r["预报"]],
        increasing_capture=r["变大捕捉"],
        decreasing_capture=r["变小捕捉"]
    ))
pd.DataFrame(dec_rows_en).to_csv(os.path.join(out_dir, "Fig14_decade_trend_capture.csv"), index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, metric, title in zip(axes, ["变大捕捉", "变小捕捉"],
                             ["Increasing trend capture (recall)", "Decreasing trend capture (recall)"]):
    piv = dec_df.pivot(index="年代", columns="预报", values=metric).reindex(DEC_ORDER)[["1天", "2天", "3天"]]
    piv.columns = [EN_HORIZON[c] for c in piv.columns]
    piv.index = [EN_DECADE[i] for i in piv.index]
    piv.plot(kind="bar", ax=ax, color=["#2ca02c", "#1f77b4", "#d62728"])
    ax.set_title(title); ax.set_ylabel("Capture rate"); ax.set_xlabel("Decade")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0); ax.set_ylim(0, 1)
    ax.legend(title="Forecast horizon")
plt.suptitle("Trend capture rate by decade", y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Fig14_decade_trend_capture.png"), dpi=130, bbox_inches="tight")
plt.close()

# --- Fig15: Direction accuracy by activity level ---
lv_rows_en = []
for _, r in lv_df.iterrows():
    lv_rows_en.append(dict(
        activity_level=EN_LEVEL[r["活动水平"]],
        forecast_horizon=EN_HORIZON[r["预报"]],
        direction_accuracy=r["方向准确"]
    ))
pd.DataFrame(lv_rows_en).to_csv(os.path.join(out_dir, "Fig15_direction_accuracy_by_level.csv"), index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(10, 5.5))
piv = lv_df.pivot(index="活动水平", columns="预报", values="方向准确").reindex(LEVEL_ORDER)[["1天", "2天", "3天"]]
piv.columns = [EN_HORIZON[c] for c in piv.columns]
piv.index = [EN_LEVEL[i] for i in piv.index]
piv.plot(kind="bar", ax=ax, color=["#2ca02c", "#1f77b4", "#d62728"])
ax.set_title("Direction accuracy by activity level")
ax.set_ylabel("Direction accuracy"); ax.set_xlabel("Activity level")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0); ax.set_ylim(0, 1)
ax.legend(title="Forecast horizon")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Fig15_direction_accuracy_by_level.png"), dpi=130)
plt.close()

print("\nEnglish figures and CSV data saved: Fig12-15 .png/.csv")
