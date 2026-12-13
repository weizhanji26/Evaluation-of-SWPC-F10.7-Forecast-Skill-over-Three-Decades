# -*- coding: utf-8 -*-
"""
Comprehensive evaluation of F10.7 solar radio flux forecasts
Assesses the accuracy of SWPC 1/2/3-day-ahead forecasts against observations.
Metrics: MAE, RMSE, ME (bias), MAPE (relative error), MPE (relative bias), R, R^2, skill score, NSE, etc.
Perspectives: overall / solar cycle / cycle phase / activity level / year / season
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats
import seaborn as sns

# ---------- Chinese font (set after seaborn settings to avoid being reset) ----------
sns.set_style("whitegrid")
rcParams["font.family"] = "sans-serif"
rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# 1. Data loading and alignment
# ============================================================
def load_flux(path, col_name):
    df = pd.read_csv(path)
    df.columns = ["date", col_name]
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df

obs  = load_flux(os.path.join(BASE, "solarflux_observed.csv"), "obs")
f1   = load_flux(os.path.join(BASE, "solarflux_1day.csv"),    "f1")
f2   = load_flux(os.path.join(BASE, "solarflux_2day.csv"),    "f2")
f3   = load_flux(os.path.join(BASE, "solarflux_3day.csv"),    "f3")

# Merge by date; keep only dates with observations
df = obs.merge(f1, on="date", how="left").merge(f2, on="date", how="left").merge(f3, on="date", how="left")
df = df.dropna(subset=["obs"]).copy()
df["year"]  = df["date"].dt.year
df["month"] = df["date"].dt.month

# Persistence forecast baseline: forecast(D) = obs(D - n)
df["p1"] = df["obs"].shift(1)
df["p2"] = df["obs"].shift(2)
df["p3"] = df["obs"].shift(3)

print(f"观测样本总数: {len(df)}")
print(f"日期范围: {df['date'].min().date()} ~ {df['date'].max().date()}")
print(f"1天预报有效样本: {df['f1'].notna().sum()}")
print(f"2天预报有效样本: {df['f2'].notna().sum()}")
print(f"3天预报有效样本: {df['f3'].notna().sum()}")
print(f"观测值范围: {df['obs'].min()} ~ {df['obs'].max()}  均值={df['obs'].mean():.2f}")

# ============================================================
# 2. Solar cycle and phase labels
# ============================================================
# Based on solar_cycles.csv:
#   Cycle 23: minimum 1996-08, maximum 2001-11
#   Cycle 24: minimum 2008-12, maximum 2014-04
#   Cycle 25: minimum 2019-12, maximum ~2024-10 (determined from the smoothed sunspot number peak)
troughs = {23: pd.Timestamp(1996, 8, 1), 24: pd.Timestamp(2008, 12, 1), 25: pd.Timestamp(2019, 12, 1)}
peaks   = {23: pd.Timestamp(2001, 11, 1), 24: pd.Timestamp(2014, 4, 1), 25: pd.Timestamp(2024, 10, 1)}
# Next minimum (used as boundary): cycle 25 has no next minimum yet, so use the end of the data
next_trough_24 = troughs[25]
next_trough_25 = df["date"].max()

def assign_cycle(d):
    if d < troughs[24]:
        return 23
    elif d < troughs[25]:
        return 24
    else:
        return 25

def assign_phase(d):
    # Minimum phase: 6 months before/after the minimum; peak phase: 6 months before/after the maximum; ascending/descending phases cover the rest
    for c in (23, 24, 25):
        tr, pk = troughs[c], peaks[c]
        # Determine which cycle interval [tr, next minimum) a date belongs to
        nxt = next_trough_24 if c == 23 else (next_trough_25 if c == 25 else None)
        if c == 24:
            nxt = troughs[25]
        if c == 23:
            nxt = troughs[24]
        if tr <= d < nxt:
            if abs((d - tr).days) <= 183:
                return "极小期"
            if abs((d - pk).days) <= 183:
                return "峰期"
            if tr < d < pk:
                return "上升期"
            return "下降期"
    return "未知"

df["cycle"] = df["date"].map(assign_cycle)
df["phase"] = df["date"].map(assign_phase)

# Activity level classification (based on observed F10.7, in sfu)
def activity_level(v):
    if v < 70:
        return "低(<70)"
    elif v <= 120:
        return "中(70-120)"
    else:
        return "高(>120)"
df["level"] = df["obs"].map(activity_level)

# Seasons
season_map = {12:"冬季(DJF)", 1:"冬季(DJF)", 2:"冬季(DJF)",
              3:"春季(MAM)", 4:"春季(MAM)", 5:"春季(MAM)",
              6:"夏季(JJA)", 7:"夏季(JJA)", 8:"夏季(JJA)",
              9:"秋季(SON)", 10:"秋季(SON)", 11:"秋季(SON)"}
df["season"] = df["month"].map(season_map)

# ============================================================
# 3. Evaluation metric functions
# ============================================================
def metrics(obs_v, fc_v):
    """Compute a set of evaluation metrics, automatically excluding NaN."""
    o = np.asarray(obs_v, dtype=float)
    f = np.asarray(fc_v, dtype=float)
    m = ~(np.isnan(o) | np.isnan(f))
    o, f = o[m], f[m]
    n = len(o)
    if n == 0:
        return dict(n=0)
    err = f - o                       # forecast - observation
    abs_err = np.abs(err)
    mae  = np.mean(abs_err)
    rmse = np.sqrt(np.mean(err**2))
    me   = np.mean(err)               # bias (positive = overestimate)
    sd_err = np.std(err, ddof=1) if n > 1 else np.nan
    # Relative error (percent) - using observations as the denominator
    # Avoid obs=0; F10.7 is never actually zero, but add a guard for safety
    nonzero = o != 0
    mape = np.mean(np.abs((f[nonzero] - o[nonzero]) / o[nonzero])) * 100 if nonzero.any() else np.nan
    mpe  = np.mean((f[nonzero] - o[nonzero]) / o[nonzero]) * 100 if nonzero.any() else np.nan
    # Correlation coefficient and coefficient of determination
    if n > 2 and np.std(o) > 0 and np.std(f) > 0:
        r, p_r = stats.pearsonr(o, f)
        r2 = r**2
    else:
        r, p_r, r2 = np.nan, np.nan, np.nan
    # Nash-Sutcliffe efficiency
    nse = 1 - np.sum(err**2) / np.sum((o - np.mean(o))**2) if np.var(o) > 0 else np.nan
    # Maximum/minimum absolute error
    max_ae = np.max(abs_err)
    min_ae = np.min(abs_err)
    # Fraction of errors within a threshold
    within10 = np.mean(abs_err <= 10) * 100
    within20 = np.mean(abs_err <= 20) * 100
    return dict(n=n, MAE=mae, RMSE=rmse, ME=me, SD_err=sd_err,
                MAPE=mape, MPE=mpe, R=r, R2=r2, NSE=nse,
                MaxAE=max_ae, MinAE=min_ae, P_within10=within10, P_within20=within20)

def skill_score(obs_v, fc_v, pers_v):
    """Skill score (RMSE-based, relative to the persistence forecast)"""
    o = np.asarray(obs_v, float); f = np.asarray(fc_v, float); p = np.asarray(pers_v, float)
    m = ~(np.isnan(o) | np.isnan(f) | np.isnan(p))
    o, f, p = o[m], f[m], p[m]
    if len(o) == 0:
        return np.nan
    rmse_fc = np.sqrt(np.mean((f - o)**2))
    rmse_p  = np.sqrt(np.mean((p - o)**2))
    return 1 - (rmse_fc**2) / (rmse_p**2) if rmse_p > 0 else np.nan

HORIZONS = [("f1", "1天"), ("f2", "2天"), ("f3", "3天")]

# ============================================================
# 4. Overall evaluation
# ============================================================
print("\n" + "="*70)
print("一、整体评估 (全部样本)")
print("="*70)
overall_rows = []
for col, name in HORIZONS:
    mt = metrics(df["obs"], df[col])
    ss = skill_score(df["obs"], df[col], df["p"+col[-1]])
    mt["预报"] = name
    mt["技巧评分"] = ss
    overall_rows.append(mt)
overall_df = pd.DataFrame(overall_rows).set_index("预报")
overall_df = overall_df[["n","MAE","RMSE","ME","SD_err","MAPE","MPE","R","R2","NSE","技巧评分","MaxAE","MinAE","P_within10","P_within20"]]
print(overall_df.round(4).to_string())

# ============================================================
# 5. Evaluation by solar cycle
# ============================================================
print("\n" + "="*70)
print("二、按太阳活动周评估")
print("="*70)
cycle_rows = []
for cyc in sorted(df["cycle"].unique()):
    sub = df[df["cycle"] == cyc]
    for col, name in HORIZONS:
        mt = metrics(sub["obs"], sub[col])
        ss = skill_score(sub["obs"], sub[col], sub["p"+col[-1]])
        mt["活动周"] = f"第{cyc}周"; mt["预报"] = name; mt["技巧评分"] = ss
        cycle_rows.append(mt)
cycle_df = pd.DataFrame(cycle_rows).set_index(["活动周","预报"])
disp_cols = ["n","MAE","RMSE","ME","MAPE","MPE","R","R2","技巧评分","P_within10"]
print(cycle_df[disp_cols].round(4).to_string())

# ============================================================
# 6. Evaluation by cycle phase
# ============================================================
print("\n" + "="*70)
print("三、按活动周相位评估 (极小期/上升期/峰期/下降期)")
print("="*70)
phase_order = ["极小期","上升期","峰期","下降期"]
phase_rows = []
for ph in phase_order:
    sub = df[df["phase"] == ph]
    if len(sub) == 0:
        continue
    for col, name in HORIZONS:
        mt = metrics(sub["obs"], sub[col])
        ss = skill_score(sub["obs"], sub[col], sub["p"+col[-1]])
        mt["相位"] = ph; mt["预报"] = name; mt["技巧评分"] = ss
        phase_rows.append(mt)
phase_df = pd.DataFrame(phase_rows).set_index(["相位","预报"])
print(phase_df[disp_cols].round(4).to_string())

# ============================================================
# 7. Evaluation by activity level
# ============================================================
print("\n" + "="*70)
print("四、按太阳活动水平评估 (基于观测 F10.7)")
print("="*70)
level_order = ["低(<70)","中(70-120)","高(>120)"]
level_rows = []
for lv in level_order:
    sub = df[df["level"] == lv]
    if len(sub) == 0:
        continue
    for col, name in HORIZONS:
        mt = metrics(sub["obs"], sub[col])
        ss = skill_score(sub["obs"], sub[col], sub["p"+col[-1]])
        mt["活动水平"] = lv; mt["预报"] = name; mt["技巧评分"] = ss
        level_rows.append(mt)
level_df = pd.DataFrame(level_rows).set_index(["活动水平","预报"])
print(level_df[disp_cols].round(4).to_string())

# ============================================================
# 8. Evaluation by year
# ============================================================
print("\n" + "="*70)
print("五、按年份评估 (RMSE 与 MAPE)")
print("="*70)
year_rows = []
for yr in sorted(df["year"].unique()):
    sub = df[df["year"] == yr]
    row = {"年份": yr, "样本数": len(sub), "观测均值": sub["obs"].mean()}
    for col, name in HORIZONS:
        mt = metrics(sub["obs"], sub[col])
        row[f"{name}_RMSE"] = mt["RMSE"]
        row[f"{name}_MAPE"] = mt["MAPE"]
        row[f"{name}_MAE"]  = mt["MAE"]
    year_rows.append(row)
year_df = pd.DataFrame(year_rows).set_index("年份")
print(year_df.round(3).to_string())

# ============================================================
# 9. Evaluation by season
# ============================================================
print("\n" + "="*70)
print("六、按季节评估")
print("="*70)
season_rows = []
for se in ["春季(MAM)","夏季(JJA)","秋季(SON)","冬季(DJF)"]:
    sub = df[df["season"] == se]
    if len(sub) == 0:
        continue
    for col, name in HORIZONS:
        mt = metrics(sub["obs"], sub[col])
        ss = skill_score(sub["obs"], sub[col], sub["p"+col[-1]])
        mt["季节"] = se; mt["预报"] = name; mt["技巧评分"] = ss
        season_rows.append(mt)
season_df = pd.DataFrame(season_rows).set_index(["季节","预报"])
print(season_df[disp_cols].round(4).to_string())

# ============================================================
# 10. Save results to CSV
# ============================================================
out_dir = os.path.join(BASE, "评估结果")
os.makedirs(out_dir, exist_ok=True)
overall_df.round(4).to_csv(os.path.join(out_dir, "1_整体评估.csv"), encoding="utf-8-sig")
cycle_df[disp_cols].round(4).to_csv(os.path.join(out_dir, "2_按活动周评估.csv"), encoding="utf-8-sig")
phase_df[disp_cols].round(4).to_csv(os.path.join(out_dir, "3_按相位评估.csv"), encoding="utf-8-sig")
level_df[disp_cols].round(4).to_csv(os.path.join(out_dir, "4_按活动水平评估.csv"), encoding="utf-8-sig")
year_df.round(3).to_csv(os.path.join(out_dir, "5_按年份评估.csv"), encoding="utf-8-sig")
season_df[disp_cols].round(4).to_csv(os.path.join(out_dir, "6_按季节评估.csv"), encoding="utf-8-sig")

# ============================================================
# 11. Visualization
# ============================================================
PAL = {"1天": "#2ca02c", "2天": "#1f77b4", "3天": "#d62728"}

# --- Fig. 1: Time series overview (with cycle minima/maxima marked) ---
fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(df["date"], df["obs"], color="gray", lw=0.5, label="观测", alpha=0.8)
for col, name in HORIZONS:
    sub = df.dropna(subset=[col])
    ax.plot(sub["date"], sub[col], lw=0.4, alpha=0.55, label=f"{name}预报", color=PAL[name])
for c, tr in troughs.items():
    ax.axvline(tr, color="purple", ls="--", lw=0.8, alpha=0.6)
for c, pk in peaks.items():
    ax.axvline(pk, color="orange", ls=":", lw=0.8, alpha=0.6)
ax.set_title("F10.7 观测值与 SWPC 1/2/3 天预报时间序列 (紫虚线=谷, 橙点线=峰)")
ax.set_xlabel("日期"); ax.set_ylabel("F10.7 (sfu)")
ax.legend(loc="upper right", ncol=4, fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "图1_时间序列总览.png"), dpi=130); plt.close()

# --- Fig. 2: Error distribution by forecast lead time (boxplot) ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
err_data = []
for col, name in HORIZONS:
    e = (df[col] - df["obs"]).dropna()
    err_data.append(pd.DataFrame({"误差": e.values, "预报": name}))
err_all = pd.concat(err_data, ignore_index=True)
sns.boxplot(data=err_all, x="预报", y="误差", order=["1天","2天","3天"],
            palette=PAL, ax=axes[0], showfliers=False)
axes[0].axhline(0, color="k", lw=0.8)
axes[0].set_title("预报误差分布 (箱线图, 去离群值)")
axes[0].set_ylabel("误差 = 预报 - 观测 (sfu)")
# Relative error distribution
rel_data = []
for col, name in HORIZONS:
    e = ((df[col] - df["obs"]) / df["obs"] * 100).dropna()
    rel_data.append(pd.DataFrame({"相对误差(%)": e.values, "预报": name}))
rel_all = pd.concat(rel_data, ignore_index=True)
sns.boxplot(data=rel_all, x="预报", y="相对误差(%)", order=["1天","2天","3天"],
            palette=PAL, ax=axes[1], showfliers=False)
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_title("相对误差分布 (箱线图)")
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "图2_误差分布.png"), dpi=130); plt.close()

# --- Fig. 3: RMSE and MAPE over years ---
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
ax2 = axes[0].twinx()
for col, name in HORIZONS:
    axes[0].plot(year_df.index, year_df[f"{name}_RMSE"], marker="o", ms=3, lw=1.2, label=f"{name}RMSE", color=PAL[name])
ax2.plot(year_df.index, year_df["观测均值"], color="gray", ls="--", lw=1, label="观测均值")
axes[0].set_ylabel("RMSE (sfu)"); ax2.set_ylabel("观测均值 (sfu)", color="gray")
axes[0].legend(loc="upper left", fontsize=9); ax2.legend(loc="upper right", fontsize=9)
axes[0].set_title("各预报时效 RMSE 随年份变化 (灰虚线=当年观测均值)")
for col, name in HORIZONS:
    axes[1].plot(year_df.index, year_df[f"{name}_MAPE"], marker="s", ms=3, lw=1.2, label=f"{name}MAPE", color=PAL[name])
axes[1].set_ylabel("MAPE (%)"); axes[1].set_xlabel("年份")
axes[1].legend(loc="upper left", fontsize=9)
axes[1].set_title("各预报时效 MAPE 随年份变化")
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "图3_年度RMSE_MAPE.png"), dpi=130); plt.close()

# --- Fig. 4: Scatter plot of forecast vs observation ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
lims = [df["obs"].min()-5, df["obs"].max()+5]
for ax, (col, name) in zip(axes, HORIZONS):
    sub = df.dropna(subset=[col])
    ax.scatter(sub["obs"], sub[col], s=2, alpha=0.15, color=PAL[name])
    ax.plot(lims, lims, "k--", lw=1)
    mt = metrics(sub["obs"], sub[col])
    ax.set_title(f"{name}预报  (R={mt['R']:.4f}, R²={mt['R2']:.4f}, RMSE={mt['RMSE']:.2f})")
    ax.set_xlabel("观测 (sfu)"); ax.set_ylabel("预报 (sfu)")
    ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
plt.suptitle("预报值 vs 观测值 散点图", y=1.02, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "图4_散点图.png"), dpi=130, bbox_inches="tight"); plt.close()

# --- Fig. 5: RMSE bar chart by cycle / phase / activity level ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
# Solar cycle
piv = cycle_df["RMSE"].unstack("预报")[["1天","2天","3天"]]
piv.plot(kind="bar", ax=axes[0], color=[PAL[c] for c in ["1天","2天","3天"]])
axes[0].set_title("各活动周 RMSE"); axes[0].set_ylabel("RMSE (sfu)")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
# Phase
piv2 = phase_df["RMSE"].unstack("预报").reindex(phase_order)[["1天","2天","3天"]]
piv2.plot(kind="bar", ax=axes[1], color=[PAL[c] for c in ["1天","2天","3天"]])
axes[1].set_title("各相位 RMSE"); axes[1].set_ylabel("RMSE (sfu)")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
# Activity level
piv3 = level_df["RMSE"].unstack("预报").reindex(level_order)[["1天","2天","3天"]]
piv3.plot(kind="bar", ax=axes[2], color=[PAL[c] for c in ["1天","2天","3天"]])
axes[2].set_title("各活动水平 RMSE"); axes[2].set_ylabel("RMSE (sfu)")
axes[2].set_xticklabels(axes[2].get_xticklabels(), rotation=0)
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "图5_分组RMSE柱状图.png"), dpi=130); plt.close()

# --- Fig. 6: MAPE bar chart by activity level ---
fig, ax = plt.subplots(figsize=(8, 5))
piv4 = level_df["MAPE"].unstack("预报").reindex(level_order)[["1天","2天","3天"]]
piv4.plot(kind="bar", ax=ax, color=[PAL[c] for c in ["1天","2天","3天"]])
ax.set_title("各活动水平 MAPE (相对误差)")
ax.set_ylabel("MAPE (%)")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "图6_活动水平MAPE.png"), dpi=130); plt.close()

# --- Fig. 7: Skill score comparison ---
fig, ax = plt.subplots(figsize=(9, 5))
ss_data = []
for col, name in HORIZONS:
    ss_data.append({"预报": name, "整体": overall_df.loc[name, "技巧评分"]})
    for cyc in sorted(df["cycle"].unique()):
        sub = df[df["cycle"] == cyc]
        ss_data.append({"预报": name, f"第{cyc}周": skill_score(sub["obs"], sub[col], sub["p"+col[-1]])})
ss_df = pd.DataFrame(ss_data).set_index("预报")
ss_df.plot(kind="bar", ax=ax)
ax.set_title("技巧评分 (相对持续性预报, >0 表示优于持续性)")
ax.set_ylabel("技巧评分")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "图7_技巧评分.png"), dpi=130); plt.close()

print("\n所有结果已保存至: ", out_dir)
print("生成的图表: 图1~图7 共7张; CSV结果表 6份。")

# ============================================================
# 12. English charts + CSV data export (appended after existing code; no existing code modified)
# ============================================================
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# English mappings
EN_HORIZONS = [("f1", "1-day"), ("f2", "2-day"), ("f3", "3-day")]
EN_PAL = {"1-day": "#2ca02c", "2-day": "#1f77b4", "3-day": "#d62728"}
EN_CN_MAP = {"1天": "1-day", "2天": "2-day", "3天": "3-day"}
CN_BY_COL = {col: name for col, name in HORIZONS}
EN_PHASE = {"极小期": "Minimum", "上升期": "Ascending", "峰期": "Peak", "下降期": "Declining"}
EN_LEVEL = {"低(<70)": "Low (<70)", "中(70-120)": "Medium (70-120)", "高(>120)": "High (>120)"}
EN_CYCLE = {23: "Cycle 23", 24: "Cycle 24", 25: "Cycle 25"}
EN_COLORS = [EN_PAL["1-day"], EN_PAL["2-day"], EN_PAL["3-day"]]

# --- Fig. 1: Time series overview (English) ---
fig1_csv = df[["date", "obs", "f1", "f2", "f3"]].copy()
fig1_csv["date"] = fig1_csv["date"].dt.strftime("%Y-%m-%d")
fig1_csv.to_csv(os.path.join(out_dir, "Fig1_timeseries_overview_data.csv"), index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(df["date"], df["obs"], color="gray", lw=0.5, label="Observed", alpha=0.8)
for col, en in EN_HORIZONS:
    sub = df.dropna(subset=[col])
    ax.plot(sub["date"], sub[col], lw=0.4, alpha=0.55, label=f"{en} forecast", color=EN_PAL[en])
for c, tr in troughs.items():
    ax.axvline(tr, color="purple", ls="--", lw=0.8, alpha=0.6)
for c, pk in peaks.items():
    ax.axvline(pk, color="orange", ls=":", lw=0.8, alpha=0.6)
ax.set_title("F10.7 Observed and SWPC 1/2/3-day Forecast Time Series (purple dashed = trough, orange dotted = peak)")
ax.set_xlabel("Date"); ax.set_ylabel("F10.7 (sfu)")
ax.legend(loc="upper right", ncol=4, fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "Fig1_timeseries_overview.png"), dpi=130); plt.close()

# --- Fig. 2: Error distribution (English) ---
err_long_rows = []
for col, en in EN_HORIZONS:
    e = (df[col] - df["obs"])
    re = (df[col] - df["obs"]) / df["obs"] * 100
    err_long_rows.append(pd.DataFrame({
        "forecast_horizon": en,
        "error": e.values,
        "relative_error_pct": re.values
    }))
err_long = pd.concat(err_long_rows, ignore_index=True)
err_long.to_csv(os.path.join(out_dir, "Fig2_error_distribution_data.csv"), index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
err_plot = err_long.copy()
err_plot["forecast_horizon"] = pd.Categorical(err_plot["forecast_horizon"],
                                              categories=["1-day", "2-day", "3-day"], ordered=True)
sns.boxplot(data=err_plot.dropna(subset=["error"]), x="forecast_horizon", y="error",
            palette=EN_PAL, ax=axes[0], showfliers=False)
axes[0].axhline(0, color="k", lw=0.8)
axes[0].set_title("Forecast Error Distribution (boxplot, outliers hidden)")
axes[0].set_xlabel("Forecast horizon")
axes[0].set_ylabel("Error = Forecast - Observed (sfu)")
sns.boxplot(data=err_plot.dropna(subset=["relative_error_pct"]), x="forecast_horizon", y="relative_error_pct",
            palette=EN_PAL, ax=axes[1], showfliers=False)
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_title("Relative Error Distribution (boxplot)")
axes[1].set_xlabel("Forecast horizon")
axes[1].set_ylabel("Relative error (%)")
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "Fig2_error_distribution.png"), dpi=130); plt.close()

# --- Fig. 3: Annual RMSE / MAPE (English) ---
year_en = year_df.reset_index().rename(columns={
    "年份": "year",
    "样本数": "n",
    "观测均值": "obs_mean",
    "1天_RMSE": "1day_RMSE", "1天_MAPE": "1day_MAPE", "1天_MAE": "1day_MAE",
    "2天_RMSE": "2day_RMSE", "2天_MAPE": "2day_MAPE", "2天_MAE": "2day_MAE",
    "3天_RMSE": "3day_RMSE", "3天_MAPE": "3day_MAPE", "3天_MAE": "3day_MAE",
})
year_en.to_csv(os.path.join(out_dir, "Fig3_annual_rmse_mape_data.csv"), index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
ax2 = axes[0].twinx()
for col, en in EN_HORIZONS:
    cn = CN_BY_COL[col]
    axes[0].plot(year_df.index, year_df[f"{cn}_RMSE"], marker="o", ms=3, lw=1.2,
                 label=f"{en} RMSE", color=EN_PAL[en])
ax2.plot(year_df.index, year_df["观测均值"], color="gray", ls="--", lw=1, label="Observed mean")
axes[0].set_ylabel("RMSE (sfu)"); ax2.set_ylabel("Observed mean (sfu)", color="gray")
axes[0].legend(loc="upper left", fontsize=9); ax2.legend(loc="upper right", fontsize=9)
axes[0].set_title("Annual RMSE by Forecast Horizon (gray dashed = annual observed mean)")
for col, en in EN_HORIZONS:
    cn = CN_BY_COL[col]
    axes[1].plot(year_df.index, year_df[f"{cn}_MAPE"], marker="s", ms=3, lw=1.2,
                 label=f"{en} MAPE", color=EN_PAL[en])
axes[1].set_ylabel("MAPE (%)"); axes[1].set_xlabel("Year")
axes[1].legend(loc="upper left", fontsize=9)
axes[1].set_title("Annual MAPE by Forecast Horizon")
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "Fig3_annual_rmse_mape.png"), dpi=130); plt.close()

# --- Fig. 4: Scatter plot of forecast vs observation (English) ---
fig4_csv = df[["date", "obs", "f1", "f2", "f3"]].dropna().copy()
fig4_csv["date"] = fig4_csv["date"].dt.strftime("%Y-%m-%d")
fig4_csv.to_csv(os.path.join(out_dir, "Fig4_scatter_forecast_vs_obs_data.csv"), index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
lims = [df["obs"].min() - 5, df["obs"].max() + 5]
for ax, (col, en) in zip(axes, EN_HORIZONS):
    sub = df.dropna(subset=[col])
    ax.scatter(sub["obs"], sub[col], s=2, alpha=0.15, color=EN_PAL[en])
    ax.plot(lims, lims, "k--", lw=1)
    mt = metrics(sub["obs"], sub[col])
    ax.set_title(f"{en} forecast (R={mt['R']:.4f}, R²={mt['R2']:.4f}, RMSE={mt['RMSE']:.2f})")
    ax.set_xlabel("Observed (sfu)"); ax.set_ylabel("Forecast (sfu)")
    ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
plt.suptitle("Forecast vs Observed Scatter", y=1.02, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "Fig4_scatter_forecast_vs_obs.png"), dpi=130, bbox_inches="tight"); plt.close()

# --- Fig. 5: Grouped RMSE bar chart (English) ---
group_rows = []
# by solar cycle
for cyc in sorted(df["cycle"].unique()):
    sub = df[df["cycle"] == cyc]
    for col, en in EN_HORIZONS:
        mt = metrics(sub["obs"], sub[col])
        group_rows.append({"grouping": "cycle", "group_value": EN_CYCLE[cyc],
                           "forecast_horizon": en, "RMSE": mt["RMSE"]})
# by phase
for ph in phase_order:
    sub = df[df["phase"] == ph]
    if len(sub) == 0:
        continue
    for col, en in EN_HORIZONS:
        mt = metrics(sub["obs"], sub[col])
        group_rows.append({"grouping": "phase", "group_value": EN_PHASE[ph],
                           "forecast_horizon": en, "RMSE": mt["RMSE"]})
# by activity level
for lv in level_order:
    sub = df[df["level"] == lv]
    if len(sub) == 0:
        continue
    for col, en in EN_HORIZONS:
        mt = metrics(sub["obs"], sub[col])
        group_rows.append({"grouping": "level", "group_value": EN_LEVEL[lv],
                           "forecast_horizon": en, "RMSE": mt["RMSE"]})
group_long = pd.DataFrame(group_rows)
group_long.to_csv(os.path.join(out_dir, "Fig5_grouped_rmse_data.csv"), index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
# cycle
piv_c = cycle_df["RMSE"].unstack("预报")[["1天", "2天", "3天"]]
piv_c.index = [EN_CYCLE[int(str(i).replace("第", "").replace("周", ""))] for i in piv_c.index]
piv_c.columns = ["1-day", "2-day", "3-day"]
piv_c.plot(kind="bar", ax=axes[0], color=EN_COLORS)
axes[0].set_title("RMSE by solar cycle"); axes[0].set_ylabel("RMSE (sfu)")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0); axes[0].set_xlabel("")
# phase
piv_p = phase_df["RMSE"].unstack("预报").reindex(phase_order)[["1天", "2天", "3天"]]
piv_p.index = [EN_PHASE[p] for p in piv_p.index]
piv_p.columns = ["1-day", "2-day", "3-day"]
piv_p.plot(kind="bar", ax=axes[1], color=EN_COLORS)
axes[1].set_title("RMSE by phase"); axes[1].set_ylabel("RMSE (sfu)")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0); axes[1].set_xlabel("")
# level
piv_l = level_df["RMSE"].unstack("预报").reindex(level_order)[["1天", "2天", "3天"]]
piv_l.index = [EN_LEVEL[l] for l in piv_l.index]
piv_l.columns = ["1-day", "2-day", "3-day"]
piv_l.plot(kind="bar", ax=axes[2], color=EN_COLORS)
axes[2].set_title("RMSE by activity level"); axes[2].set_ylabel("RMSE (sfu)")
axes[2].set_xticklabels(axes[2].get_xticklabels(), rotation=0); axes[2].set_xlabel("")
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "Fig5_grouped_rmse.png"), dpi=130); plt.close()

# --- Fig. 6: Activity-level MAPE (English) ---
mape_lvl = level_df["MAPE"].unstack("预报").reindex(level_order)[["1天", "2天", "3天"]]
mape_lvl.index = [EN_LEVEL[l] for l in mape_lvl.index]
mape_lvl.index.name = "activity_level"
mape_lvl.columns = ["1day_MAPE", "2day_MAPE", "3day_MAPE"]
mape_lvl.reset_index().to_csv(os.path.join(out_dir, "Fig6_mape_by_activity_level_data.csv"),
                              index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(8, 5))
mape_plot = mape_lvl.copy()
mape_plot.columns = ["1-day", "2-day", "3-day"]
mape_plot.plot(kind="bar", ax=ax, color=EN_COLORS)
ax.set_title("MAPE by Activity Level (relative error)")
ax.set_ylabel("MAPE (%)")
ax.set_xlabel("Activity level")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "Fig6_mape_by_activity_level.png"), dpi=130); plt.close()

# --- Fig. 7: Skill score (English) ---
ss_rows = []
for col, en in EN_HORIZONS:
    cn = CN_BY_COL[col]
    row = {"forecast_horizon": en, "overall": overall_df.loc[cn, "技巧评分"]}
    for cyc in sorted(df["cycle"].unique()):
        sub = df[df["cycle"] == cyc]
        row[f"cycle{cyc}"] = skill_score(sub["obs"], sub[col], sub["p" + col[-1]])
    ss_rows.append(row)
ss_en = pd.DataFrame(ss_rows)
ss_en.to_csv(os.path.join(out_dir, "Fig7_skill_score_data.csv"), index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(9, 5))
ss_plot = ss_en.set_index("forecast_horizon").copy()
ss_plot.columns = ["Overall" if c == "overall" else c.replace("cycle", "Cycle ") for c in ss_plot.columns]
ss_plot.plot(kind="bar", ax=ax)
ax.set_title("Skill Score (relative to persistence, >0 means better than persistence)")
ax.set_ylabel("Skill score")
ax.set_xlabel("Forecast horizon")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout(); plt.savefig(os.path.join(out_dir, "Fig7_skill_score.png"), dpi=130); plt.close()

print("\n英文版图表与CSV数据已生成 (Fig1~Fig7 PNG + 对应 _data.csv)。")
