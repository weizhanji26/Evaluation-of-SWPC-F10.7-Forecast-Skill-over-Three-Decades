# -*- coding: utf-8 -*-
"""
Analysis of F10.7 forecast skill trends over time (30 years)
=============================================================
Objective: Test whether SWPC forecast errors decline significantly over time after
removing the influence of solar activity strength.
Three decades: D1=1996-2005, D2=2006-2015, D3=2016-2025

Four methods to remove the effect of activity strength:
  1. Relative error (MAPE / relative absolute error): normalize by observed values to remove magnitude effects
  2. Skill score: use concurrent persistence forecasts as the baseline, which shares the same activity level
  3. Activity-level stratification: compare the three decades within low/medium/high activity bins
  4. ANCOVA: |error| ~ observation + decade, testing whether the decade effect is significant after controlling for observations

Significance tests (based on annual aggregates to avoid daily-data autocorrelation):
  - Trend: Spearman / Kendall rank correlation (year vs annual metric)
  - Decade differences: Kruskal-Wallis test + pairwise Mann-Whitney U (Bonferroni correction)
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
rcParams["font.family"] = "sans-serif"
rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# 1. Data loading
# ============================================================
def load_flux(path, col_name):
    d = pd.read_csv(path); d.columns = ["date", col_name]
    d["date"] = pd.to_datetime(d["date"].astype(str), format="%Y%m%d")
    return d

obs = load_flux(os.path.join(BASE, "solarflux_observed.csv"), "obs")
f1  = load_flux(os.path.join(BASE, "solarflux_1day.csv"),    "f1")
f2  = load_flux(os.path.join(BASE, "solarflux_2day.csv"),    "f2")
f3  = load_flux(os.path.join(BASE, "solarflux_3day.csv"),    "f3")
df = obs.merge(f1,on="date",how="left").merge(f2,on="date",how="left").merge(f3,on="date",how="left")
df = df.dropna(subset=["obs"]).copy()
df["year"]  = df["date"].dt.year
df["month"] = df["date"].dt.month

# Persistence forecast
df["p1"] = df["obs"].shift(1); df["p2"] = df["obs"].shift(2); df["p3"] = df["obs"].shift(3)

# Decade labels
def decade(y):
    if 1996 <= y <= 2005: return "D1(1996-2005)"
    elif 2006 <= y <= 2015: return "D2(2006-2015)"
    else: return "D3(2016-2025)"
df["decade"] = df["year"].map(decade)
DEC_ORDER = ["D1(1996-2005)", "D2(2006-2015)", "D3(2016-2025)"]
DEC_YEARS = {"D1(1996-2005)": range(1996, 2006),
             "D2(2006-2015)": range(2006, 2016),
             "D3(2016-2025)": range(2016, 2026)}

HORIZONS = [("f1","1天"), ("f2","2天"), ("f3","3天")]

# Activity-level stratification (based on observed F10.7)
def level(v):
    if v < 70: return "低(<70)"
    elif v <= 120: return "中(70-120)"
    else: return "高(>120)"
df["level"] = df["obs"].map(level)
LEVEL_ORDER = ["低(<70)","中(70-120)","高(>120)"]

print(f"样本总数: {len(df)}  日期: {df['date'].min().date()}~{df['date'].max().date()}")
for d in DEC_ORDER:
    sub = df[df["decade"]==d]
    print(f"  {d}: n={len(sub)}, 观测均值={sub['obs'].mean():.1f} sfu")

# ============================================================
# Metric functions
# ============================================================
def metrics(sub, col, pers_col):
    o = sub["obs"].values.astype(float); f = sub[col].values.astype(float); p = sub[pers_col].values.astype(float)
    m = ~(np.isnan(o)|np.isnan(f)|np.isnan(p)); o,f,p = o[m],f[m],p[m]
    if len(o)==0: return dict(n=0)
    err = f-o; ae = np.abs(err)
    nz = o!=0
    mae = np.mean(ae); rmse = np.sqrt(np.mean(err**2)); me = np.mean(err)
    mape = np.mean(np.abs((f[nz]-o[nz])/o[nz]))*100 if nz.any() else np.nan
    mre  = np.mean(ae[nz]/o[nz]) if nz.any() else np.nan        # Mean relative absolute error
    rmse_p = np.sqrt(np.mean((p-o)**2))
    ss = 1 - (rmse**2)/(rmse_p**2) if rmse_p>0 else np.nan
    return dict(n=len(o), MAE=mae, RMSE=rmse, ME=me, MAPE=mape, MRE=mre, SS=ss,
                obs_mean=np.mean(o), rmse_pers=rmse_p)

# ============================================================
# 2. Raw (unnormalized) decade comparison - showing the confounding effect of activity strength
# ============================================================
print("\n"+"="*72)
print("一、原始误差十年对比 (未剔除活动强弱, 仅供参考)")
print("="*72)
rows=[]
for d in DEC_ORDER:
    sub = df[df["decade"]==d]
    for col,nm in HORIZONS:
        mt = metrics(sub, col, "p"+col[-1])
        mt.update(年代=d, 预报=nm); rows.append(mt)
raw_df = pd.DataFrame(rows).set_index(["年代","预报"])
print(raw_df[["n","obs_mean","MAE","RMSE","MAPE","SS"]].round(3).to_string())
print("\n注: D2 观测均值最低(弱活动周24), 故原始误差也最低 —— 不能据此判断预报水平提升。")

# ============================================================
# 3. Decade comparison after removing activity-strength effects
# ============================================================
print("\n"+"="*72)
print("二、剔除活动强弱后的十年对比")
print("="*72)

# (a) Relative error metrics: MAPE and mean relative absolute error (MRE)
print("\n(a) 相对误差指标 (用观测值归一化):")
print(raw_df[["MAPE","MRE"]].round(4).to_string())

# (b) Skill score (relative to the persistence forecast baseline)
print("\n(b) 技巧评分 (相对持续性预报, 基线含相同活动水平, >0 优于持续性):")
ss_piv = raw_df["SS"].unstack("预报")[["1天","2天","3天"]].reindex(DEC_ORDER)
print(ss_piv.round(4).to_string())

# (c) Activity-level stratified decade comparison - key analysis
print("\n(c) 活动水平分层: 在同一活动区间内比较三个十年 (RMSE)")
strat_rows=[]
for lv in LEVEL_ORDER:
    for d in DEC_ORDER:
        sub = df[(df["level"]==lv)&(df["decade"]==d)]
        for col,nm in HORIZONS:
            mt = metrics(sub, col, "p"+col[-1])
            mt.update(水平=lv, 年代=d, 预报=nm); strat_rows.append(mt)
strat_df = pd.DataFrame(strat_rows).set_index(["水平","年代","预报"])
for lv in LEVEL_ORDER:
    print(f"\n  [{lv}]")
    piv = strat_df.loc[lv, "RMSE"].unstack("预报")[["1天","2天","3天"]].unstack("年代").reindex(DEC_ORDER)
    # Simplified display: RMSE by decade and lead time for each level
    sub2 = strat_df.loc[lv][["RMSE","MAPE","SS"]].round(3)
    print(sub2.to_string())

# ============================================================
# 4. Annual aggregated metrics (for trend and significance tests; avoids daily-data autocorrelation)
# ============================================================
def annual_metrics(df, col, pers_col):
    out=[]
    for y in sorted(df["year"].unique()):
        sub = df[df["year"]==y]
        mt = metrics(sub, col, pers_col)
        mt["year"]=y; out.append(mt)
    return pd.DataFrame(out).set_index("year")

annual = {}
for col,nm in HORIZONS:
    annual[nm] = annual_metrics(df, col, "p"+col[-1])

# ============================================================
# 5. Significance tests
# ============================================================
print("\n"+"="*72)
print("三、显著性检验 (基于 30 个年度聚合值)")
print("="*72)

alpha = 0.05
def bonferroni(k=3): return alpha/k

results = []

print("\n(a) 年代趋势 —— Spearman / Kendall 秩相关 (年份 vs 年度指标)")
print("    负相关 = 指标随年份下降(改善); 正相关 = 上升(恶化)")
print("-"*72)
for nm in ["1天","2天","3天"]:
    a = annual[nm]
    for metric in ["MAPE","RMSE","SS","MRE"]:
        rs, ps = stats.spearmanr(a.index, a[metric])
        rk, pk = stats.kendalltau(a.index, a[metric])
        direction = "下降(改善)" if rs<0 else "上升(恶化)"
        if metric=="SS": direction = "上升(改善)" if rs>0 else "下降(恶化)"
        sig = "***" if ps<0.01 else ("**" if ps<bonferroni() else ("*" if ps<0.05 else "ns"))
        print(f"  {nm} {metric:5s}: Spearman r={rs:+.3f} p={ps:.4f} {sig}  | Kendall τ={rk:+.3f} p={pk:.4f}  → {direction}")
        results.append(dict(预报=nm, 指标=metric, Spearman_r=rs, Spearman_p=ps,
                            Kendall_tau=rk, Kendall_p=pk, 方向=direction, 显著=sig))

print("\n(b) 三年代差异 —— Kruskal-Wallis 检验 (3组年度值总体差异)")
print("-"*72)
for nm in ["1天","2天","3天"]:
    a = annual[nm]
    for metric in ["MAPE","RMSE","SS","MRE"]:
        groups = [a.loc[a.index.isin(range(1996,2006)), metric].dropna().values,
                  a.loc[a.index.isin(range(2006,2016)), metric].dropna().values,
                  a.loc[a.index.isin(range(2016,2026)), metric].dropna().values]
        if any(len(g)<3 for g in groups): continue
        H,p = stats.kruskal(*groups)
        sig = "***" if p<0.01 else ("**" if p<bonferroni() else ("*" if p<0.05 else "ns"))
        print(f"  {nm} {metric:5s}: H={H:.3f} p={p:.4f} {sig}")
        results.append(dict(预报=nm, 指标=metric, 检验="Kruskal-Wallis", 统计量=H, p值=p, 显著=sig))

print("\n(c) 逐对年代比较 —— Mann-Whitney U (Bonferroni 校正 α=0.05/3=%.4f)" % bonferroni())
print("-"*72)
pairs = [("D1","D2",range(1996,2006),range(2006,2016)),
         ("D2","D3",range(2006,2016),range(2016,2026)),
         ("D1","D3",range(1996,2006),range(2016,2026))]
for nm in ["1天","2天","3天"]:
    a = annual[nm]
    for metric in ["MAPE","RMSE","SS","MRE"]:
        for n1,n2,r1,r2 in pairs:
            g1 = a.loc[a.index.isin(r1), metric].dropna().values
            g2 = a.loc[a.index.isin(r2), metric].dropna().values
            if len(g1)<3 or len(g2)<3: continue
            U,p = stats.mannwhitneyu(g1,g2,alternative="two-sided")
            # Direction: whether the later decade is lower (improved)
            med1,med2 = np.median(g1), np.median(g2)
            better = med2 < med1 if metric!="SS" else med2 > med1
            arrow = "改善↓" if better else "恶化↑"
            sig = "***" if p<0.01 else ("**" if p<bonferroni() else ("*" if p<0.05 else "ns"))
            print(f"  {nm} {metric:5s} {n1}→{n2}: 中位数 {med1:.3f}→{med2:.3f} {arrow}  U p={p:.4f} {sig}")
            results.append(dict(预报=nm, 指标=metric, 检验=f"MannWhitney_{n1}_{n2}",
                                统计量=U, p值=p, 方向=arrow, 显著=sig))

# ============================================================
# 6. ANCOVA: |error| ~ observation + decade (testing decade effect after controlling for activity level)
# ============================================================
print("\n"+"+"*72)
print("四、ANCOVA 协方差分析: |误差| = 观测值 + 年代 (控制活动后年代效应)")
print("+"*72)
print("模型: abs_err ~ obs + C(decade)  ;  检验年代因子是否显著")
print("-"*72)
for col,nm in HORIZONS:
    sub = df[["obs",col,"decade"]].dropna().copy()
    sub["abs_err"] = (sub[col]-sub["obs"]).abs()
    sub = sub.rename(columns={"obs":"obsval"})
    model = ols("abs_err ~ obsval + C(decade, Treatment('D1(1996-2005)'))", data=sub).fit()
    anova = sm.stats.anova_lm(model, typ=2)
    # Extract the p-value of the decade factor
    decade_row = [r for r in anova.index if "decade" in str(r)][0]
    F_dec = anova.loc[decade_row,"F"]; p_dec = anova.loc[decade_row,"PR(>F)"]
    F_obs = anova.loc["obsval","F"]; p_obs = anova.loc["obsval","PR(>F)"]
    sig = "***" if p_dec<0.01 else ("**" if p_dec<0.05 else "ns")
    # Decade coefficients (relative to the D1 baseline)
    coefs = model.params.filter(like="decade")
    print(f"\n  [{nm}预报]")
    print(f"    观测值效应: F={F_obs:.1f} p={p_obs:.2e} (确认活动强弱是误差主因)")
    print(f"    年代效应:   F={F_dec:.1f} p={p_dec:.4e} {sig}")
    for c in coefs.index:
        print(f"      {c}: 系数={coefs[c]:+.4f} (相对D1, 负=误差更低)")
    print(f"    R²={model.rsquared:.4f}")
    results.append(dict(预报=nm, 指标="ANCOVA_年代效应", 检验="F-test",
                        统计量=F_dec, p值=p_dec, 显著=sig))

# ============================================================
# 7. Visualization
# ============================================================
out_dir = os.path.join(BASE, "评估结果")
PAL_DEC = {"D1(1996-2005)":"#1f77b4","D2(2006-2015)":"#2ca02c","D3(2016-2025)":"#d62728"}

# Fig. 8: Annual MAPE / skill score over years + trend line + decade coloring
fig, axes = plt.subplots(2,3, figsize=(18,9))
for j,metric in enumerate(["MAPE","SS"]):
    for i,(col,nm) in enumerate(HORIZONS):
        ax = axes[j,i]
        a = annual[nm]
        for d in DEC_ORDER:
            mask = a.index.isin(DEC_YEARS[d])
            ax.scatter(a.index[mask], a.loc[mask,metric], color=PAL_DEC[d], s=28, label=d, zorder=3)
        # Overall trend line
        z = np.polyfit(a.index, a[metric].fillna(a[metric].mean()), 1)
        ax.plot(a.index, np.polyval(z,a.index), "k--", lw=1.2, alpha=0.6)
        rs,ps = stats.spearmanr(a.index, a[metric])
        tname = "MAPE(%)" if metric=="MAPE" else "技巧评分"
        ax.set_title(f"{nm}预报 年度{tname}\nSpearman r={rs:+.3f} p={ps:.3f}")
        ax.set_xlabel("年份"); ax.set_ylabel(tname)
        if metric=="SS": ax.axhline(0,color="gray",lw=0.8)
        ax.legend(fontsize=8)
plt.suptitle("年度相对误差(MAPE)与技巧评分随年份变化趋势 (虚线=线性趋势)", y=1.01, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图8_年度趋势.png"),dpi=130,bbox_inches="tight"); plt.close()

# Fig. 9: Boxplot of annual metrics by decade (MAPE and skill score)
fig, axes = plt.subplots(2,3, figsize=(18,9))
for j,metric in enumerate(["MAPE","SS"]):
    for i,(col,nm) in enumerate(HORIZONS):
        ax = axes[j,i]; a = annual[nm]
        data = [a.loc[a.index.isin(DEC_YEARS[d]),metric].dropna().values for d in DEC_ORDER]
        bp = ax.boxplot(data, labels=["D1","D2","D3"], patch_artist=True, showmeans=True,
                        meanprops=dict(marker="D",markerfacecolor="white",markeredgecolor="k",markersize=6))
        for patch,d in zip(bp["boxes"],DEC_ORDER):
            patch.set_facecolor(PAL_DEC[d]); patch.set_alpha(0.6)
        # Annotate Kruskal-Wallis p-value
        H,p = stats.kruskal(*[g for g in data if len(g)>=3])
        tname = "MAPE(%)" if metric=="MAPE" else "技巧评分"
        sig = "***" if p<0.01 else ("**" if p<0.05 else "ns")
        ax.set_title(f"{nm}预报 {tname}  (Kruskal-Wallis p={p:.3f} {sig})")
        ax.set_ylabel(tname)
plt.suptitle("年度指标按年代分布 (◇=均值; ns=不显著, *=p<0.05, **=p<0.01)", y=1.01, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图9_年代箱线图.png"),dpi=130,bbox_inches="tight"); plt.close()

# Fig. 10: Stratified RMSE decade comparison by activity level
fig, axes = plt.subplots(1,3, figsize=(18,5.5))
for i,(col,nm) in enumerate(HORIZONS):
    ax = axes[i]
    piv = strat_df["RMSE"].xs(nm, level="预报").unstack("年代").reindex(LEVEL_ORDER)[DEC_ORDER]
    piv.plot(kind="bar", ax=ax, color=[PAL_DEC[d] for d in DEC_ORDER])
    ax.set_title(f"{nm}预报: 各活动水平下三年代 RMSE"); ax.set_ylabel("RMSE (sfu)")
    ax.set_xlabel("活动水平"); ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(fontsize=8)
plt.suptitle("活动水平分层对比: 同一活动区间内三年代 RMSE (剔除活动强弱影响)", y=1.02, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图10_分层RMSE.png"),dpi=130,bbox_inches="tight"); plt.close()

# Fig. 11: Stratified MAPE decade comparison by activity level
fig, axes = plt.subplots(1,3, figsize=(18,5.5))
for i,(col,nm) in enumerate(HORIZONS):
    ax = axes[i]
    piv = strat_df["MAPE"].xs(nm, level="预报").unstack("年代").reindex(LEVEL_ORDER)[DEC_ORDER]
    piv.plot(kind="bar", ax=ax, color=[PAL_DEC[d] for d in DEC_ORDER])
    ax.set_title(f"{nm}预报: 各活动水平下三年代 MAPE"); ax.set_ylabel("MAPE (%)")
    ax.set_xlabel("活动水平"); ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(fontsize=8)
plt.suptitle("活动水平分层对比: 同一活动区间内三年代 MAPE", y=1.02, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图11_分层MAPE.png"),dpi=130,bbox_inches="tight"); plt.close()

# Save result tables
res_df = pd.DataFrame(results)
res_df.to_csv(os.path.join(out_dir,"7_十年趋势显著性检验.csv"), index=False, encoding="utf-8-sig")
raw_df.round(4).to_csv(os.path.join(out_dir,"8_原始十年对比.csv"), encoding="utf-8-sig")
strat_df[["RMSE","MAPE","SS"]].round(4).to_csv(os.path.join(out_dir,"9_分层十年对比.csv"), encoding="utf-8-sig")

print("\n结果已保存至 评估结果 目录: 7_十年趋势显著性检验.csv, 8_原始十年对比.csv, 9_分层十年对比.csv")
print("图表: 图8_年度趋势.png, 图9_年代箱线图.png, 图10_分层RMSE.png, 图11_分层MAPE.png")

# ============================================================
# 8. English charts + CSV data export (appended section; no changes to the code above)
# ============================================================
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# Chinese-to-English mapping table
HORIZON_EN = {"1天": "1-day", "2天": "2-day", "3天": "3-day"}
LEVEL_EN = {"低(<70)": "Low", "中(70-120)": "Medium", "高(>120)": "High"}
LEVEL_EN_ORDER = ["Low", "Medium", "High"]

def _year_to_decade(y):
    if 1996 <= y <= 2005:
        return "D1(1996-2005)"
    elif 2006 <= y <= 2015:
        return "D2(2006-2015)"
    else:
        return "D3(2016-2025)"

# Build annual long-format data (for Fig. 8 and Fig. 9 CSVs)
_annual_long_rows = []
for _col, _nm in HORIZONS:
    _a = annual[_nm]
    for _y in _a.index:
        _annual_long_rows.append(dict(
            year=int(_y),
            forecast_horizon=HORIZON_EN[_nm],
            decade=_year_to_decade(int(_y)),
            MAPE=float(_a.loc[_y, "MAPE"]),
            skill_score=float(_a.loc[_y, "SS"]),
        ))
_annual_long = pd.DataFrame(_annual_long_rows)

# Build English version of stratified data (for Fig. 10 and Fig. 11 CSVs)
_strat_reset = strat_df.reset_index().copy()
_strat_reset["activity_level"] = _strat_reset["水平"].map(LEVEL_EN)
_strat_reset["decade"] = _strat_reset["年代"]
_strat_reset["forecast_horizon"] = _strat_reset["预报"].map(HORIZON_EN)

# ---- Fig. 8: Annual trend (English) + CSV ----
# CSV: year, forecast_horizon, MAPE, skill_score, decade
fig8_csv = _annual_long[["year", "forecast_horizon", "MAPE", "skill_score", "decade"]].copy()
fig8_csv.to_csv(os.path.join(out_dir, "Fig8_annual_trend.csv"), index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(2, 3, figsize=(18, 9))
for j, metric in enumerate(["MAPE", "SS"]):
    for i, (col, nm) in enumerate(HORIZONS):
        ax = axes[j, i]
        a = annual[nm]
        for d in DEC_ORDER:
            mask = a.index.isin(DEC_YEARS[d])
            ax.scatter(a.index[mask], a.loc[mask, metric], color=PAL_DEC[d], s=28, label=d, zorder=3)
        # Overall linear trend line
        z = np.polyfit(a.index, a[metric].fillna(a[metric].mean()), 1)
        ax.plot(a.index, np.polyval(z, a.index), "k--", lw=1.2, alpha=0.6)
        rs, ps = stats.spearmanr(a.index, a[metric])
        tname = "MAPE(%)" if metric == "MAPE" else "Skill score"
        ax.set_title(f"{HORIZON_EN[nm]} forecast: Annual {tname}\nSpearman r={rs:+.3f} p={ps:.3f}")
        ax.set_xlabel("Year")
        ax.set_ylabel(tname)
        if metric == "SS":
            ax.axhline(0, color="gray", lw=0.8)
        ax.legend(fontsize=8)
plt.suptitle("Annual MAPE and skill score trend over years (dashed = linear trend)", y=1.01, fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Fig8_annual_trend.png"), dpi=130, bbox_inches="tight")
plt.close()

# ---- Fig. 9: Decade boxplot (English) + CSV ----
# CSV: year, decade, forecast_horizon, MAPE, skill_score
fig9_csv = _annual_long[["year", "decade", "forecast_horizon", "MAPE", "skill_score"]].copy()
fig9_csv.to_csv(os.path.join(out_dir, "Fig9_decade_boxplot.csv"), index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(2, 3, figsize=(18, 9))
for j, metric in enumerate(["MAPE", "SS"]):
    for i, (col, nm) in enumerate(HORIZONS):
        ax = axes[j, i]
        a = annual[nm]
        data = [a.loc[a.index.isin(DEC_YEARS[d]), metric].dropna().values for d in DEC_ORDER]
        bp = ax.boxplot(data, labels=["D1", "D2", "D3"], patch_artist=True, showmeans=True,
                        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="k", markersize=6))
        for patch, d in zip(bp["boxes"], DEC_ORDER):
            patch.set_facecolor(PAL_DEC[d])
            patch.set_alpha(0.6)
        H, p = stats.kruskal(*[g for g in data if len(g) >= 3])
        tname = "MAPE(%)" if metric == "MAPE" else "Skill score"
        sig = "***" if p < 0.01 else ("**" if p < 0.05 else "ns")
        ax.set_title(f"{HORIZON_EN[nm]} forecast {tname}  (Kruskal-Wallis p={p:.3f} {sig})")
        ax.set_xlabel("Decade")
        ax.set_ylabel(tname)
plt.suptitle("Annual metrics by decade (diamond = mean; ns = not significant, *=p<0.05, **=p<0.01)", y=1.01, fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Fig9_decade_boxplot.png"), dpi=130, bbox_inches="tight")
plt.close()

# ---- Fig. 10: Stratified RMSE (English) + CSV ----
# CSV: activity_level, decade, forecast_horizon, RMSE
fig10_csv = _strat_reset[["activity_level", "decade", "forecast_horizon", "RMSE"]].copy()
fig10_csv.to_csv(os.path.join(out_dir, "Fig10_stratified_rmse.csv"), index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for i, (col, nm) in enumerate(HORIZONS):
    ax = axes[i]
    piv = strat_df["RMSE"].xs(nm, level="预报").unstack("年代").reindex(LEVEL_ORDER)[DEC_ORDER]
    piv.index = [LEVEL_EN[lv] for lv in piv.index]
    piv = piv.reindex(LEVEL_EN_ORDER)
    piv.plot(kind="bar", ax=ax, color=[PAL_DEC[d] for d in DEC_ORDER])
    ax.set_title(f"{HORIZON_EN[nm]} forecast: Three decades by activity level RMSE")
    ax.set_ylabel("RMSE (sfu)")
    ax.set_xlabel("Activity level")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(fontsize=8)
plt.suptitle("Stratified comparison: RMSE of three decades within each activity level (after removing activity strength)", y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Fig10_stratified_rmse.png"), dpi=130, bbox_inches="tight")
plt.close()

# ---- Fig. 11: Stratified MAPE (English) + CSV ----
# CSV: activity_level, decade, forecast_horizon, MAPE
fig11_csv = _strat_reset[["activity_level", "decade", "forecast_horizon", "MAPE"]].copy()
fig11_csv.to_csv(os.path.join(out_dir, "Fig11_stratified_mape.csv"), index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for i, (col, nm) in enumerate(HORIZONS):
    ax = axes[i]
    piv = strat_df["MAPE"].xs(nm, level="预报").unstack("年代").reindex(LEVEL_ORDER)[DEC_ORDER]
    piv.index = [LEVEL_EN[lv] for lv in piv.index]
    piv = piv.reindex(LEVEL_EN_ORDER)
    piv.plot(kind="bar", ax=ax, color=[PAL_DEC[d] for d in DEC_ORDER])
    ax.set_title(f"{HORIZON_EN[nm]} forecast: Three decades by activity level MAPE")
    ax.set_ylabel("MAPE (%)")
    ax.set_xlabel("Activity level")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(fontsize=8)
plt.suptitle("Stratified comparison: MAPE of three decades within each activity level", y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Fig11_stratified_mape.png"), dpi=130, bbox_inches="tight")
plt.close()

print("\n英文版图表与CSV数据已保存: Fig8_annual_trend, Fig9_decade_boxplot, Fig10_stratified_rmse, Fig11_stratified_mape (.png + .csv)")
