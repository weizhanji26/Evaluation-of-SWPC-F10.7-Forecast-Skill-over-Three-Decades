# -*- coding: utf-8 -*-
"""
Special analysis: misclassification statistics for the "unchanged" class
========================================================================
Computes the fraction of samples forecast as "unchanged" whose actual observed change
exceeds a threshold (default 5 sfu)
(i.e., the forecast says no change, but a significant change actually occurred - a missed detection)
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
df["year"] = df["date"].dt.year
df["p1"] = df["obs"].shift(1)
df["p2"] = df["obs"].shift(2)
df["p3"] = df["obs"].shift(3)

HORIZONS = [("f1","p1","1天"),("f2","p2","2天"),("f3","p3","3天")]

def level(v):
    if v<70: return "低(<70)"
    elif v<=120: return "中(70-120)"
    else: return "高(>120)"
df["level"] = df["obs"].map(level)

def decade(y):
    if 1996<=y<=2005: return "D1(1996-2005)"
    elif 2006<=y<=2015: return "D2(2006-2015)"
    else: return "D3(2016-2025)"
df["decade"] = df["year"].map(decade)

# ---- Core statistics function ----
def analyze_flat_misclass(sub, fc_col, pers_col, flat_thr=0, actual_thr=5):
    """
    Compute: fraction of samples with forecast change <= flat_thr (i.e., forecast unchanged)
    but actual observed change > actual_thr
    """
    actual_change = sub["obs"].values - sub[pers_col].values   # Actual change
    fc_change     = sub[fc_col].values - sub[pers_col].values   # Forecast change

    m_valid = ~(np.isnan(actual_change)|np.isnan(fc_change))
    actual_change = actual_change[m_valid]; fc_change = fc_change[m_valid]
    n = len(actual_change)

    # Forecast classified as "unchanged": |forecast change| <= flat_thr
    fc_flat = np.abs(fc_change) <= flat_thr
    n_fc_flat = fc_flat.sum()

    # Actual change exceeds threshold: |actual change| > actual_thr
    actual_big = np.abs(actual_change) > actual_thr

    # Key: forecast unchanged & actual large change (missed significant change)
    misclass = fc_flat & actual_big
    n_mis = misclass.sum()

    # Further split by direction: was the actual change increasing or decreasing?
    actual_up   = misclass & (actual_change > actual_thr)     # Forecast said unchanged, but actually rose by >5
    actual_down = misclass & (actual_change < -actual_thr)    # Forecast said unchanged, but actually fell by >5
    n_up = actual_up.sum(); n_dn = actual_down.sum()

    # Mean actual change when it exceeds 5 (to gauge the magnitude of missed events)
    miss_actual_mean = np.mean(np.abs(actual_change[misclass])) if n_mis>0 else np.nan
    miss_fc_abs_mean  = np.mean(np.abs(fc_change[misclass]))   if n_mis>0 else np.nan

    return dict(
        n_total=n,
        n_fc_flat=n_fc_flat, pct_fc_flat=n_fc_flat/n*100,   # Fraction classified as unchanged by the forecast
        n_mis=n_mis,
        pct_in_all=n_mis/n*100,          # Fraction of missed detections among all samples
        pct_in_flat=n_mis/n_fc_flat*100 if n_fc_flat>0 else np.nan,  # Fraction of missed detections among forecast "unchanged" samples (key metric)
        n_up=n_up, n_dn=n_dn,
        pct_up=n_up/n_mis*100 if n_mis>0 else np.nan,     # Among missed detections, fraction with increasing change
        pct_dn=n_dn/n_mis*100 if n_mis>0 else np.nan,
        miss_actual_mean=miss_actual_mean,
        miss_fc_abs_mean=miss_fc_abs_mean,
        mean_gap=miss_actual_mean - miss_fc_abs_mean if n_mis>0 else np.nan
    )

# ============================================================
# 1. Core metrics: multi-threshold scan
# ============================================================
print("="*82)
print("核心: 预报判定为'不变'(|Δ|≤0) 但 实际变化超过阈值 的样本占比")
print("="*82)
print(f"{'预报':>6}{'实际阈值':>8} {'预报不变占比':>12} {'漏报占全体':>10} {'漏报占不变':>12} "
      f"{'漏报中上升':>12}{'漏报中下降':>12}{'漏报平均实际':>14}{'漏报平均预报':>14}")
for col, pcol, nm in HORIZONS:
    sub = df.dropna(subset=[col, pcol])
    for athr in [3,5,8,10,15,20]:
        r = analyze_flat_misclass(sub, col, pcol, flat_thr=0, actual_thr=athr)
        print(f"{nm:>6}{athr:>7} sfu {r['pct_fc_flat']:>10.2f}% {r['pct_in_all']:>8.2f}% "
              f"{r['pct_in_flat']:>10.2f}% {r['pct_up']:>10.2f}% {r['pct_dn']:>10.2f}% "
              f"{r['miss_actual_mean']:>12.2f}{r['miss_fc_abs_mean']:>12.2f}")
    print("-"*82)

# ============================================================
# 2. Focus: detailed analysis at the 5 sfu threshold
# ============================================================
TARGET_THR = 5
print("\n"+"="*82)
print(f"重点 (实际阈值={TARGET_THR} sfu): 分年代/分活动水平 详细拆解")
print("="*82)
print(f"\n[按年代]  |预报不变|≤0 sfu,  |实际变化|>{TARGET_THR} sfu:")
print(f"{'年代':>18}{'预报':>6}{'预报不变占比':>14}{'漏报占全体':>12}{'漏报占不变':>14}{'漏报中上升':>14}{'漏报平均实际':>16}")
for d in ["D1(1996-2005)","D2(2006-2015)","D3(2016-2025)"]:
    for col, pcol, nm in HORIZONS:
        sub = df[(df["decade"]==d)].dropna(subset=[col, pcol])
        r = analyze_flat_misclass(sub, col, pcol, flat_thr=0, actual_thr=TARGET_THR)
        print(f"{d:>18}{nm:>6}{r['pct_fc_flat']:>12.2f}% {r['pct_in_all']:>10.2f}% "
              f"{r['pct_in_flat']:>12.2f}% {r['pct_up']:>12.2f}% {r['miss_actual_mean']:>14.2f}")
    print("-"*82)

print(f"\n[按活动水平]  |预报不变|≤0 sfu,  |实际变化|>{TARGET_THR} sfu:")
print(f"{'活动水平':>14}{'预报':>6}{'预报不变占比':>14}{'漏报占全体':>12}{'漏报占不变':>14}{'漏报中上升':>14}{'漏报平均实际':>16}")
for lv in ["低(<70)","中(70-120)","高(>120)"]:
    for col, pcol, nm in HORIZONS:
        sub = df[(df["level"]==lv)].dropna(subset=[col, pcol])
        r = analyze_flat_misclass(sub, col, pcol, flat_thr=0, actual_thr=TARGET_THR)
        print(f"{lv:>14}{nm:>6}{r['pct_fc_flat']:>12.2f}% {r['pct_in_all']:>10.2f}% "
              f"{r['pct_in_flat']:>12.2f}% {r['pct_up']:>12.2f}% {r['miss_actual_mean']:>14.2f}")
    print("-"*82)

# ============================================================
# 3. Reverse view: missed-detection rate when "unchanged" is defined more strictly (e.g., <=3 sfu)
#    (usually a forecast within a range counts as unchanged, not strictly zero)
# ============================================================
print("\n"+"="*82)
print(f"严格'不变'定义: |预报变化| ≤ 3 sfu 算预报不变, 实际>={TARGET_THR}算变化")
print("="*82)
print(f"{'预报':>6}{'预报阈值':>8}{'预报不变占比':>14}{'漏报占全体':>12}{'漏报占不变':>14}")
for col, pcol, nm in HORIZONS:
    sub = df.dropna(subset=[col, pcol])
    for fthr in [0,3,5,8]:
        actual_change = sub["obs"].values - sub[pcol].values
        fc_change     = sub[col].values - sub[pcol].values
        m_valid = ~(np.isnan(actual_change)|np.isnan(fc_change))
        ac, fc = actual_change[m_valid], fc_change[m_valid]
        n=len(ac)
        fc_flat = np.abs(fc) <= fthr
        n_flat=fc_flat.sum()
        actual_big = np.abs(ac) > TARGET_THR
        n_mis=(fc_flat & actual_big).sum()
        print(f"{nm:>6}{fthr:>7} sfu {n_flat/n*100:>12.2f}% {n_mis/n*100:>10.2f}% "
              f"{(n_mis/n_flat*100 if n_flat>0 else 0):>12.2f}%")
    print("-"*82)

# ============================================================
# 4. Visualization
# ============================================================
out_dir = os.path.join(BASE, "专项评估结果")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Left: missed-detection rate (relative to forecast unchanged) versus actual threshold
thrs = np.arange(1, 21, 1)
for col, pcol, nm in HORIZONS:
    sub = df.dropna(subset=[col, pcol])
    pct_in_all_l = []; pct_in_flat_l = []
    for t in thrs:
        r = analyze_flat_misclass(sub, col, pcol, flat_thr=0, actual_thr=t)
        pct_in_all_l.append(r["pct_in_all"])
        pct_in_flat_l.append(r["pct_in_flat"])
    axes[0].plot(thrs, pct_in_flat_l, marker="o", ms=3, lw=1.5, label=f"{nm}预报")
axes[0].axvline(TARGET_THR, color="red", ls="--", lw=1, label=f"{TARGET_THR} sfu (参考)")
axes[0].set_xlabel("实际变化阈值 (sfu)")
axes[0].set_ylabel("漏报占预报'不变'的比例 (%)")
axes[0].set_title("预报判定为不变时,实际超过阈值的漏报占比")
axes[0].legend()

# Right: heatmap of missed-detection rates by decade and activity level at 5 sfu
# Build heatmap data
heat_rows = []
for d in ["D1(1996-2005)","D2(2006-2015)","D3(2016-2025)"]:
    for lv in ["低(<70)","中(70-120)","高(>120)"]:
        row = dict(年代=d, 水平=lv)
        for col, pcol, nm in HORIZONS:
            sub = df[(df["decade"]==d)&(df["level"]==lv)].dropna(subset=[col, pcol])
            if len(sub)==0:
                row[nm] = np.nan; continue
            r = analyze_flat_misclass(sub, col, pcol, flat_thr=0, actual_thr=TARGET_THR)
            row[nm] = r["pct_in_flat"]
        heat_rows.append(row)
ht = pd.DataFrame(heat_rows)
# Draw three subplots: one heatmap per forecast lead time
fig2, axes2 = plt.subplots(1, 3, figsize=(17, 5.5))
for ax, nm in zip(axes2, ["1天","2天","3天"]):
    piv = ht.pivot(index="年代", columns="水平", values=nm).reindex(
        index=["D1(1996-2005)","D2(2006-2015)","D3(2016-2025)"],
        columns=["低(<70)","中(70-120)","高(>120)"])
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax,
                cbar_kws={"label":"漏报占预报不变(%)"})
    ax.set_title(f"{nm}预报: 预报不变->实际>{TARGET_THR} sfu 占比")
plt.suptitle(f"漏报率 (预报判定不变, 实际变化超过{TARGET_THR}sfu) 按年代×活动水平分布", y=1.02, fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(out_dir,"图16_不变类漏报热力图.png"),dpi=130,bbox_inches="tight"); plt.close()

# Draw the left-hand figure
fig.tight_layout(); fig.savefig(os.path.join(out_dir,"图16_1_不变类漏报随阈值.png"),dpi=130,bbox_inches="tight"); plt.close(fig)

print(f"\n图表已保存: 图16_不变类漏报热力图.png, 图16_1_不变类漏报随阈值.png")

# ============================================================
# 5. English-labeled figures + CSV data export
# ============================================================
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# Translation maps
_level_map = {"低(<70)": "Low(<70)", "中(70-120)": "Medium(70-120)", "高(>120)": "High(>120)"}
_horizon_map = {"1天": "1-day", "2天": "2-day", "3天": "3-day"}

# ---- Figure 1: steady miss heatmap (English) + CSV ----
ht_en = ht.copy()
ht_en["decade_en"] = ht_en["年代"].values
ht_en["level_en"] = ht_en["水平"].map(_level_map)

# Long-format CSV: decade, activity_level, forecast_horizon, miss_rate_pct
_csv_rows = []
for _, _row in ht_en.iterrows():
    for _cn, _en in _horizon_map.items():
        _csv_rows.append({
            "decade": _row["decade_en"],
            "activity_level": _row["level_en"],
            "forecast_horizon": _en,
            "miss_rate_pct": _row[_cn],
        })
_csv_df = pd.DataFrame(_csv_rows)
_csv_df.to_csv(os.path.join(out_dir, "Fig16_steady_miss_heatmap.csv"), index=False)

# English heatmap figure
fig2_en, axes2_en = plt.subplots(1, 3, figsize=(17, 5.5))
for _ax, _cn in zip(axes2_en, ["1天", "2天", "3天"]):
    _piv = ht_en.pivot(index="decade_en", columns="level_en", values=_cn).reindex(
        index=["D1(1996-2005)", "D2(2006-2015)", "D3(2016-2025)"],
        columns=["Low(<70)", "Medium(70-120)", "High(>120)"])
    sns.heatmap(_piv, annot=True, fmt=".1f", cmap="YlOrRd", ax=_ax,
                cbar_kws={"label": "Miss rate among steady forecasts (%)"})
    _ax.set_title(f"{_horizon_map[_cn]} forecast: steady forecast -> actual > {TARGET_THR} sfu proportion")
    _ax.set_xlabel("Activity level")
    _ax.set_ylabel("Decade")
plt.suptitle(f"Miss rate (forecast classified as steady, actual change exceeds {TARGET_THR} sfu) by decade x activity level",
             y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Fig16_steady_miss_heatmap.png"), dpi=130, bbox_inches="tight")
plt.close()

# ---- Figure 2: steady miss vs threshold (English) + CSV ----
thrs = np.arange(1, 21, 1)
_csv2_rows = []
_pct_by_horizon = {}
for _col, _pcol, _nm in HORIZONS:
    _sub = df.dropna(subset=[_col, _pcol])
    _pct_l = []
    for _t in thrs:
        _r = analyze_flat_misclass(_sub, _col, _pcol, flat_thr=0, actual_thr=_t)
        _pct_l.append(_r["pct_in_flat"])
        _csv2_rows.append({
            "threshold": int(_t),
            "forecast_horizon": _horizon_map[_nm],
            "miss_rate_pct": _r["pct_in_flat"],
        })
    _pct_by_horizon[_nm] = _pct_l

_csv2_df = pd.DataFrame(_csv2_rows)
_csv2_df.to_csv(os.path.join(out_dir, "Fig16a_steady_miss_vs_threshold.csv"), index=False)

fig_en, ax_en = plt.subplots(figsize=(10, 6))
for _col, _pcol, _nm in HORIZONS:
    ax_en.plot(thrs, _pct_by_horizon[_nm], marker="o", ms=3, lw=1.5,
               label=f"{_horizon_map[_nm]} forecast")
ax_en.axvline(TARGET_THR, color="red", ls="--", lw=1, label=f"{TARGET_THR} sfu (reference)")
ax_en.set_xlabel("Actual change threshold (sfu)")
ax_en.set_ylabel("Miss rate among steady forecasts (%)")
ax_en.set_title("Miss rate when forecast classified as steady, actual change exceeds threshold")
ax_en.legend()
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Fig16a_steady_miss_vs_threshold.png"), dpi=130, bbox_inches="tight")
plt.close()

print(f"\nEnglish figures and CSV data saved: Fig16_steady_miss_heatmap.png/csv, Fig16a_steady_miss_vs_threshold.png/csv")
