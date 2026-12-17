import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).parent
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(exist_ok=True)

CASES = ["陆家嘴", "同济大学", "五角场", "人民广场"]
CODE = {"陆家嘴": "LJZ", "同济大学": "TJ", "五角场": "WJC", "人民广场": "RMGC"}
NW_LAGS = 3  # floor(4*(T/100)^(2/9)) with T=31

out = {}

# ---------- data ----------
raw = pd.read_excel(ROOT / "data" / "Mobile phone signaling data-August 2022.xlsx")
df = raw.rename(columns={"StationNam": "station", "SUM_dayall1": "y"}).copy()
df["station"] = df["station"].astype(str).str.strip()
df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
df["weekend"] = (df["date"].dt.day_of_week >= 5).astype(int)
df["week"] = (df["date"].dt.day - 1) // 7 + 1  # Aug 1, 2022 is a Monday
df["full_week"] = df["week"] <= 4

out["n_obs"] = len(df)
out["n_station"] = df["station"].nunique()
out["n_date"] = df["date"].nunique()
out["n_weekend_days"] = int(df.drop_duplicates("date")["weekend"].sum())
out["dup_station_date"] = int(df.duplicated(["station", "date"]).sum())
out["y_missing"] = int(df["y"].isna().sum())
out["y_nonpos"] = int((df["y"] <= 0).sum())
out["y_desc"] = df["y"].describe().round(1).to_dict()

# anomaly checks
wide = df.pivot(index="date", columns="station", values="y")
out["constant_stations"] = int((wide.std() == 0).sum())
out["duplicate_series_pairs"] = int(wide.T.duplicated().sum())
out["freq_varies_within_station"] = int((df.groupby("station")["FREQUENCY"].nunique() > 1).sum())

daily = df.groupby(["date", "weekend", "week"], as_index=False)["y"].mean()
daily["dev"] = daily["y"] / daily.groupby("weekend")["y"].transform("mean") - 1
out["daily_mean_dev_range"] = [round(daily["dev"].min() * 100, 2), round(daily["dev"].max() * 100, 2)]
out["daily_extreme"] = daily.loc[daily["dev"].abs().idxmax(), ["date", "dev"]].astype(str).to_dict()

# ---------- station summary ----------
g = df.groupby(["station", "weekend"])["y"].mean().unstack()
summ = pd.DataFrame({"wd": g[0], "we": g[1]})
summ["delta"] = summ["we"] - summ["wd"]
summ["R"] = 100 * summ["delta"] / summ["wd"]
summ["days"] = df.groupby("station")["date"].nunique()
low_cut = summ["wd"].quantile(0.10)
summ["low_base"] = summ["wd"] < low_cut
out["low_base_cut"] = round(low_cut, 0)

# weekly R and sign consistency
wk = df[df["full_week"]].groupby(["station", "week", "weekend"])["y"].mean().unstack()
wk["R"] = 100 * (wk[1] - wk[0]) / wk[0]
wkR = wk["R"].unstack()
summ = summ.join(wkR.add_prefix("R_w"))
summ["same_sign_weeks"] = (np.sign(wkR).eq(np.sign(summ["R"]), axis=0)).sum(axis=1)
summ["rank_R"] = summ["R"].rank(ascending=False).astype(int)
summ["rank_delta"] = summ["delta"].rank(ascending=False).astype(int)
summ.to_csv(RES / "station_summary.csv", encoding="utf-8-sig")

out["n_up"] = int((summ["delta"] > 0).sum())
out["n_down"] = int((summ["delta"] < 0).sum())
out["mean_delta"] = summ["delta"].mean()
out["mean_R"] = summ["R"].mean()
out["median_R"] = summ["R"].median()
out["R_q"] = summ["R"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_dict()
out["mean_wd"] = summ["wd"].mean()
out["mean_we"] = summ["we"].mean()

# ---------- model 1: station FE (and week FE) ----------
m1 = smf.ols("y ~ weekend + C(station)", df).fit(cov_type="cluster", cov_kwds={"groups": df["date"].dt.day})
m2 = smf.ols("y ~ weekend + C(station) + C(week)", df).fit(cov_type="cluster", cov_kwds={"groups": df["date"].dt.day})


def coef(m, name="weekend"):
    lo, hi = m.conf_int().loc[name]
    return {"b": m.params[name], "se": m.bse[name], "lo": lo, "hi": hi, "p": m.pvalues[name]}


out["fe_station"] = coef(m1)
out["fe_station_week"] = coef(m2)

# daily mean series with Newey-West
d1 = smf.ols("y ~ weekend", daily).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS}, use_t=True)
d2 = smf.ols("y ~ weekend + C(week)", daily).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS}, use_t=True)
out["nw_daily"] = coef(d1)
out["nw_daily_week"] = coef(d2)
out["nw_daily_ols_se"] = smf.ols("y ~ weekend", daily).fit().bse["weekend"]
out["check_beta_equals_mean_delta"] = abs(m1.params["weekend"] - out["mean_delta"]) < 1e-6
out["ratio_of_means_pct"] = 100 * (out["mean_we"] / out["mean_wd"] - 1)

# robustness: drop one station of each pair with identical daily series
dup_pairs = wide.T[wide.T.duplicated(keep=False)].groupby(list(wide.index)).apply(lambda x: list(x.index)).tolist()
out["dup_pairs"] = dup_pairs
drop = [p[1] for p in dup_pairs]
dd = df[~df["station"].isin(drop)]
m3 = smf.ols("y ~ weekend + C(station)", dd).fit(cov_type="cluster", cov_kwds={"groups": dd["date"].dt.day})
out["fe_drop_dups"] = coef(m3)
out["n_station_drop_dups"] = dd["station"].nunique()

# robustness: log outcome
df["ly"] = np.log(df["y"])
ml = smf.ols("ly ~ weekend + C(station) + C(week)", df).fit(cov_type="cluster", cov_kwds={"groups": df["date"].dt.day})
out["fe_log"] = coef(ml)
out["fe_log_pct"] = 100 * (np.exp(ml.params["weekend"]) - 1)

# ---------- rankings ----------
cols = ["wd", "we", "delta", "R", "rank_delta", "same_sign_weeks", "low_base"]
top_up = summ.sort_values("R", ascending=False).head(10)[cols]
top_dn = summ.sort_values("R").head(10)[cols]
top_up.to_csv(RES / "top10_up.csv", encoding="utf-8-sig")
top_dn.to_csv(RES / "top10_down.csv", encoding="utf-8-sig")
up_d = set(summ.sort_values("delta", ascending=False).head(10).index)
dn_d = set(summ.sort_values("delta").head(10).index)
out["overlap_up"] = sorted(set(top_up.index) & up_d)
out["overlap_down"] = sorted(set(top_dn.index) & dn_d)
out["top_delta_up"] = summ.sort_values("delta", ascending=False).head(10)[["delta", "R", "rank_R"]].round(1).reset_index().values.tolist()
out["top_delta_down"] = summ.sort_values("delta").head(10)[["delta", "R", "rank_R"]].round(1).reset_index().values.tolist()
out["low_base_in_top_up"] = int(top_up["low_base"].sum())
out["low_base_in_top_down"] = int(top_dn["low_base"].sum())
out["spearman_R_delta"] = summ[["R", "delta"]].corr(method="spearman").iloc[0, 1]

# leave-one-week-out
lowo = {}
for w in range(1, 5):
    sub = df[df["week"] != w]
    gg = sub.groupby(["station", "weekend"])["y"].mean().unstack()
    r = 100 * (gg[1] - gg[0]) / gg[0]
    lowo[w] = {
        "top1_up": r.idxmax(), "top1_down": r.idxmin(),
        "overlap_up": len(set(r.nlargest(10).index) & set(top_up.index)),
        "overlap_down": len(set(r.nsmallest(10).index) & set(top_dn.index)),
    }
out["leave_one_week_out"] = lowo

# ---------- four case stations ----------
c4 = df[df["station"].isin(CASES)].copy()
c4["s"] = c4["station"].map(CODE)
for k in ["TJ", "WJC", "RMGC"]:
    c4[f"we_{k}"] = c4["weekend"] * (c4["s"] == k)
m4 = smf.ols("y ~ weekend + we_TJ + we_WJC + we_RMGC + C(s) + C(week)", c4).fit(
    cov_type="cluster", cov_kwds={"groups": c4["date"].dt.day})
out["case_model"] = {k: coef(m4, k) for k in ["weekend", "we_TJ", "we_WJC", "we_RMGC"]}
out["case_model_n"] = int(m4.nobs)

cw = c4.pivot(index="date", columns="s", values="y")
cdaily = daily.set_index("date")[["weekend", "week"]].join(cw)
case_nw = {}
for k in ["TJ", "WJC", "RMGC"]:
    cdaily["diff"] = cdaily[k] - cdaily["LJZ"]
    r = smf.ols("diff ~ weekend + C(week)", cdaily.reset_index()).fit(
        cov_type="HAC", cov_kwds={"maxlags": NW_LAGS}, use_t=True)
    r0 = smf.ols("diff ~ weekend", cdaily.reset_index()).fit(
        cov_type="HAC", cov_kwds={"maxlags": NW_LAGS}, use_t=True)
    case_nw[k] = {"weekFE": coef(r), "noFE": coef(r0)}
out["case_nw_diff"] = case_nw

case_tab = summ.loc[CASES, ["wd", "we", "delta", "R", "rank_R", "same_sign_weeks"]]
case_tab.to_csv(RES / "case_summary.csv", encoding="utf-8-sig")
out["case_summary"] = case_tab.round(2).reset_index().values.tolist()

# weekly diffs for case stations and WJC-LJZ
wk_case = (c4[c4["full_week"]].groupby(["station", "week", "weekend"])["y"].mean().unstack())
wk_case["d"] = wk_case[1] - wk_case[0]
wk_case["R"] = 100 * wk_case["d"] / wk_case[0]
wkd = wk_case["d"].unstack()
wkr = wk_case["R"].unstack()
wkd.to_csv(RES / "case_weekly_delta.csv", encoding="utf-8-sig")
wkr.to_csv(RES / "case_weekly_R.csv", encoding="utf-8-sig")
out["case_weekly_delta"] = wkd.round(0).reset_index().values.tolist()
out["case_weekly_R"] = wkr.round(2).reset_index().values.tolist()
diff_wl = wkd.loc["五角场"] - wkd.loc["陆家嘴"]
out["wjc_minus_ljz_weekly"] = diff_wl.round(0).to_dict()
out["wjc_minus_ljz_same_sign"] = int((np.sign(diff_wl) == np.sign(summ.loc["五角场", "delta"] - summ.loc["陆家嘴", "delta"])).sum())
out["wjc_minus_ljz_simple"] = summ.loc["五角场", "delta"] - summ.loc["陆家嘴", "delta"]
wk_all = df[df["full_week"]].groupby(["week", "weekend"])["y"].mean().unstack()
out["all_weekly_delta"] = (wk_all[1] - wk_all[0]).round(0).to_dict()
out["all_weekly_R"] = (100 * (wk_all[1] - wk_all[0]) / wk_all[0]).round(2).to_dict()

# ---------- figures ----------
we_dates = daily.loc[daily["weekend"] == 1, "date"]


def shade(ax):
    for d in we_dates:
        ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color="0.9", lw=0)


fig, ax = plt.subplots(figsize=(7, 3.2))
shade(ax)
ax.plot(daily["date"], daily["y"] / 1e4, marker="o", ms=3, color="C0")
ax.set_ylabel("站点等权均值（万，原始单位）")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d"))
ax.set_title("全样本341站日均人流指标（灰底为周末）", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "fig1_daily_mean.pdf")
fig.savefig(FIG / "fig1_daily_mean.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3.4))
shade(ax)
for s in CASES:
    ser = wide[s]
    ax.plot(ser.index, 100 * ser / summ.loc[s, "wd"], marker="o", ms=3, label=s)
ax.axhline(100, color="0.5", lw=0.8, ls="--")
ax.set_ylabel("指数（本站工作日日均=100）")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d"))
ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig2_case_index.pdf")
fig.savefig(FIG / "fig2_case_index.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.6))
for ax, t, color, title in [(axes[0], top_up, "C3", "升幅前10"), (axes[1], top_dn, "C0", "降幅前10")]:
    tt = t.iloc[::-1]
    ax.barh(tt.index, tt["R"], color=color)
    ax.set_xlabel("相对变化率 R（%）")
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="y", labelsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig3_rank.pdf")
fig.savefig(FIG / "fig3_rank.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4))
ax = axes[0]
for i, s in enumerate(CASES):
    ax.scatter(np.full(4, i) + np.linspace(-0.12, 0.12, 4), wkr.loc[s], s=18, color="0.4", zorder=3)
    ax.scatter(i, summ.loc[s, "R"], marker="_", s=400, color="C3", zorder=4)
ax.axhline(0, color="0.5", lw=0.8)
ax.set_xticks(range(4), CASES)
ax.set_ylabel("周末相对工作日变化（%）")
ax.set_title("四站：逐周（灰点）与全月（红线）", fontsize=10)
ax = axes[1]
ax.bar(range(1, 5), diff_wl.values / 1e3, color="C2")
ax.axhline(out["wjc_minus_ljz_simple"] / 1e3, color="C3", ls="--", lw=1, label="全月差值")
ax.axhline(0, color="0.5", lw=0.8)
ax.set_xticks(range(1, 5), [f"第{w}周" for w in range(1, 5)])
ax.set_ylabel("五角场Δ − 陆家嘴Δ（千）")
ax.set_title("五角场与陆家嘴周末变化量之差", fontsize=10)
ax.set_ylim(0, diff_wl.max() / 1e3 * 1.15)
ax.legend(fontsize=8, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "fig4_case_weekly.pdf")
fig.savefig(FIG / "fig4_case_weekly.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.scatter(summ["delta"] / 1e3, summ["R"], s=8, color="0.6")
for s in list(top_up.index[:3]) + list(top_dn.index[:3]) + CASES:
    ax.annotate(s, (summ.loc[s, "delta"] / 1e3, summ.loc[s, "R"]), fontsize=7)
ax.axhline(0, color="0.5", lw=0.8)
ax.axvline(0, color="0.5", lw=0.8)
ax.set_xlabel("绝对变化量 Δ（千，原始单位）")
ax.set_ylabel("相对变化率 R（%）")
fig.tight_layout()
fig.savefig(FIG / "fig5_R_vs_delta.pdf")
fig.savefig(FIG / "fig5_R_vs_delta.png", dpi=150)
plt.close(fig)

with open(RES / "results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(out, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print("\nTOP UP\n", top_up.round(1).to_string())
print("\nTOP DOWN\n", top_dn.round(1).to_string())
print("\nCASE\n", case_tab.round(2).to_string())
print("\nweekly R all stations up/down share")
print((wkR > 0).mean().round(3).to_string())
