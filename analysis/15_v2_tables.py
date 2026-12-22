"""Version 2 of the letter: every number, on the 58 markets with a 30-day uncertainty measure.

    python3 -I analysis/15_v2_tables.py

Sample: test sample (59) plus markets promoted by documentation (3), kept if the 30-day uncertainty
measure exists at the 60-day forecast date (58). r realised yield, s current 7-day yield, y fixed yield,
V = SD of daily changes in the 7-day yield over the 30 days ending at the forecast date.
Writes output/tables/v2_*.csv and output/figures/Figure_1_v2.{png,pdf}.
"""
from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tables"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


sd = load("sd", "14_state_dependence_checks.py")
est, ch, reg, z = sd.est, sd.ch, sd.reg, sd.z
CL = ["underlying_asset", "expiry_date"]
bp = 1e4


def panel(md, h, col="I_chain"):
    pr = pd.read_csv(ROOT / "data" / "promotion_check.csv")
    pr = pr[pr.decision == "promote"][["chain_id", "market"]].assign(promoted=True)
    p = ch.build(md, h, col).merge(pr, on=["chain_id", "market"], how="left")
    p["promoted"] = p.promoted.fillna(False).astype(bool)
    p = p[~p.flag_price & ((p["sample"] == "main") | p.promoted)]
    m = md.rename(columns={col: "I_chain"}) if col != "I_chain" else md
    if col != "I_chain":
        m = md.drop(columns=["I_chain"]).rename(columns={col: "I_chain"})
    return sd.uncertainty(m, p)


def wild_coef(d, yv, cols, k, cluster):
    """Wild cluster bootstrap p for coefficient k = 0, null imposed."""
    d = d.dropna(subset=[yv] + cols)
    X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
    Xr = np.delete(X, k, axis=1)
    br = np.linalg.lstsq(Xr, d[yv].values, rcond=None)[0]
    b_null = np.insert(br, k, 0.0)
    R = np.zeros((1, X.shape[1])); R[0, k] = 1
    return est.wild_p(d[yv].values, X, d[cluster].values, R, np.array([0.0]), b_null)


def inter(d, vcol, s="s", extra=(), cl=CL, boot=False, tag=""):
    d = d.dropna(subset=[vcol, "r", s, "y"] + list(extra)).copy()
    d["v"] = z(d[vcol]); d["yv"], d["sv"] = d.y * d.v, d[s] * d.v
    cols = [s, "y", "v", "yv", "sv"] + list(extra)
    b, se, p, V, n, G = reg(d, "r", cols, cl)
    u = d.r.values - np.column_stack([np.ones(n)] + [d[c].values for c in cols]) @ b
    res = {"spec": tag or vcol, "n": n, "clusters": G, "const_bp": b[0] * bp, "b_s": b[1], "se_s": se[1], "b_y": b[2], "se_y": se[2],
           "b_v_bp": b[3] * bp, "se_v_bp": se[3] * bp, "b4": b[4], "se_b4": se[4], "p_b4": p[4], "b5": b[5], "se_b5": se[5], "p_b5": p[5],
           "r2": 1 - u @ u / ((d.r - d.r.mean()) ** 2).sum()}
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        w = np.zeros(len(b)); w[2], w[4] = 1, d.v.quantile(q)
        res[f"slope_q{int(q*100)}"], res[f"se_q{int(q*100)}"] = w @ b, float(np.sqrt(w @ V @ w))
    if boot:
        res["p_b4_wild_asset"] = wild_coef(d, "r", cols, 4, "underlying_asset")
        res["p_b4_wild_date"] = wild_coef(d, "r", cols, 4, "expiry_date")
    return res, (b, V, d)


def acc(d, cols):
    rows = []
    for name, f in cols.items():
        e = (d.r - f) * bp
        row = {"forecast": name, "n": len(d), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "mean_error": e.mean()}
        if name != "No change":
            e0 = (d.r - d.s) * bp
            for loss, g in (("abs", np.abs), ("sq", np.square)):
                x = d.assign(dl=(g(e0) - g(e)).values)
                b, se, p, *_ = reg(x, "dl", [])
                row[f"gain_{loss}"], row[f"se_{loss}"], row[f"p_{loss}"] = b[0], se[0], p[0]
            row["share_closer"] = float((e.abs() < e0.abs()).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def show(title, df):
    print(f"\n=== {title}\n{df.to_string(index=False) if isinstance(df, pd.DataFrame) else df}")


def main() -> None:
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    md = ch.market_days()
    P = {h: panel(md, h) for h in (60, 30, 90, 120)}
    all62 = P[60].copy()
    keep = all62.dropna(subset=["V30"])[["chain_id", "market"]]
    d = all62.merge(keep, on=["chain_id", "market"]).copy()
    for h in (30, 90, 120):
        P[h] = P[h].merge(keep, on=["chain_id", "market"])
    d["lV30"], d["rankV30"] = np.log(d.V30), d.V30.rank(pct=True)
    d["staked"] = (d.asset_class == "staked").astype(float)
    d["ltvl"] = np.log(d.tvl_obs); d["eth"] = (d.chain_id == 1).astype(float)
    d["exp"] = pd.to_datetime(d.expiry).dt.tz_localize(None)

    # ---------- sample
    dropped = all62[all62.V30.isna()][["name", "expiry_date", "hist_days", "sample", "promoted", "y", "s", "r", "V14"]]
    print(f"=== Sample: {len(all62)} markets at 60 days, {len(d)} with the 30-day measure")
    print("dropped (under 30 days of history):\n", dropped.to_string(index=False))
    print("tokens", d["name"].nunique(), "| asset addresses", d.underlying_asset.nunique(), "| expiry dates", d.expiry_date.nunique(),
          "| first/last expiry", d.exp.min().date(), d.exp.max().date(), "| chains", d.chain_id.value_counts().to_dict(),
          "| class", d.asset_class.value_counts().to_dict(), "| promoted in sample", d[d.promoted]["name"].tolist(),
          "| token names", sorted(d["name"].unique()))
    desc = pd.DataFrame({"Fixed yield y (%)": d.y * 100, "Realised yield r (%)": d.r * 100, "Current yield s (%)": d.s * 100,
                         "Spread y-s (pp)": (d.y - d.s) * 100, "Change r-s (pp)": (d.r - d.s) * 100, "Premium y-r (bp)": d.gap,
                         "Uncertainty V (bp)": d.V30 * bp, "Pool size (USD m)": d.tvl_obs / 1e6}).describe(percentiles=[.1, .25, .5, .75, .9]).T
    desc.to_csv(OUT / "v2_descriptives.csv"); show("Table 1B descriptives, 60 days", desc.reset_index())
    print("Spearman V30 with |r-s|:", stats.spearmanr(d.V30, (d.r - d.s).abs()), "| with |y-s|:", stats.spearmanr(d.V30, (d.y - d.s).abs())[0])

    # ---------- baseline (version 1 on the 58)
    base = []
    for h in (60, 30, 90, 120):
        p = P[h] if h != 60 else d
        a, g = est.h1(p, f"{h} days", boot=(h == 60)), est.h2(p, f"{h} days")
        u = ch.unrestricted(p)
        base.append({"horizon": h, **{k: v for k, v in a.items() if k != "sample"}, **{f"prem_{k}": v for k, v in g.items() if k not in ("sample", "n")}, **u})
    for lab, p in (("lending and savings", d[d.asset_class == "stable"]), ("staking", d[d.asset_class == "staked"]),
                   ("pool < 1m", d[d.tvl_obs < 1e6]), ("pool >= 1m", d[d.tvl_obs >= 1e6])):
        a, g = est.h1(p, lab), est.h2(p, lab)
        base.append({"horizon": f"60 {lab}", **{k: v for k, v in a.items() if k != "sample"}, **{f"prem_{k}": v for k, v in g.items() if k not in ("sample", "n")}, **ch.unrestricted(p)})
    base = pd.DataFrame(base); base.to_csv(OUT / "v2_baseline.csv", index=False)
    show("Baseline: premium and spread regression", base[["horizon", "n", "assets", "dates", "prem_mean_gap_bp", "prem_se_bp", "prem_p", "prem_median_gap_bp",
                                                           "prem_share_positive", "alpha_bp", "beta", "se_beta", "p_beta_eq_0", "p_beta_eq_1", "p_joint", "r2"]])
    show("Baseline wild bootstrap joint p, 60 days", base[base.horizon == 60][["p_joint_wild_date", "p_joint_wild_asset"]])
    show("Unrestricted r = a + b y + c s", base[["horizon", "n", "u_b_fixed", "u_se_b", "u_p_b0", "u_c_current", "u_se_c", "u_p_c0", "u_sum", "u_p_sum1"]])
    fc = {"No change": d.s, "Fixed yield": d.y, "Simple average": (d.s + d.y) / 2, "30-day trailing yield": d.s30}
    A = acc(d, fc); A.to_csv(OUT / "v2_forecast_average.csv", index=False); show("Baseline forecast accuracy, 60 days, all 58", A)
    for h in (30, 90, 120):
        p = P[h]; show(f"forecast accuracy {h} days", acc(p, {"No change": p.s, "Fixed yield": p.y, "Simple average": (p.s + p.y) / 2}))

    # ---------- primary: state dependence
    rows = []
    r0, _ = inter(d, "V30", boot=True, tag="(2) V30 levels, primary"); rows.append(r0)
    b, se, p, V, n, G = reg(d, "r", ["s", "y"])
    print(f"\n(1) no interaction: s {b[1]:.3f} ({se[1]:.3f}) y {b[2]:.3f} ({se[2]:.3f}, p={p[2]:.3f}) const {b[0]*bp:.0f} bp n={n} G={G}",
          "R2", 1 - ((d.r - np.column_stack([np.ones(n), d.s, d.y]) @ b) ** 2).sum() / ((d.r - d.r.mean()) ** 2).sum())
    for v, t in (("lV30", "(3) log V30"), ("rankV30", "(4) rank V30"), ("V14", "(5) V14"), ("V60", "(6) V60"), ("Vmad30", "mean abs change 30"),
                 ("Vdaily30", "SD daily yield 30"), ("shock7", "abs 7-day shock")):
        rows.append(inter(d, v, boot=v in ("lV30", "V14"), tag=t)[0])
    rows.append(inter(all62, "V14", boot=True, tag="V14, all 62 markets")[0])
    x = all62.copy(); x["lV14"] = np.log(x.V14); rows.append(inter(x, "lV14", tag="log V14, all 62 markets")[0])
    x = d.copy(); x["lV14"] = np.log(x.V14); rows.append(inter(x, "lV14", tag="log V14, 58")[0])
    rows.append(inter(all62[all62["name"] != "stTAO"], "V14", tag="V14, 61 (62 less stTAO)")[0])
    M2 = pd.DataFrame(rows); M2.to_csv(OUT / "v2_model2.csv", index=False); show("Model 2: interaction", M2)

    # tercile dummies instead of a linear interaction
    d["ter"] = pd.qcut(d.V30, 3, labels=["low", "medium", "high"])
    for t in ("low", "medium", "high"):
        g = d[d.ter == t]; b, se, p, V, n, G = reg(g, "r", ["s", "y"])
        print(f"   tercile {t}: n={n} G={G} V range {g.V30.min()*bp:.1f}-{g.V30.max()*bp:.1f} bp; slope on y {b[2]:.3f} ({se[2]:.3f}), on s {b[1]:.3f} ({se[1]:.3f}); spread beta",
              round(est.h1(g, t)["beta"], 3), "(", round(est.h1(g, t)["se_beta"], 3), ")")
    x = d.copy(); x["hi"] = (x.ter == "high").astype(float); x["yhi"], x["shi"] = x.y * x.hi, x.s * x.hi
    b, se, p, *_ = reg(x, "r", ["s", "y", "hi", "yhi", "shi"])
    print(f"   top tercile dummy: y {b[2]:.3f} ({se[2]:.3f}); y x high {b[4]:.3f} ({se[4]:.3f}, p={p[4]:.4f}); s x high {b[5]:.3f} ({se[5]:.3f})")

    # ---------- robustness of the interaction
    R = []
    R.append(inter(d, "V30", cl=["name", "expiry_date"], tag="cluster token name x date")[0])
    R.append(inter(d, "V30", cl=["underlying_asset"], tag="cluster asset only")[0])
    R.append(inter(d, "V30", cl=["expiry_date"], tag="cluster date only")[0])
    R.append(inter(d, "V30", extra=["ltvl", "staked", "eth"], tag="controls: log pool, staking, Ethereum")[0])
    x = d.copy(); x["yk"], x["sk"] = x.y * x.staked, x.s * x.staked
    r_, (b, V, dd) = inter(x, "lV30", extra=["staked", "yk", "sk"], tag="log V30 + staking interactions"); R.append(r_)
    print(f"\n   horse race log V30: y x staking {b[7]:.3f} ({np.sqrt(V[7,7]):.3f})")
    r_, (b, V, dd) = inter(x, "V30", extra=["staked", "yk", "sk"], tag="V30 + staking interactions"); R.append(r_)
    print(f"   horse race V30: y x staking {b[7]:.3f} ({np.sqrt(V[7,7]):.3f})")
    R.append(inter(d[d.asset_class == "stable"], "V30", tag="lending and savings only")[0])
    R.append(inter(d[d.asset_class == "staked"], "V30", tag="staking only")[0])
    R.append(inter(d[d.asset_class == "stable"], "lV30", tag="lending and savings only, log")[0])
    R.append(inter(d[d.asset_class == "staked"], "lV30", tag="staking only, log")[0])
    x = d.copy(); x["Vw"] = x.V30.clip(upper=x.V30.quantile(0.95)); R.append(inter(x, "Vw", tag="V30 winsorised at 95th pct")[0])
    x = d.copy(); x["Vw"] = x.V30.clip(upper=x.V30.quantile(0.90)); R.append(inter(x, "Vw", tag="V30 winsorised at 90th pct")[0])
    R.append(inter(d, "V30", s="s30", tag="30-day current yield in place of 7-day")[0])
    R.append(inter(d, "V30", extra=["s30"], tag="7-day current yield, 30-day added as control")[0])
    R.append(inter(d[d.chain_id == 1], "V30", tag="Ethereum only")[0])
    R.append(inter(d[d.tvl_obs >= 1e6], "V30", tag="pool >= USD 1m")[0])
    R.append(inter(d[d.tvl_obs < 1e6], "V30", tag="pool < USD 1m")[0])
    R.append(inter(d[~d.promoted], "V30", tag="without promoted (56)")[0])
    for nm in ("gDAI", "ysyBOLD", "stUSDS", "vBNB"):
        R.append(inter(d[d["name"] != nm], "V30", tag=f"without {nm}")[0])
    top3 = d[d["name"].isin(["gDAI", "ysyBOLD", "stUSDS"])]
    R.append(inter(d[~d["name"].isin(["gDAI", "ysyBOLD", "stUSDS"])], "V30", tag="without gDAI, ysyBOLD, stUSDS (all their markets)")[0])
    for yr in sorted(d.exp.dt.year.unique()):
        if (d.exp.dt.year != yr).sum() > 25:
            R.append(inter(d[d.exp.dt.year != yr], "V30", tag=f"without expiries in {yr}")[0])
    for h in (30, 90, 120):
        p = P[h].copy(); p["lV30"] = np.log(p.V30)
        R.append(inter(p, "V30", tag=f"{h} days, V30")[0]); R.append(inter(p, "lV30", tag=f"{h} days, log V30")[0])
    # API (price-based) index
    pa = panel(md, 60, "I_api").merge(keep, on=["chain_id", "market"])
    R.append(inter(pa, "V30", tag="price-based index (r, s and V)")[0])
    x = pa.copy(); x["lV30"] = np.log(x.V30); R.append(inter(x, "lV30", tag="price-based index, log")[0])
    # uncertainty from the chain index, yields from price index? skip. Uncertainty lagged a week is not built.
    RB = pd.DataFrame(R); RB.to_csv(OUT / "v2_model2_robustness.csv", index=False)
    show("Model 2 robustness", RB[["spec", "n", "clusters", "b_y", "se_y", "b4", "se_b4", "p_b4", "b5", "se_b5", "slope_q10", "se_q10", "slope_q50", "se_q50", "slope_q90", "se_q90"]])
    loo = [(a, inter(d[d["name"] != a], "V30")[0]["b4"]) for a in d["name"].unique()]
    print("   leave one token out, V30 levels: b4 from", min(loo, key=lambda t: t[1]), "to", max(loo, key=lambda t: t[1]))
    loo = [(a, inter(d[d["name"] != a], "lV30")[0]["b4"]) for a in d["name"].unique()]
    print("   leave one token out, log V30: b4 from", min(loo, key=lambda t: t[1]), "to", max(loo, key=lambda t: t[1]))
    lod = [(a, inter(d[d.expiry_date != a], "V30")[0]["b4"]) for a in d.expiry_date.unique()]
    print("   leave one expiry date out, V30 levels: b4 from", min(lod, key=lambda t: t[1]), "to", max(lod, key=lambda t: t[1]))
    # spread form: (r - s) on (y - s), (y - s) x V
    x = d.copy(); x["v"] = z(x.V30); x["dyv"] = x.dy * x.v
    b, se, p, V, n, G = reg(x, "dr", ["dy", "v", "dyv"])
    print(f"   spread form: beta {b[1]:.3f} ({se[1]:.3f}); beta x V {b[3]:.3f} ({se[3]:.3f}, p={p[3]:.4f})")
    for q in (0.1, 0.5, 0.9):
        w = np.array([0, 1, 0, x.v.quantile(q)]); print(f"      spread beta at q{int(q*100)}: {w@b:.3f} ({np.sqrt(w@V@w):.3f})")
    # pooled horizons
    pool = pd.concat([d.assign(h=60)] + [P[h].assign(h=h) for h in (30, 90, 120)]); pool["lV30"] = np.log(pool.V30)
    for v in ("V30", "lV30"):
        r_ = inter(pool, v, tag=f"pooled {v}")[0]; print(f"   pooled 30-120 {v}: n={r_['n']} b4 {r_['b4']:.3f} ({r_['se_b4']:.3f}, p={r_['p_b4']:.3f})")
    # placebo: uncertainty measured after the forecast date is not available by construction; premium on V
    b, se, p, *_ = reg(d.assign(v=z(d.V30)), "gap", ["v"]); print(f"   premium on V30 (bp per s.d.): {b[1]:.1f} ({se[1]:.1f}, p={p[1]:.3f}); const {b[0]:.1f}")
    b, se, p, *_ = reg(d.assign(v=z(d.lV30)), "gap", ["v"]); print(f"   premium on log V30 (bp per s.d.): {b[1]:.1f} ({se[1]:.1f}, p={p[1]:.3f})")

    # ---------- accuracy by state
    T = sd.terciles(d, "V30"); T.to_csv(OUT / "v2_terciles.csv", index=False); show("Terciles of V30", T)
    for t in ("low", "medium", "high"):
        g = d[d.ter == t]; a_ = acc(g, {"No change": g.s, "Fixed yield": g.y, "Simple average": (g.s + g.y) / 2, "30-day trailing yield": g.s30})
        show(f"tercile {t}: tests against no change (n={len(g)}, tokens {g['name'].nunique()}, classes {g.asset_class.value_counts().to_dict()})", a_)
        e30, ey = (g.r - g.s30).abs() * bp, (g.r - g.y).abs() * bp
        b, se, p, *_ = reg(g.assign(dl=(e30 - ey).values), "dl", []); print(f"   fixed vs 30-day trailing, abs loss gain {b[0]:.1f} ({se[0]:.1f}, p={p[0]:.3f})")
    m3 = []
    for v in ("V30", "lV30", "rankV30", "V14", "V60"):
        m3 += sd.model3(d, v, "s", v)
    m3 += sd.model3(d, "V30", "s30", "V30 vs 30-day benchmark") + sd.model3(d, "lV30", "s30", "lV30 vs 30-day benchmark")
    m3 += sd.model3(all62, "V14", "s", "V14 all 62")
    M3 = pd.DataFrame(m3); M3.to_csv(OUT / "v2_model3.csv", index=False); show("Model 3: accuracy advantage on V", M3)

    # ---------- combination
    C = []
    for v in ("V30", "V14", "V60"):
        for mt in (15, 20, 25):
            m4, w = sd.model4(d, v, mt); m4.insert(0, "spec", f"{v}, min train {mt}"); C.append(m4)
            if v == "V30" and mt == 20:
                show("Combination, primary (V30, min train 20)", m4); print("   weights:", w.round(3).to_dict())
    C = pd.concat(C); C.to_csv(OUT / "v2_combination.csv", index=False)
    show("Combination sensitivity", C[C.forecast.isin(["M3", "Mconst", "M4"])])
    m4, _ = sd.model4(d[d.asset_class == "stable"], "V30", 10); show("Combination, lending and savings only, min train 10", m4)

    # ---------- figure
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, (b, V, dd) = inter(d, "V30")
    mu, sg = d.V30.mean(), d.V30.std()
    grid = np.linspace(d.V30.quantile(0.02), d.V30.quantile(0.95), 200)
    sl, se_ = [], []
    for g in grid:
        w = np.zeros(len(b)); w[2], w[4] = 1, (g - mu) / sg; sl.append(w @ b); se_.append(np.sqrt(w @ V @ w))
    sl, se_ = np.array(sl), np.array(se_); tcrit = stats.t.ppf(0.975, 20)
    INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(5.4, 4.0), dpi=300)
    ax.axhline(0, color=MUTED, lw=0.8, ls=(0, (3, 3))); ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.fill_between(grid * bp, sl - tcrit * se_, sl + tcrit * se_, color=BLUE, alpha=0.18, lw=0)
    ax.plot(grid * bp, sl, color=BLUE, lw=2)
    ax.plot(d.V30[d.V30 <= grid.max()] * bp, np.full((d.V30 <= grid.max()).sum(), -1.02), "|", color=INK, ms=7, mew=0.8)
    ax.set_ylim(-1.1, 2.4); ax.set_xlim(0, grid.max() * bp)
    ax.text(grid.max() * bp * 0.99, 1.04, "One for one", color=MUTED, fontsize=8, ha="right")
    ax.text(grid.max() * bp * 0.99, 0.04, "No incremental information", color=MUTED, fontsize=8, ha="right")
    ax.set_xlabel("Yield uncertainty at the forecast date (bp)", color=INK)
    ax.set_ylabel("Slope of realised yield on fixed yield,\nconditional on current yield", color=INK)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    fo = ROOT / "output" / "figures"; fig.savefig(fo / "Figure_1_v2.png"); fig.savefig(fo / "Figure_1_v2.pdf")
    print("\nfigure: x range", grid.min() * bp, grid.max() * bp, "| markets beyond the plotted range:", int((d.V30 > grid.max()).sum()),
          "| slope crosses zero-significance where lower band > 0 at V >=", (grid[(sl - tcrit * se_) > 0].min() * bp if ((sl - tcrit * se_) > 0).any() else None))
    d.to_csv(OUT / "v2_panel_h60.csv", index=False)


if __name__ == "__main__":
    main()
