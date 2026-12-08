"""Milestone M4: every table, verdict and figure in the write-up comes from run_all()."""
import json

import numpy as np
import pandas as pd

from . import config as C
from .metrics import aurc, all_metrics, choose_thresholds, conformal_qhat, conformal_report, referral_metrics
from .uncertainty import Bundle, fit_temperature, from_probs, softmax

CI_KEYS = ["QWK", "ECE", "AURC", "RefAUC", "RefSensitivity", "ReferralRate"]
COST = {  # relative inference / training cost, for the write-up and the tie-break rule
    "Temp Scaling": dict(backbone_passes=1, head_passes=1, models_trained=1),
    "Softmax": dict(backbone_passes=1, head_passes=1, models_trained=1),
    "MC-Dropout": dict(backbone_passes=1, head_passes=C.MC_PASSES, models_trained=1),
    "Deep Ensemble": dict(backbone_passes=len(C.SEEDS), head_passes=len(C.SEEDS), models_trained=len(C.SEEDS)),
}
DEPLOY_PREFERENCE = list(COST)  # cheapest first; TS before Softmax because the app shows probabilities


# ---------------------------------------------------------------- lock everything on the calibration split
def lock(bundle):
    res, y = bundle.methods("val"), bundle.y("val")
    chosen, thr, table = {}, {}, {}
    for m, (p, scores) in res.items():
        correct = (p.argmax(1) == y).astype(float)
        table[m] = {k: float(aurc(u, correct)) for k, u in scores.items()}
        chosen[m] = min(table[m], key=table[m].get)
        thr[m] = choose_thresholds(p, scores[chosen[m]], y)
    return dict(T=bundle.T, chosen=chosen, thr=thr, val_aurc_by_score=table)


# ---------------------------------------------------------------- one split, all methods, bootstrap
def evaluate_split(bundle, split, locked, B=C.BOOT, seed=0):
    res, y = bundle.methods(split), bundle.y(split)
    rng = np.random.default_rng(seed)          # same seed + same n => identical resamples across backbones
    boots = [rng.integers(0, len(y), len(y)) for _ in range(B)]
    rows, bs = [], {}
    for m, (p, scores) in res.items():
        u, thr = scores[locked["chosen"][m]], locked["thr"][m]
        row = {"Method": m, "Score": locked["chosen"][m], **all_metrics(p, u, y, thr)}
        bs[m] = pd.DataFrame([all_metrics(p[i], u[i], y[i], thr) for i in boots])
        for k in CI_KEYS:
            row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(bs[m][k], [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows), bs


# ---------------------------------------------------------------- pre-registered tie / win / loss rule
def verdict(diff, metric):
    """diff = bootstrap samples of (method - reference)."""
    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
    margin = C.TIE_MARGIN[metric]
    if lo >= -margin and hi <= margin:
        v = "tie"
    elif (hi < 0) if C.LOWER_IS_BETTER[metric] else (lo > 0):
        v = "better"
    elif (lo > 0) if C.LOWER_IS_BETTER[metric] else (hi < 0):
        v = "worse"
    else:
        v = "inconclusive"
    return v, float(np.nanmedian(diff)), float(lo), float(hi)


def compare(bs, ref, metrics=tuple(C.TIE_MARGIN)):
    rows = []
    for m in bs:
        if m == ref:
            continue
        for k in metrics:
            v, med, lo, hi = verdict(bs[m][k].values - bs[ref][k].values, k)
            rows.append(dict(Method=m, Reference=ref, Metric=k, Verdict=v, Diff=med, Diff_lo=lo, Diff_hi=hi))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- local recalibration at an external site
def recalibration(bundle, site, locked, n_local=C.N_LOCAL, reps=C.RECAL_REPS, seed=123):
    y, res = bundle.y(site), bundle.methods(site)
    lg = bundle.logits(site, C.SEEDS[0])
    rng = np.random.default_rng(seed)
    bank = {n: [rng.permutation(len(y)) for _ in range(reps)] for n in n_local}   # paired across methods
    rows = []
    for m, (p0, s0) in res.items():
        u0 = s0[locked["chosen"][m]]
        for n in n_local:
            for r, perm in enumerate(bank[n]):
                loc, ev = perm[:n], perm[n:]
                if m == "Temp Scaling":
                    p, s = from_probs(softmax(lg, fit_temperature(lg[loc], y[loc])))
                    u = s[locked["chosen"][m]]
                else:
                    p, u = p0, u0
                rr = referral_metrics(p[ev], u[ev], y[ev], *choose_thresholds(p[loc], u[loc], y[loc]))
                ff = referral_metrics(p0[ev], u0[ev], y[ev], *locked["thr"][m])
                rows.append(dict(Method=m, n_local=n, rep=r,
                                 Sens_frozen=ff["RefSensitivity"], Sens_recal=rr["RefSensitivity"],
                                 RefRate_frozen=ff["ReferralRate"], RefRate_recal=rr["ReferralRate"],
                                 MissedPer100_recal=100 * rr["MissedReferable"] / len(ev)))
    raw = pd.DataFrame(rows)
    summary = raw.groupby(["Method", "n_local"]).agg(
        Sens_frozen=("Sens_frozen", "mean"), Sens_recal=("Sens_recal", "mean"),
        P_meets_floor=("Sens_recal", lambda s: (s >= C.SENS_FLOOR).mean()),
        RefRate_recal=("RefRate_recal", "mean"), MissedPer100=("MissedPer100_recal", "mean"),
        # reporting additions (not part of the pre-registered rule): the frozen baseline on the same draws
        P_frozen_meets_floor=("Sens_frozen", lambda s: (s >= C.SENS_FLOOR).mean()),
        P_recal_meets_target=("Sens_recal", lambda s: (s >= C.TARGET_SENS).mean()),
        P_frozen_meets_target=("Sens_frozen", lambda s: (s >= C.TARGET_SENS).mean()),
        RefRate_frozen=("RefRate_frozen", "mean"),
    ).reset_index()
    summary["Recal_helps"] = (summary["Sens_recal"] > summary["Sens_frozen"]) & \
                             (summary["P_meets_floor"] >= summary["P_frozen_meets_floor"])
    return raw, summary


def labels_needed(summary):
    ok = summary[summary["P_meets_floor"] >= 0.8].groupby("Method")["n_local"].min()
    out = {m: (int(ok[m]) if m in ok.index else None) for m in summary["Method"].unique()}
    grid = list(C.N_LOCAL) + [None]
    idx = {m: grid.index(v) for m, v in out.items()}
    best = min(idx.values())
    tie = {m: ("tie-best" if i - best <= 1 else "worse") for m, i in idx.items()}   # within one grid step = tie
    return out, tie


# ---------------------------------------------------------------- headline rule across 2 backbones x 2 sites
def headline(verdicts_by_condition):
    """verdicts_by_condition: DataFrame with columns Condition, Method, Verdict (AURC vs Softmax, frozen external).
    Pre-registered rule:
      * method X 'recommended over softmax' if better in >= 3 of 4 conditions and worse in none;
      * 'softmax (+TS) is sufficient' if no method meets that bar and every non-softmax method is tie
        or inconclusive in >= 3 of 4 conditions;
      * otherwise 'mixed: report per condition'."""
    n_cond = verdicts_by_condition["Condition"].nunique()
    need = max(1, int(np.ceil(0.75 * n_cond)))
    winners, lines = [], []
    for m, g in verdicts_by_condition.groupby("Method"):
        c = g["Verdict"].value_counts().to_dict()
        lines.append(f"{m}: " + ", ".join(f"{k} x{v}" for k, v in sorted(c.items())))
        if c.get("better", 0) >= need and c.get("worse", 0) == 0:
            winners.append(m)
    if winners:
        text = f"Recommended over softmax: {', '.join(winners)}"
    elif all((g["Verdict"].isin(["tie", "inconclusive"]).sum() >= need)
             for _, g in verdicts_by_condition.groupby("Method")):
        text = "Softmax (+ temperature scaling) is sufficient: no costlier method beats it consistently"
    else:
        text = "Mixed: the ranking depends on backbone or site; report per condition"
    return text, lines


def deploy_choice(test_bs_by_backbone, ext_bs_by_backbone):
    """Method: the first method in DEPLOY_PREFERENCE that no other method beats on APTOS-test AURC or
    RefSensitivity (effb0). Backbone: effb0 unless convnext_t is 'better' on AURC for that method at
    every external site (a tie keeps the smaller, cheaper, Cloudflare-sized model)."""
    bs = test_bs_by_backbone["effb0"]
    method = DEPLOY_PREFERENCE[-1]
    for cand in DEPLOY_PREFERENCE:
        cmp = compare(bs, cand, metrics=("AURC", "RefSensitivity"))
        beaten = cmp[cmp["Verdict"] == "better"]
        if beaten.empty:
            method = cand
            break
    backbone = "effb0"
    if "convnext_t" in ext_bs_by_backbone:
        wins = []
        for site in C.EXTERNAL_SITES:       # only sites evaluated for both backbones count
            a = ext_bs_by_backbone["convnext_t"].get(site)
            b = ext_bs_by_backbone["effb0"].get(site)
            if a is None or b is None:
                continue
            v, *_ = verdict(a[method]["AURC"].values - b[method]["AURC"].values, "AURC")
            wins.append(v == "better")
        if wins and all(wins):
            backbone = "convnext_t"
    return dict(method=method, backbone=backbone)


# ---------------------------------------------------------------- run everything
def _md(df, floatfmt=3):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r.values) + " |")
    return "\n".join(out)


def run_all(bundles, out_dir=None, B=C.BOOT, reps=C.RECAL_REPS):
    """bundles: {backbone: Bundle}. Writes CSVs, JSON and report.md; returns a dict of everything."""
    out_dir = out_dir or C.paths()["results"]
    out_dir.mkdir(parents=True, exist_ok=True)
    R = {"locked": {}, "tables": {}, "bs": {}, "recal": {}, "labels": {}}
    verdict_rows, report = [], ["# Trust Before Triage: results\n"]

    for bb, bundle in bundles.items():
        R["locked"][bb] = lock(bundle)
        R["bs"][bb] = {}
        for split in [s for s in ["test", *C.EXTERNAL_SITES] if s in bundle.splits]:
            tab, bs = evaluate_split(bundle, split, R["locked"][bb], B=B)
            R["tables"][(bb, split)], R["bs"][bb][split] = tab, bs
            tab.to_csv(out_dir / f"metrics_{bb}_{split}.csv", index=False)
            cmp = compare(bs, "Softmax")
            cmp.to_csv(out_dir / f"verdicts_{bb}_{split}_vs_softmax.csv", index=False)
            if split in C.EXTERNAL_SITES:
                for _, r in cmp[cmp["Metric"] == "AURC"].iterrows():
                    verdict_rows.append(dict(Condition=f"{bb}/{split}", Method=r["Method"], Verdict=r["Verdict"]))
                raw, summ = recalibration(bundle, split, R["locked"][bb], reps=reps)
                R["recal"][(bb, split)] = summ
                summ.to_csv(out_dir / f"recal_{bb}_{split}.csv", index=False)
                R["labels"][(bb, split)] = labels_needed(summ)
            report += [f"\n## {bb} / {split}\n", _md(tab[["Method", "Score", "QWK", "ECE", "AURC", "RefAUC",
                                                          "ReferralRate", "RefSensitivity", "MissedReferable"]]),
                       "\n**vs Softmax (paired bootstrap, pre-registered margins):**\n",
                       _md(cmp[["Method", "Metric", "Verdict", "Diff", "Diff_lo", "Diff_hi"]], 4)]
            if (bb, split) in R["recal"]:
                s = R["recal"][(bb, split)]
                report += ["\n**Local recalibration vs frozen thresholds (mean over repeats):**\n",
                           _md(s[["Method", "n_local", "Sens_frozen", "Sens_recal", "P_frozen_meets_floor", "P_meets_floor",
                                  "P_frozen_meets_target", "P_recal_meets_target", "RefRate_frozen", "RefRate_recal",
                                  "Recal_helps"]])]
            if (bb, split) in R["labels"]:
                need, tie = R["labels"][(bb, split)]
                report.append("\n**Local labels needed to reach the sensitivity floor:** " +
                              ", ".join(f"{m}: {need[m] if need[m] else '>' + str(max(C.N_LOCAL))} ({tie[m]})"
                                        for m in need))

    vdf = pd.DataFrame(verdict_rows)
    vdf.to_csv(out_dir / "verdicts_external_aurc.csv", index=False)
    text, lines = headline(vdf) if len(vdf) else ("No external results", [])
    R["headline"] = text
    ext = {bb: {s: R["bs"][bb][s] for s in C.EXTERNAL_SITES if s in R["bs"][bb]} for bb in bundles}
    R["deploy"] = deploy_choice({bb: R["bs"][bb]["test"] for bb in bundles}, ext)
    report = report[:1] + [f"**Headline (pre-registered rule):** {text}\n", *[f"- {l}" for l in lines],
                           f"\n**Deployment choice:** {R['deploy']}\n"] + report[1:]
    (out_dir / "report.md").write_text("\n".join(report))
    json.dump({"locked": R["locked"], "headline": text, "deploy": R["deploy"]},
              open(out_dir / "locked_and_decisions.json", "w"), indent=2, default=float)
    return R


def conformal_all(bundles, alpha=0.1):
    rows = []
    for bb, b in bundles.items():
        yv = b.y("val")
        val = b.methods("val")
        for split in [s for s in ["test", *C.EXTERNAL_SITES] if s in b.splits]:
            res = b.methods(split)
            for m in res:
                q = conformal_qhat(val[m][0], yv, alpha)
                rows.append(dict(Backbone=bb, Split=split, Method=m, **conformal_report(res[m][0], b.y(split), q)))
    return pd.DataFrame(rows)


def figures(bundles, R, out_dir=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = (out_dir or C.paths()["results"]) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. recalibration curves: rows = backbone, cols = site
    keys = sorted(R["recal"])
    bbs, sites = sorted({k[0] for k in keys}), [s for s in C.EXTERNAL_SITES if any(k[1] == s for k in keys)]
    if keys:
        fig, axes = plt.subplots(len(bbs), len(sites), figsize=(5 * len(sites), 3.8 * len(bbs)), squeeze=False)
        for i, bb in enumerate(bbs):
            for j, site in enumerate(sites):
                ax = axes[i][j]
                s = R["recal"].get((bb, site))
                if s is None:
                    ax.axis("off")
                    continue
                for m, g in s.groupby("Method"):
                    ax.plot(g["n_local"], g["Sens_recal"], "o-", label=m)
                ax.axhline(C.SENS_FLOOR, ls="--", color="grey", lw=1)
                ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(C.N_LOCAL); ax.set_xticklabels(C.N_LOCAL)
                ax.set_title(f"{bb} @ {site}", fontsize=10)
                ax.set_xlabel("local labelled images"); ax.set_ylabel("referable sensitivity")
        axes[0][0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out_dir / "local_recalibration.png", dpi=200); plt.close(fig)

    # 2. risk-coverage per backbone/split
    for bb, b in bundles.items():
        for split in [s for s in ["test", *C.EXTERNAL_SITES] if s in b.splits]:
            y = b.y(split)
            fig, ax = plt.subplots(figsize=(5, 4))
            for m, (p, scores) in b.methods(split).items():
                u = scores[R["locked"][bb]["chosen"][m]]
                c = (p.argmax(1) == y).astype(float)
                o = np.argsort(u, kind="stable")
                ax.plot(np.arange(1, len(u) + 1) / len(u), np.cumsum(1 - c[o]) / np.arange(1, len(u) + 1), label=m)
            ax.set_xlabel("coverage"); ax.set_ylabel("error rate"); ax.set_title(f"{bb} / {split}")
            ax.legend(fontsize=8); fig.tight_layout()
            fig.savefig(out_dir / f"risk_coverage_{bb}_{split}.png", dpi=200); plt.close(fig)

            fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
            for ax, (m, (p, _)) in zip(axes, b.methods(split).items()):
                conf, corr = p.max(1), (p.argmax(1) == y)
                edges = np.linspace(0, 1, 11)
                xs = [conf[(conf > a) & (conf <= z)].mean() for a, z in zip(edges[:-1], edges[1:]) if ((conf > a) & (conf <= z)).any()]
                ys = [corr[(conf > a) & (conf <= z)].mean() for a, z in zip(edges[:-1], edges[1:]) if ((conf > a) & (conf <= z)).any()]
                ax.plot([0, 1], [0, 1], "--", color="grey", lw=1); ax.plot(xs, ys, "o-")
                ax.set_title(f"{m}", fontsize=9); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
            fig.suptitle(f"Reliability: {bb} / {split}"); fig.tight_layout()
            fig.savefig(out_dir / f"reliability_{bb}_{split}.png", dpi=200); plt.close(fig)
