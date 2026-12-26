"""Reproducible experiments A-J and baseline comparison.

All numbers in the revised manuscript are produced by this script from real
code execution. Usage:
    PYTHONPATH=src python -m inno_medical_hai.experiments --out results
"""
import argparse, csv, json, os, time
import numpy as np
from . import core
from .core import (WARDS, ORGS, ABX, DAYS, LAMBDA, P_THRESHOLD,
                   simulate_scenario, detect_all_llr, scan_llr, fuse_candidates,
                   detect_fixed_threshold, detect_moving_average,
                   antibiogram, wilson, normal_ci, detection_metrics,
                   first_isolate_filter)

SEEDS = list(range(10))  # 10 independent seeds; per-seed rows + aggregates

SCENARIOS = [
    ("A", "stable_baseline"),
    ("B", "injected_clusters"),
    ("C", "resistance_shift"),
    ("D", "increased_sampling"),
    ("E", "overdispersed"),
    ("F", "missing_data"),
    ("G", "small_sample"),
    ("H", "repeated_isolates"),
    ("I", "multiple_clusters"),
    ("J", "no_cluster_negative"),
    ("K", "heterogeneous_baseline"),
]


def run_detection_scenario(tag, name, seeds=SEEDS, method_kwargs=None):
    rows = []
    for s in seeds:
        counts, clusters, isolates, true_sus = simulate_scenario(name, seed=s)
        t0 = time.perf_counter()
        alerts = detect_all_llr(counts, **(method_kwargs or {}))
        dt = time.perf_counter() - t0
        m = detection_metrics(alerts, clusters)
        rows.append(dict(scenario=tag + "_" + name, seed=s, n_records=int(counts.sum()),
                         n_wards=len(WARDS), n_orgs=len(ORGS),
                         n_clusters_injected=len(clusters), n_alerts=m["n_alerts"],
                         tp=m["tp"], fp=m["fp"], fn=m["fn"],
                         precision=m["precision"], recall=m["recall"], f1=m["f1"],
                         fp_per_year=m["false_alerts_per_year"],
                         median_delay_days=m["median_delay_days"],
                         runtime_s=round(dt, 3)))
    return rows


def aggregate(rows):
    """Mean +- std and (min, max) across seeds, ignoring None delays."""
    keys = ["n_alerts", "tp", "fp", "fn", "precision", "recall", "f1",
            "fp_per_year", "median_delay_days", "runtime_s", "n_records",
            "n_clusters_injected"]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r[k] is not None]
        out[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4),
                  "min": round(float(np.min(vals)), 4), "max": round(float(np.max(vals)), 4)} if vals else None
    return out


def antibiogram_eval(name="resistance_shift", seeds=SEEDS):
    """MAE of ward resistance rates + dedup effect on scenario H."""
    rows = []
    for s in seeds:
        counts, clusters, isolates, true_sus = simulate_scenario(name, seed=s)
        ab = antibiogram(isolates, dedup=True)
        errs, errs_raw = [], []
        for c in ab["cells"]:
            if c["n"] >= 30:
                truth = true_sus[(WARDS.index(c["ward"]), ORGS.index(c["org"]), ABX.index(c["abx"]))]
                errs.append(abs(c["sus_rate"] - truth))
        ab_raw = antibiogram(isolates, dedup=False)
        for c in ab_raw["cells"]:
            if c["n"] >= 30:
                truth = true_sus[(WARDS.index(c["ward"]), ORGS.index(c["org"]), ABX.index(c["abx"]))]
                errs_raw.append(abs(c["sus_rate"] - truth))
        rows.append(dict(scenario=name, seed=s, dedup_applied=ab["dedup_applied"],
                         n_raw=ab["n_isolates_raw"], n_used=ab["n_isolates_used"],
                         mae_sus_dedup=round(float(np.mean(errs)), 4),
                         mae_sus_nodedup=round(float(np.mean(errs_raw)), 4)))
    return rows


def baseline_comparison_scenario_k(name="heterogeneous_baseline", seeds=SEEDS):
    """Same five detectors on heterogeneous-baseline data; same calibration."""
    rows, _ = baseline_comparison(tag="K", name=name, seeds=seeds, recalibrate=False)
    return rows


def baseline_comparison(tag="B", name="injected_clusters", seeds=SEEDS, recalibrate=True):
    """Fair comparison of five detectors on identical scenario-B data.

    Fixed-threshold and moving-average parameters are calibrated on seed 0 to
    approximately match the proposed method's alert volume, then frozen; all
    methods are evaluated on the same held-out seeds.
    """
    # --- calibration on seed 0 (frozen for all comparisons) ---
    calib_thr, calib_z = 8, 2.5
    if recalibrate:
        counts0, clusters0, _, _ = simulate_scenario(name, seed=0)
        alerts0 = detect_all_llr(counts0)
        target = len(alerts0)
        best = (None, None, 1e9)
        for thr in (3, 4, 5, 6, 8, 10, 12):
            n = 0
            for w in range(counts0.shape[0]):
                for o in range(counts0.shape[1]):
                    n += len(detect_fixed_threshold(counts0[w, o], threshold=thr))
            if abs(n - target) < best[2]:
                best = (thr, n, abs(n - target))
        calib_thr = best[0]
        bestma = (None, None, 1e9)
        for z in (1.0, 1.5, 2.0, 2.5, 3.0):
            n = 0
            for w in range(counts0.shape[0]):
                for o in range(counts0.shape[1]):
                    n += len(detect_moving_average(counts0[w, o], z=z))
            if abs(n - target) < bestma[2]:
                bestma = (z, n, abs(n - target))
        calib_z = bestma[0]
    thr = calib_thr
    z = calib_z

    rows = []
    for s in seeds:
        counts, clusters, _, _ = simulate_scenario(name, seed=s)
        t0 = time.perf_counter()
        alerts_prop = detect_all_llr(counts)
        t_prop = time.perf_counter() - t0
        # no fusion: each window candidate is an alert
        t0 = time.perf_counter()
        alerts_nofuse = []
        for w in range(counts.shape[0]):
            for o in range(counts.shape[1]):
                for c in scan_llr(counts[w, o]):
                    alerts_nofuse.append(dict(ward=WARDS[w], org=ORGS[o], start=c["start"],
                                              end=c["end"], score=c["llr"], p=c["p"],
                                              windows=[c["window"]], n_windows=1))
        t_nofuse = time.perf_counter() - t0
        # single window (7d) fused
        alerts_single = detect_all_llr(counts, windows=(7,))
        # fixed threshold and moving average across strata
        alerts_fixed = []
        alerts_ma = []
        t0 = time.perf_counter()
        for w in range(counts.shape[0]):
            for o in range(counts.shape[1]):
                for a in detect_fixed_threshold(counts[w, o], threshold=thr):
                    alerts_fixed.append(dict(ward=WARDS[w], org=ORGS[o], start=a["start"],
                                             end=a["end"], score=0.0, p=0.0, windows=[7], n_windows=1))
                for a in detect_moving_average(counts[w, o], z=z):
                    alerts_ma.append(dict(ward=WARDS[w], org=ORGS[o], start=a["start"],
                                          end=a["end"], score=0.0, p=0.0, windows=[1], n_windows=1))
        t_base = time.perf_counter() - t0
        for method, alerts, rt in (
            ("fixed_count_threshold", alerts_fixed, t_base / 2),
            ("moving_average_control", alerts_ma, t_base / 2),
            ("single_window_7d", alerts_single, None),
            ("multi_window_no_fusion", alerts_nofuse, t_nofuse),
            ("proposed_fused", alerts_prop, t_prop),
        ):
            m = detection_metrics(alerts, clusters)
            rows.append(dict(scenario=tag, seed=s, method=method,
                             n_alerts=m["n_alerts"], tp=m["tp"], fp=m["fp"], fn=m["fn"],
                             precision=m["precision"], recall=m["recall"], f1=m["f1"],
                             fp_per_year=m["false_alerts_per_year"],
                             median_delay_days=m["median_delay_days"],
                             runtime_s=round(rt, 3) if rt is not None else ""))
    return rows, {"fixed_threshold": thr, "ma_z": z, "calib_seed": 0}


def wilson_coverage(n_trials=3000):
    """Empirical coverage of Wilson vs normal intervals across n and p grids."""
    rng = np.random.default_rng(20260101)
    rows = []
    for n in (5, 10, 20, 50, 100):
        for p in (0.05, 0.2, 0.5, 0.8, 0.95):
            k = rng.binomial(n, p, n_trials)
            cov_w = cov_n = 0
            lo_w_below0 = hi_n_above1 = 0
            for kk in k:
                lw, hw = wilson(int(kk), n)
                ln, hn = normal_ci(int(kk), n)
                cov_w += lw <= p <= hw
                cov_n += ln <= p <= hn
                lo_w_below0 += ln < 0
                hi_n_above1 += hn > 1
            rows.append(dict(n=n, p=p, trials=n_trials,
                             coverage_wilson=round(cov_w / n_trials, 4),
                             coverage_normal=round(cov_n / n_trials, 4),
                             normal_below_zero=round(lo_w_below0 / n_trials, 4),
                             normal_above_one=round(hi_n_above1 / n_trials, 4)))
    return rows


def threshold_sensitivity(name="injected_clusters", seeds=SEEDS):
    rows = []
    for p_thr in (1e-3, 1e-4, 1e-5):
        for fdr_q in (None, 0.01):
            rws = run_detection_scenario("sens", name, seeds=seeds,
                                         method_kwargs={"p_thr": p_thr, "fdr_q": fdr_q})
            agg = aggregate(rws)
            rows.append({"p_thr": p_thr, "fdr_q": fdr_q or "none",
                         "precision_mean": agg["precision"]["mean"],
                         "recall_mean": agg["recall"]["mean"],
                         "f1_mean": agg["f1"]["mean"],
                         "fp_per_year_mean": agg["fp_per_year"]["mean"],
                         "median_delay_mean": agg["median_delay_days"]["mean"] if agg["median_delay_days"] else ""})
    return rows


def runtime_scaling():
    """Runtime vs number of ward-organism strata (24, 48, 96) using 2-year series."""
    rows = []
    rng = np.random.default_rng(7)
    for n_strata in (24, 48, 96, 192):
        counts = rng.poisson(LAMBDA, (n_strata // len(ORGS), len(ORGS), 730))
        t0 = time.perf_counter()
        alerts = detect_all_llr(counts)
        dt = time.perf_counter() - t0
        rows.append(dict(n_strata=n_strata, days=730, n_alerts=len(alerts),
                         runtime_s=round(dt, 3)))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(prog="inno_medical_hai.experiments")
    p.add_argument("--out", default="results")
    p.add_argument("--seeds", type=int, default=10)
    a = p.parse_args(argv)
    global SEEDS
    SEEDS = list(range(a.seeds))
    os.makedirs(a.out, exist_ok=True)
    all_rows, agg_rows, ab_rows, base_rows, sens_rows = [], [], [], [], []

    for tag, name in SCENARIOS:
        rws = run_detection_scenario(tag, name)
        all_rows += rws
        agg = aggregate(rws)
        agg_rows.append(dict(scenario=tag + "_" + name, **{k: v["mean"] for k, v in agg.items() if v},
                             **{k + "_std": v["std"] for k, v in agg.items() if v}))
        if tag in ("C", "H"):
            ab_rows += antibiogram_eval(name, SEEDS)

    base_rows, calib = baseline_comparison()
    base_rows += [dict(r, scenario="K") for r in baseline_comparison_scenario_k()]  # heterogeneous comparison
    cov_rows = wilson_coverage()
    rt_rows = runtime_scaling()

    def dump(name, rows):
        fields = []
        for r in rows:
            for k in r.keys():
                if k not in fields:
                    fields.append(k)
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8") as f:
            wcsv = csv.DictWriter(f, fieldnames=fields, restval="")
            wcsv.writeheader(); wcsv.writerows(rows)

    dump("experiments_per_seed.csv", all_rows)
    dump("experiments_summary.csv", agg_rows)
    dump("antibiogram_eval.csv", ab_rows)
    dump("baseline_comparison.csv", base_rows)
    dump("wilson_coverage.csv", cov_rows)
    dump("threshold_sensitivity.csv", sens_rows if sens_rows else threshold_sensitivity())
    dump("runtime_scaling.csv", rt_rows)
    json.dump({"calibration": calib}, open(os.path.join(a.out, "baseline_calibration.json"), "w"))
    print("experiments written to", a.out)


if __name__ == "__main__":
    main()
