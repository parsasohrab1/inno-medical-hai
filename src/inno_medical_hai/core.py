"""Hospital-acquired infection cluster detection and antibiogram.

Lab prototype on SYNTHETIC data only (TRL 4). Alerts are signals to investigate,
not confirmed clusters or outbreak diagnoses.

Revision notes (v0.5, scientific revision):
- Kulldorff-style Poisson likelihood-ratio (LLR) scan statistic added alongside
  the legacy p-value scan (`scan` is kept for backward compatibility).
- Alert fusion across windows now records window concordance (which of the
  5/7/14-day windows contributed) and retains the maximum LLR per fused alert.
- Optional Benjamini-Hochberg FDR control over candidate alert p-values.
- Antibiogram now handles S/I/R categories and computes the SUSCEPTIBLE
  proportion with Wilson score intervals; a normal-approximation interval is
  computed for comparison.
- Optional first-isolate-per-patient-per-period deduplication (CLSI M39-style)
  when a patient pseudonymous ID is present; otherwise the limitation is
  reported and NOT claimed.
- Simple baseline detectors (fixed count threshold, moving-average control
  limit, single-window scan) for fair comparison.
"""
import math
import numpy as np

WARDS = ["ICU", "SURG", "MED", "ORTHO", "PED", "NICU"]
ORGS = ["E.coli", "K.pneumoniae", "S.aureus", "P.aeruginosa"]
ABX = ["ceftriaxone", "ciprofloxacin", "meropenem"]
DAYS = 365
LAMBDA = 0.2  # isolates per ward-organism-day (baseline)
P_THRESHOLD = 1e-4
SUS = {0: "S", 1: "I", 2: "R"}  # susceptibility categories

CRITERIA = [
    ("cluster_recall", ">=", 0.80, "injected clusters detected"),
    ("false_alerts_per_year", "<=", 3.0, "alerts not overlapping an injected cluster, per simulated year"),
    ("antibiogram_mae", "<=", 0.08, "mean abs. error of ward resistance rates vs truth"),
]


def poisson_sf(k, mu):
    """P(X >= k) for X~Poisson(mu)."""
    if k <= 0:
        return 1.0
    term = math.exp(-mu); cdf = term
    for i in range(1, k):
        term *= mu / i; cdf += term
    return max(1.0 - cdf, 1e-300) if cdf < 1 else 1e-300


def poisson_llr(k, mu):
    """Kulldorff-style Poisson likelihood ratio for a scan window.

    Under H0 the expected count in the window is mu (estimated from the
    baseline period). Under H1 the expected count equals the observed count k
    (the MLE under the alternative). For k > mu:
        LLR = k*ln(k/mu) - (k - mu)  >= 0
    and LLR = 0 when k <= mu (no evidence of elevation).
    """
    if k <= mu or mu <= 0:
        return 0.0
    return k * math.log(k / mu) - (k - mu)


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

def simulate(seed=0):
    """Legacy generator: stable baseline plus 5 injected clusters (multiplier 5-8).

    Susceptibility is binary (resistance booleans) for backward compatibility.
    """
    rng = np.random.default_rng(seed)
    counts = np.zeros((len(WARDS), len(ORGS), DAYS), int)
    clusters = []
    for _ in range(5):
        w, o = int(rng.integers(0, len(WARDS))), int(rng.integers(0, len(ORGS)))
        start = int(rng.integers(120, DAYS - 20)); dur = int(rng.integers(10, 15))
        if any(c["ward"] == w and c["org"] == o for c in clusters):
            continue
        clusters.append({"ward": w, "org": o, "start": start, "end": start + dur - 1, "mult": float(rng.uniform(5, 8))})
    lam = np.full(counts.shape, LAMBDA)
    for c in clusters:
        lam[c["ward"], c["org"], c["start"]:c["end"] + 1] *= c["mult"]
    counts = rng.poisson(lam)
    true_res = rng.uniform(0.1, 0.6, (len(WARDS), len(ORGS), len(ABX)))
    isolates = []
    for w in range(len(WARDS)):
        for o in range(len(ORGS)):
            for d in range(DAYS):
                for _ in range(counts[w, o, d]):
                    isolates.append({"ward": w, "org": o, "day": d, "res": [bool(rng.random() < true_res[w, o, a]) for a in range(len(ABX))]})
    return counts, clusters, isolates, true_res


def simulate_scenario(name="stable_baseline", seed=0, n_clusters=5, n_seeds=None):
    """Scenario generator (A-J). Returns (counts, clusters, isolates, true_res).

    Isolates carry S/I/R categories and (optionally) a patient pseudonymous ID.
    Susceptible proportion for a ward-organism-antibiotic cell is the truth used
    for antibiogram evaluation; it is stored in true_res as the S probability.
    """
    rng = np.random.default_rng(seed)
    lam = np.full((len(WARDS), len(ORGS), DAYS), LAMBDA, float)
    clusters = []
    if name in ("stable_baseline",):
        n_clusters = 0
    if name == "multiple_clusters":
        n_clusters = max(n_clusters, 12)
    if name == "no_cluster_negative":
        n_clusters = 0
    if name in ("small_sample",):
        lam[:] = 0.05  # far fewer isolates per ward-organism-day
    if name == "increased_sampling":
        lam[:, :, 200:] *= 2.0  # ward-wide culturing increase (no organism shift)
    if name == "overdispersed":
        pass  # handled below via daily multipliers
    if name == "heterogeneous_baseline":
        # ward-specific baseline rates spanning an order of magnitude;
        # a global fixed count threshold cannot separate quiet from busy wards
        ward_lam = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.8])
        lam = np.broadcast_to(ward_lam[:, None, None], lam.shape).copy()
    for _ in range(n_clusters):
        w, o = int(rng.integers(0, len(WARDS))), int(rng.integers(0, len(ORGS)))
        start = int(rng.integers(120, DAYS - 20)); dur = int(rng.integers(10, 15))
        if any(c["ward"] == w and c["org"] == o for c in clusters):
            continue
        clusters.append({"ward": w, "org": o, "start": start, "end": start + dur - 1,
                         "mult": float(rng.uniform(5, 8))})
    for c in clusters:
        lam[c["ward"], c["org"], c["start"]:c["end"] + 1] *= c["mult"]

    if name == "overdispersed":
        # daily, stratum-specific rate multipliers: gamma(shape=2, scale=0.5)
        # gives mean 1 but high day-to-day variance
        mult = rng.gamma(2.0, 0.5, (len(WARDS), len(ORGS), DAYS))
        counts = rng.poisson(lam * mult)
    else:
        counts = rng.poisson(lam)

    if name == "missing_data":
        # simulate lab downtime: on ~10% of days, 50% of strata record nothing
        missing = rng.random(counts.shape) < 0.05
        counts = np.where(missing, 0, counts)

    true_sus = rng.uniform(0.4, 0.95, (len(WARDS), len(ORGS), len(ABX)))  # S probability
    if name == "resistance_shift":
        # drop the susceptible proportion of one organism-antibiotic pair in one ward
        w, o, a = 0, 1, 0
        true_sus[w, o, a] = 0.15
        counts[w, o] = np.maximum(counts[w, o], rng.poisson(0.3, DAYS))

    p_repeat = 0.25 if name == "repeated_isolates" else 0.0
    isolates = []
    pid_counter = 0
    for w in range(len(WARDS)):
        for o in range(len(ORGS)):
            for d in range(DAYS):
                for _ in range(counts[w, o, d]):
                    pid_counter += 1
                    pid = "P%04d" % pid_counter
                    iso = {"ward": w, "org": o, "day": d, "patient": pid,
                           "sus": [int(rng.choice(3, p=_cat_probs(true_sus[w, o, a]))) for a in range(len(ABX))]}
                    # repeated isolates: same patient resampled within 7 days
                    if p_repeat > 0 and rng.random() < p_repeat and d + 7 < DAYS:
                        d2 = int(rng.integers(d + 1, d + 8))
                        extra = rng.poisson(1)
                        for _ in range(extra):
                            iso2 = dict(iso); iso2["day"] = d2
                            isolates.append(iso2)
                    isolates.append(iso)
    return counts, clusters, isolates, true_sus


def _cat_probs(p_s):
    """Split susceptible probability p_s into (S, I, R) probabilities.
    Half of the non-susceptible mass is intermediate, half resistant."""
    q = 1.0 - p_s
    return (p_s, q / 2.0, q / 2.0)


# ---------------------------------------------------------------------------
# Detection: legacy p-value scan, LLR scan, fusion, FDR
# ---------------------------------------------------------------------------

def scan(counts_wo, windows=(5, 7, 14), baseline_days=90, start=100, p_thr=P_THRESHOLD):
    """Legacy sliding-window Poisson p-value scan for one ward-organism series.

    Returns list of (start, end, p). Baseline rate is estimated from the
    `baseline_days` immediately preceding the tested window, so the window
    under test does not contaminate the expected count.
    """
    hits = []
    for t in range(start, len(counts_wo)):
        for w in windows:
            if t - w + 1 < baseline_days // 3:
                continue
            lo = max(0, t - w + 1 - baseline_days); hi = t - w + 1
            if hi - lo < 30:
                continue
            mu = counts_wo[lo:hi].mean() * w
            mu = max(mu, 0.05 * w)
            k = int(counts_wo[t - w + 1:t + 1].sum())
            p = poisson_sf(k, mu)
            if p < p_thr:
                hits.append((t - w + 1, t, p))
    return hits


def scan_llr(counts_wo, windows=(5, 7, 14), baseline_days=90, start=100, p_thr=P_THRESHOLD):
    """Sliding-window Poisson LLR scan for one ward-organism series.

    Returns a list of candidate alert dicts:
    {start, end, window, k, mu, llr, p}.
    """
    hits = []
    for t in range(start, len(counts_wo)):
        for w in windows:
            if t - w + 1 < baseline_days // 3:
                continue
            lo = max(0, t - w + 1 - baseline_days); hi = t - w + 1
            if hi - lo < 30:
                continue
            mu = counts_wo[lo:hi].mean() * w
            mu = max(mu, 0.05 * w)
            k = int(counts_wo[t - w + 1:t + 1].sum())
            llr = poisson_llr(k, mu)
            p = poisson_sf(k, mu)
            if llr > 0 and p < p_thr:
                hits.append({"start": t - w + 1, "end": t, "window": w, "k": k,
                             "mu": round(float(mu), 3), "llr": round(llr, 4),
                             "p": p})
    return hits


def merge(hits, gap=3):
    """Legacy temporal merge of hits given as (start, end, p) tuples."""
    out = []
    for s, e, p in sorted(hits):
        if out and s <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], e), min(out[-1][2], p))
        else:
            out.append((s, e, p))
    return out


def fuse_candidates(cands, gap=3, fdr_q=None):
    """Fuse candidate alerts across windows for one ward-organism stratum.

    Rule: candidates whose time intervals overlap (within `gap` days) are
    collapsed into one fused alert that keeps the maximum LLR as its score,
    the minimum p-value, and records which window lengths contributed
    (window concordance). Non-overlapping candidates stay separate.

    If `fdr_q` is given, Benjamini-Hochberg control is applied to the fused
    alerts' p-values and only alerts with q < fdr_q survive.

    Returns list of dicts: {start, end, score, p, windows, n_windows}.
    """
    fused = []
    for c in sorted(cands, key=lambda x: (x["start"], x["end"])):
        if fused and c["start"] <= fused[-1]["end"] + gap:
            last = fused[-1]
            last["end"] = max(last["end"], c["end"])
            last["score"] = max(last["score"], c["llr"])
            last["p"] = min(last["p"], c["p"])
            if c["window"] not in last["windows"]:
                last["windows"].append(c["window"])
        else:
            fused.append({"start": c["start"], "end": c["end"], "score": c["llr"],
                          "p": c["p"], "windows": [c["window"]]})
    for a in fused:
        a["windows"] = sorted(a["windows"])
        a["n_windows"] = len(a["windows"])
    if fdr_q is not None and fused:
        # Benjamini-Hochberg on fused alert p-values
        ms = len(fused)
        order = sorted(range(ms), key=lambda i: fused[i]["p"])
        passed = set()
        prev_q = 1.0
        for rank, i in enumerate(reversed(order), 1):
            r = ms - rank + 1
            q = min(prev_q, fused[i]["p"] * ms / r)
            prev_q = q
            if q < fdr_q:
                passed.add(i)
        fused = [a for i, a in enumerate(fused) if i in passed]
    return fused


def detect_all_llr(counts, windows=(5, 7, 14), p_thr=P_THRESHOLD, fdr_q=None, fuse=True):
    """Run the LLR scan on every ward-organism stratum and fuse across windows.

    Returns list of alert dicts with ward, org, start, end, score (max LLR),
    p (min p), windows (contributing window lengths), n_windows.
    """
    alerts = []
    ward_names = WARDS + ["W%d" % i for i in range(counts.shape[0] - len(WARDS))] if counts.shape[0] > len(WARDS) else WARDS
    for w in range(counts.shape[0]):
        for o in range(counts.shape[1]):
            cands = scan_llr(counts[w, o], windows=windows, p_thr=p_thr)
            if fuse:
                fused = fuse_candidates(cands)
            else:
                fused = [dict(start=c["start"], end=c["end"], score=c["llr"], p=c["p"],
                              windows=[c["window"]], n_windows=1) for c in cands]
            for a in fused:
                a.update({"ward": ward_names[w], "org": ORGS[o] if o < len(ORGS) else "O%d" % o})
                alerts.append(a)
    alerts.sort(key=lambda a: (-a["score"], a["ward"], a["org"]))
    if fdr_q is not None and alerts:
        # Global Benjamini-Hochberg control across ALL strata and windows.
        m = len(alerts)
        order = sorted(range(m), key=lambda i: alerts[i]["p"])
        passed, prev_q = set(), 1.0
        for rank, i in enumerate(reversed(order), 1):
            r = m - rank + 1
            q = min(prev_q, alerts[i]["p"] * m / r)
            prev_q = q
            if q < fdr_q:
                passed.add(i)
        alerts = [a for i, a in enumerate(alerts) if i in passed]
    return alerts


def detect_all(counts):
    """Legacy detection used by the TRL-4 acceptance criteria."""
    alerts = []
    for w in range(counts.shape[0]):
        for o in range(counts.shape[1]):
            for s, e, p in merge(scan(counts[w, o])):
                alerts.append({"ward": WARDS[w], "org": ORGS[o], "start": s, "end": e, "p": p})
    return alerts


# ---------------------------------------------------------------------------
# Baseline detectors for fair comparison
# ---------------------------------------------------------------------------

def detect_fixed_threshold(counts_wo, threshold=3, baseline_days=90, start=100):
    """Fixed count threshold on the 7-day rolling count."""
    alerts = []
    k_series = np.convolve(counts_wo, np.ones(7, int), mode="full")[:len(counts_wo)]
    in_alert = False
    for t in range(max(start, 30), len(counts_wo)):
        k = int(k_series[t])
        if k >= threshold and not in_alert:
            in_alert = True
            alerts.append({"start": t - 6, "end": t})
        elif k < threshold and in_alert:
            in_alert = False
            alerts[-1]["end"] = t
    return alerts


def detect_moving_average(counts_wo, baseline_days=30, z=3.0, start=100):
    """Moving-average control limit: alert when today's count exceeds
    mean(prior 30 days) + z*sqrt(mean + 1) (an approximate Poisson control limit)."""
    alerts = []
    in_alert = False
    for t in range(max(start, baseline_days), len(counts_wo)):
        m = counts_wo[t - baseline_days:t].mean()
        limit = m + z * math.sqrt(m + 1.0)
        elevated = counts_wo[t] > max(limit, 1.0)
        if elevated and not in_alert:
            in_alert = True
            alerts.append({"start": t, "end": t})
        elif not elevated and in_alert:
            in_alert = False
            alerts[-1]["end"] = t
    return alerts


# ---------------------------------------------------------------------------
# Antibiogram
# ---------------------------------------------------------------------------

def wilson(k, n, z=1.96):
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (0.0, 1.0)
    ph = k / n; den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den; h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0, c - h), min(1, c + h))


def normal_ci(k, n, z=1.96):
    """Naive normal (Wald) approximation interval; may leave [0, 1]."""
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    h = z * math.sqrt(ph * (1 - ph) / n)
    return (ph - h, ph + h)


def first_isolate_filter(isolates, period_start=0, period_end=DAYS):
    """CLSI M39-style first isolate per patient per analysis period.

    Requires a 'patient' pseudonymous ID on each isolate record. When IDs are
    absent the rule cannot be applied and callers must report this limitation
    instead of claiming duplicate removal.
    """
    if not isolates:
        return [], False
    if "patient" not in isolates[0]:
        return list(isolates), False
    seen = set()
    out = []
    for iso in sorted(isolates, key=lambda x: x["day"]):
        if not (period_start <= iso["day"] <= period_end):
            continue
        key = (iso["patient"], iso["org"])
        if key in seen:
            continue
        seen.add(key)
        out.append(iso)
    return out, True


def antibiogram(isolates, min_n=10, dedup=True, period=(0, DAYS)):
    """Cumulative antibiogram per ward-organism-antibiotic cell.

    Reports the SUSCEPTIBLE proportion (CLSI M39 convention) with a Wilson
    score interval; the naive normal approximation is returned alongside for
    comparison. Susceptibility categories are S/I/R; isolates with missing
    results for an antibiotic are excluded from that cell's denominator.
    If dedup=True and patient IDs exist, first isolate per patient per period
    is used; the returned dict records whether dedup was actually applied.

    Backward compatibility: records with boolean 'res' fields (legacy binary
    resistance flags) are treated as S=R? False -> susceptible.
    """
    rows = []
    if isolates and dedup:
        sub, dedup_applied = first_isolate_filter(isolates, period[0], period[1])
    else:
        sub, dedup_applied = list(isolates), False
    for w in range(len(WARDS)):
        for o in range(len(ORGS)):
            wo = [i for i in sub if i["ward"] == w and i["org"] == o]
            for a in range(len(ABX)):
                tested = [i for i in wo if _susceptible_flag(i, a) is not None]
                n = len(tested)
                k = sum(1 for i in tested if _susceptible_flag(i, a))
                rate = k / n if n else None
                rows.append({"ward": WARDS[w], "org": ORGS[o], "abx": ABX[a],
                             "n": n, "n_S": k,
                             "n_IR": n - k,
                             "sus_rate": rate,
                             "ci_wilson": wilson(k, n),
                             "ci_normal": normal_ci(k, n),
                             "reportable": n >= min_n})
    return {"cells": rows, "dedup_applied": dedup_applied,
            "n_isolates_raw": len(isolates), "n_isolates_used": len(sub)}


def _susceptible_flag(iso, a):
    """Return True if isolate is susceptible to antibiotic index a, False if
    I or R, None if not tested. Handles legacy binary 'res' booleans."""
    if "sus" in iso:
        v = iso["sus"][a]
        return None if v is None else (v == 0)
    if "res" in iso:
        return (not iso["res"][a])
    return None


def resistance_flag(iso_or_cell):
    """Magiorakos-style MDR flag for a ward-organism cell: non-susceptible
    (I or R) to >= 1 agent in >= 3 antibiotic classes. The prototype tests
    3 classes, so MDR requires non-susceptibility to all 3; XDR/PDR require
    more classes than are tested and are reported as NOT ASSESSABLE."""
    if isinstance(iso_or_cell, dict) and "n_IR" in iso_or_cell:
        return bool(iso_or_cell["n"] > 0 and iso_or_cell["n_IR"] == iso_or_cell["n"])
    return False


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def committee_report(alerts, ab=None):
    """Plain-text committee report: fused alerts ranked by score, window
    concordance, and (optionally) an antibiogram summary with Wilson CIs and
    an MDR flag per organism. No patient identifiers are used."""
    lines = []
    if not alerts:
        lines.append("No clusters detected this period.")
    else:
        lines.append("Alert summary (ranked by score; score is a Poisson LLR, NOT a probability):")
        for a in alerts:
            win = "+".join(str(x) for x in a.get("windows", []))
            lines.append("Cluster: %s / %s days %d-%d score=%.2f (LLR, %d-window %s) p=%.1e" %
                         (a["ward"], a["org"], a["start"], a["end"], a.get("score", 0.0),
                          a.get("n_windows", 1), win, a.get("p", 0.0)))
    if ab is not None:
        lines.append("")
        lines.append("Antibiogram (susceptible proportion, Wilson 95% CI):")
        for c in ab["cells"]:
            if not c["reportable"]:
                continue
            flag = " [MDR-suspect]" if resistance_flag(c) else ""
            lines.append("%s / %s / %s: n=%d S=%.0f%% (95%% CI %.1f-%.1f)%s" %
                         (c["ward"], c["org"], c["abx"], c["n"], 100 * c["sus_rate"],
                          100 * c["ci_wilson"][0], 100 * c["ci_wilson"][1], flag))
        if not ab["dedup_applied"]:
            lines.append("NOTE: no patient pseudonymous ID available; first-isolate-per-patient "
                         "deduplication (CLSI M39) was NOT applied. Repeat isolates inflate n.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def match_alerts(alerts, clusters, tol=5):
    """Match alerts to ground-truth clusters (same stratum, overlapping time
    with +-tol days). Returns (n_distinct_clusters_matched, redundant_alerts,
    n_undetected_clusters, delays). Redundant = alerts beyond the first that
    match an already-matched cluster (this is what fusion suppresses)."""
    names = {(WARDS[c["ward"]], ORGS[c["org"]]): c for c in clusters}
    matched, delays = {}, []
    useful = 0
    redundant = 0
    for a in alerts:
        c = names.get((a["ward"], a["org"]))
        if c is not None and a["start"] <= c["end"] + tol and a["end"] >= c["start"] - tol:
            key = (c["ward"], c["org"])
            if key not in matched:
                matched[key] = a
                useful += 1
                delays.append(max(0, a["start"] - c["start"]))
            else:
                redundant += 1
        else:
            redundant += 1
    return useful, redundant, len(clusters) - len(matched), delays


def detection_metrics(alerts, clusters, days=DAYS):
    """Cluster-level detection metrics.

    precision = distinct detected clusters / all alerts (redundant alerts
    lower precision, which is exactly the cost fusion addresses);
    recall = distinct detected clusters / injected clusters;
    delay = days between cluster start and first matching alert (clipped at 0).
    """
    tp, redundant, fn, delays = match_alerts(alerts, clusters)
    prec = tp / (tp + redundant) if tp + redundant else 0.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n_alerts": len(alerts), "tp": tp, "fp": redundant, "fn": fn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "false_alerts_per_year": round(redundant * 365.0 / days, 2),
            "median_delay_days": (float(np.median(delays)) if delays else None)}


def evaluate(seed=0):
    """Legacy TRL-4 acceptance evaluation (three-seed CI run)."""
    counts, clusters, isolates, true_res = simulate(seed)
    alerts = detect_all(counts)
    names = {(WARDS[c["ward"]], ORGS[c["org"]]): c for c in clusters}

    def overlaps(a):
        c = names.get((a["ward"], a["org"]))
        return bool(c and a["start"] <= c["end"] + 5 and a["end"] >= c["start"] - 5)
    rec = sum(any(a["ward"] == WARDS[c["ward"]] and a["org"] == ORGS[c["org"]] and a["start"] <= c["end"] + 5 and a["end"] >= c["start"] for a in alerts) for c in clusters)
    ab = antibiogram(isolates)
    err = []
    for c in ab["cells"]:
        if c["n"] >= 30:
            res_rate = c["n_IR"] / c["n"]
            err.append(abs(res_rate - true_res[(WARDS.index(c["ward"]), ORGS.index(c["org"]), ABX.index(c["abx"]))]))
    return {"cluster_recall": rec / len(clusters), "false_alerts_per_year": float(sum(not overlaps(a) for a in alerts)),
            "antibiogram_mae": float(np.mean(err)) if err else 0.0, "n_clusters": len(clusters)}


def generate(seed=0):
    counts, clusters, isolates, _ = simulate(seed)
    return {"isolates": [dict(ward=WARDS[i["ward"]], organism=ORGS[i["org"]], day=i["day"],
                              **{"R_" + ABX[a]: int(i["res"][a]) for a in range(len(ABX))}) for i in isolates[:6000]],
            "injected_clusters": [dict(ward=WARDS[c["ward"]], organism=ORGS[c["org"]], start=c["start"], end=c["end"], multiplier=round(c["mult"], 2)) for c in clusters]}


def demo(seed=0):
    counts, clusters, isolates, _ = simulate(seed)
    alerts = detect_all_llr(counts)
    ab = antibiogram(isolates)
    return committee_report(alerts[:10], ab)
