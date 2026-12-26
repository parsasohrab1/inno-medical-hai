import unittest
import numpy as np
from inno_medical_hai import core


class TestHai(unittest.TestCase):
    def test_poisson_tail(self):
        self.assertAlmostEqual(core.poisson_sf(1, 2.0), 1 - np.exp(-2.0), places=6)
        self.assertEqual(core.poisson_sf(0, 3.0), 1.0)
        self.assertLess(core.poisson_sf(15, 2.0), 1e-8)

    def test_quiet_series_no_alert(self):
        rng = np.random.default_rng(0)
        self.assertEqual(core.merge(core.scan(rng.poisson(0.2, 365))), [])

    def test_injected_burst_detected(self):
        rng = np.random.default_rng(1)
        s = rng.poisson(0.2, 365); s[200:212] += 3
        al = core.merge(core.scan(s))
        self.assertTrue(any(a <= 211 and b >= 200 for a, b, _ in al))

    def test_merge_adjacent(self):
        self.assertEqual(len(core.merge([(1, 5, .1), (6, 9, .2), (50, 55, .1)])), 2)

    def test_wilson_bounds(self):
        lo, hi = core.wilson(5, 10)
        self.assertTrue(0 <= lo < 0.5 < hi <= 1)
        self.assertEqual(core.wilson(0, 0), (0.0, 1.0))

    def test_wilson_stays_in_range_normal_may_not(self):
        lo_n, hi_n = core.normal_ci(0, 5)
        self.assertEqual(lo_n, 0.0)
        lo_w, hi_w = core.wilson(0, 5)
        self.assertEqual(lo_w, 0.0)
        # normal upper bound exceeds 1 for near-perfect small samples; Wilson does not
        self.assertGreater(core.normal_ci(9, 10)[1], 1.0)
        self.assertLessEqual(core.wilson(9, 10)[1], 1.0)

    def test_llr_nonnegative_and_zero_below_expected(self):
        self.assertEqual(core.poisson_llr(3, 5.0), 0.0)
        self.assertAlmostEqual(core.poisson_llr(10, 5.0), 10 * np.log(2) - 5, places=10)

    def test_scan_llr_detects_burst(self):
        rng = np.random.default_rng(1)
        s = rng.poisson(0.2, 365); s[200:212] += 3
        cands = core.scan_llr(s)
        self.assertTrue(cands)
        c = [x for x in cands if x["start"] <= 211 and x["end"] >= 200]
        self.assertTrue(c)
        self.assertGreater(c[0]["llr"], 0)
        self.assertIn("p", c[0])

    def test_fusion_records_window_concordance(self):
        # same burst flagged by all three windows
        s = np.zeros(365, int); s[200:212] = 6
        cands = core.scan_llr(s, baseline_days=90)
        fused = core.fuse_candidates(cands)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["n_windows"], 3)
        self.assertGreaterEqual(fused[0]["score"], 0)

    def test_fusion_collapses_overlapping_windows(self):
        cands = [
            {"start": 100, "end": 110, "window": 5, "k": 10, "mu": 1.0, "llr": 8.0, "p": 1e-5},
            {"start": 101, "end": 111, "window": 7, "k": 12, "mu": 1.4, "llr": 9.0, "p": 1e-6},
            {"start": 300, "end": 305, "window": 5, "k": 8, "mu": 1.0, "llr": 5.0, "p": 1e-4},
        ]
        fused = core.fuse_candidates(cands)
        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0]["score"], 9.0)
        self.assertEqual(sorted(fused[0]["windows"]), [5, 7])
        self.assertEqual(fused[0]["n_windows"], 2)

    def test_fdr_filters(self):
        cands = [
            {"start": 100, "end": 110, "window": 5, "k": 10, "mu": 1.0, "llr": 8.0, "p": 1e-3},
            {"start": 200, "end": 210, "window": 7, "k": 12, "mu": 1.4, "llr": 9.0, "p": 1e-9},
        ]
        fused = core.fuse_candidates(cands, gap=200, fdr_q=0.01)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["p"], 1e-9)

    def test_detect_all_llr_shape(self):
        counts, clusters, _, _ = core.simulate_scenario("injected_clusters", seed=0)
        alerts = core.detect_all_llr(counts)
        for a in alerts:
            self.assertIn(a["ward"], core.WARDS)
            self.assertIn(a["org"], core.ORGS)
            self.assertIn("n_windows", a)
            self.assertIn("score", a)

    def test_first_isolate_dedup(self):
        isolates = [
            {"ward": 0, "org": 0, "day": 5, "patient": "P1", "sus": [0, 1, 2]},
            {"ward": 0, "org": 0, "day": 9, "patient": "P1", "sus": [2, 1, 0]},  # repeat, dropped
            {"ward": 0, "org": 0, "day": 10, "patient": "P2", "sus": [0, 0, 0]},
        ]
        out, applied = core.first_isolate_filter(isolates)
        self.assertTrue(applied)
        self.assertEqual(len(out), 2)
        no_pid = [{"ward": 0, "org": 0, "day": 5, "res": [True, False, False]}]
        out2, applied2 = core.first_isolate_filter(no_pid)
        self.assertFalse(applied2)
        self.assertEqual(len(out2), 1)

    def test_antibiogram_sir_and_dedup(self):
        counts, clusters, isolates, _ = core.simulate_scenario("repeated_isolates", seed=0)
        ab = core.antibiogram(isolates, dedup=True)
        self.assertTrue(ab["dedup_applied"])
        self.assertLess(ab["n_isolates_used"], ab["n_isolates_raw"])
        for c in ab["cells"]:
            self.assertLessEqual(c["ci_wilson"][0], c["ci_wilson"][1])
            if c["n"]:
                self.assertLessEqual(c["n_S"] + c["n_IR"], c["n"] + 1e-9)
                self.assertTrue(0 <= c["sus_rate"] <= 1)

    def test_antibiogram_without_patient_ids_reports_limitation(self):
        # legacy binary isolates without 'patient' key
        isolates = [{"ward": 0, "org": 0, "day": 3, "res": [True, False, True]}] * 20
        ab = core.antibiogram(isolates, dedup=True)
        self.assertFalse(ab["dedup_applied"])

    def test_resistance_flag_mdr(self):
        self.assertTrue(core.resistance_flag({"n": 12, "n_IR": 12}))
        self.assertFalse(core.resistance_flag({"n": 12, "n_IR": 3}))

    def test_baselines_run(self):
        rng = np.random.default_rng(1)
        s = rng.poisson(0.2, 365); s[200:212] += 6
        self.assertTrue(core.detect_fixed_threshold(s, threshold=3))
        self.assertTrue(core.detect_moving_average(s, z=3.0))

    def test_scenarios_generate(self):
        for name in ("stable_baseline", "overdispersed", "missing_data",
                     "small_sample", "increased_sampling", "multiple_clusters",
                     "no_cluster_negative", "resistance_shift"):
            counts, clusters, isolates, _ = core.simulate_scenario(name, seed=2)
            self.assertGreaterEqual(int(counts.sum()), 0)
        # no-cluster scenarios produce no ground truth
        for name in ("stable_baseline", "no_cluster_negative"):
            _, clusters, _, _ = core.simulate_scenario(name, seed=2)
            self.assertEqual(len(clusters), 0)

    def test_detection_metrics(self):
        alerts = [{"ward": "ICU", "org": "E.coli", "start": 100, "end": 110}]
        clusters = [{"ward": 0, "org": 0, "start": 102, "end": 112}]
        m = core.detection_metrics(alerts, clusters)
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fp"], 0)
        self.assertEqual(m["fn"], 0)
        self.assertEqual(m["median_delay_days"], 0)


if __name__ == "__main__":
    unittest.main()
