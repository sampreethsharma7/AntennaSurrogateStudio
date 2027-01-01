import contextlib
import hashlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from benchmarks import closed_loop_validation as clv


THETA = [-180.0, -90.0, -45.0, 0.0, 45.0, 90.0, 180.0]
SETTINGS = {"P1": 0.0, "PAA_FA_FREQ": 2.25, "sbh": 1.2}


def _design(target, phases, predicted, best_gain=4.0, heldout=1.5):
    return {
        "target_theta_deg": target,
        "phases_deg": dict(zip(("P2", "P3", "P4"), phases)),
        "predicted_pattern_db": list(predicted),
        "best_training_sample": {"gain_at_target_db": best_gain},
        "heldout_rmse_at_target_db": heldout,
    }


def _case():
    return {
        "schema_version": clv.CASE_SCHEMA_VERSION,
        "case_id": "synthetic-case",
        "protocol": {
            "model_inputs": ["P2", "P3", "P4"],
            "model_output": "Gain,Phi=0.0 []",
            "model_settings": dict(SETTINGS),
            "phase_match_tolerance_deg": clv.PHASE_MATCH_TOLERANCE_DEG,
            "front_hemisphere_limit_deg": 90.0,
            "metrics": dict(clv.METRIC_DEFINITIONS),
            "reporting_rule": clv.REPORTING_RULE,
        },
        "theta_deg": list(THETA),
        "designs": [
            _design(45.0, (10.0, 20.0, 30.0), [-20.0, -10.0, 0.0, 5.0, 8.0, -10.0, -20.0]),
            _design(0.0, (-5.5, 0.25, 179.999), [-20.0, -12.0, 2.0, 9.0, 2.0, -12.0, -20.0]),
        ],
    }


SIMULATED_FIRST = [-18.0, -10.0, 1.0, 6.0, 5.0, -12.0, -20.0]
SIMULATED_SECOND = [-20.0, -12.0, 2.0, 7.0, 2.0, -12.0, -20.0]


def _export_text(blocks):
    lines = []
    for number, (parameters, pattern) in enumerate(blocks, start=1):
        settings = "; ".join(f"{name}={value}" for name, value in parameters.items())
        lines.append(f"#Parameters = {{{settings}}}")
        lines.append(f'#"Theta / deg"\t"Gain,Phi=0.0 ({number}) []"')
        lines.append("#-----------------------------------")
        for theta, gain in zip(THETA, pattern, strict=True):
            lines.append(f"{theta:.11f}\t{gain:.12f}")
    return "\n".join(lines) + "\n"


def _parameters(phases, **overrides):
    parameters = {"P1": 0, "P2": phases[0], "P3": phases[1], "P4": phases[2]}
    parameters.update({"PAA_FA_FREQ": 2.25, "sbh": 1.2})
    parameters.update(overrides)
    return parameters


class PatternMetricsTests(unittest.TestCase):
    def test_scores_target_error_rmse_and_peak(self):
        metrics = clv.pattern_metrics(
            THETA,
            [-20.0, -10.0, 0.0, 5.0, 8.0, -10.0, -20.0],
            SIMULATED_FIRST,
            45.0,
        )

        self.assertEqual(metrics["predicted_gain_at_target_db"], 8.0)
        self.assertEqual(metrics["simulated_gain_at_target_db"], 5.0)
        self.assertEqual(metrics["error_at_target_db"], -3.0)
        self.assertAlmostEqual(metrics["rmse_full_pattern_db"], math.sqrt(19 / 7))
        self.assertAlmostEqual(metrics["rmse_front_hemisphere_db"], math.sqrt(3))
        self.assertEqual(metrics["max_abs_error_front_hemisphere_db"], 3.0)
        self.assertEqual(metrics["predicted_peak_theta_deg"], 45.0)
        self.assertEqual(metrics["simulated_peak_theta_deg"], 0.0)
        self.assertEqual(metrics["simulated_peak_gain_db"], 6.0)
        self.assertEqual(metrics["simulated_pointing_error_deg"], -45.0)

    def test_peak_search_ignores_the_back_hemisphere(self):
        simulated = [30.0, -10.0, 1.0, 6.0, 5.0, -12.0, 30.0]

        metrics = clv.pattern_metrics(THETA, simulated, simulated, 0.0)

        self.assertEqual(metrics["simulated_peak_theta_deg"], 0.0)
        self.assertEqual(metrics["rmse_full_pattern_db"], 0.0)

    def test_rejects_patterns_that_cannot_be_compared(self):
        with self.assertRaisesRegex(clv.ClosedLoopError, "share one angle axis"):
            clv.pattern_metrics(THETA, SIMULATED_FIRST[:-1], SIMULATED_FIRST, 0.0)
        with self.assertRaisesRegex(clv.ClosedLoopError, "no point at 20 deg"):
            clv.pattern_metrics(THETA, SIMULATED_FIRST, SIMULATED_FIRST, 20.0)
        with self.assertRaisesRegex(clv.ClosedLoopError, "not finite"):
            clv.pattern_metrics(
                THETA,
                SIMULATED_FIRST,
                [math.nan, *SIMULATED_FIRST[1:]],
                0.0,
            )


class SettingAndRowMatchingTests(unittest.TestCase):
    def test_settings_ignore_the_model_inputs_and_report_real_differences(self):
        observed = {"P1": 0.0, "PAA_FA_FREQ": 2.4, "P2": 99.0, "extra": 1.0}

        mismatches = clv.setting_mismatches(SETTINGS, observed)

        self.assertEqual(
            mismatches,
            [
                {"parameter": "PAA_FA_FREQ", "expected": 2.25, "simulated": 2.4},
                {"parameter": "extra", "expected": None, "simulated": 1.0},
                {"parameter": "sbh", "expected": 1.2, "simulated": None},
            ],
        )
        self.assertEqual(clv.setting_mismatches(SETTINGS, dict(SETTINGS, P3=5.0)), [])

    def test_rows_match_in_any_order_within_the_tolerance(self):
        designs = _case()["designs"]
        rows = [
            {"P2": 0.0, "P3": 0.0, "P4": 0.0},
            {"P2": -5.5, "P3": 0.251, "P4": 179.999},
            {"P2": 10.0, "P3": 20.0, "P4": 30.0},
        ]

        self.assertEqual(clv.match_design_rows(designs, rows), [2, 1])

    def test_missing_and_duplicated_simulations_are_refused(self):
        designs = _case()["designs"]
        first = {"P2": 10.0, "P3": 20.0, "P4": 30.0}
        with self.assertRaisesRegex(clv.ClosedLoopError, "no simulation.*target 0 deg"):
            clv.match_design_rows(designs, [first, {"P2": -5.5, "P3": 0.26, "P4": 179.999}])
        with self.assertRaisesRegex(clv.ClosedLoopError, "2 simulations.*target 45 deg"):
            clv.match_design_rows(designs, [first, dict(first)])


class EvaluateCaseTests(unittest.TestCase):
    def _evaluate(self, case=None, **overrides):
        arguments = {
            "simulated_theta": list(THETA),
            "simulated_inputs": [
                {"P2": -5.5, "P3": 0.25, "P4": 179.999},
                {"P2": 1.0, "P3": 2.0, "P4": 3.0},
                {"P2": 10.0, "P3": 20.0, "P4": 30.0},
            ],
            "simulated_patterns": [SIMULATED_SECOND, SIMULATED_FIRST, SIMULATED_FIRST],
            "simulated_settings": [dict(SETTINGS, P2=1.0)] * 3,
        }
        arguments.update(overrides)
        return clv.evaluate_case(case or _case(), **arguments)

    def test_scores_every_design_and_summarises_without_a_verdict(self):
        result = self._evaluate()

        first, second = result["designs"]
        self.assertEqual(first["target_theta_deg"], 45.0)
        self.assertEqual(first["metrics"]["error_at_target_db"], -3.0)
        self.assertEqual(first["metrics"]["gain_over_best_training_sample_db"], 1.0)
        self.assertEqual(first["simulated_pattern_db"], SIMULATED_FIRST)
        self.assertEqual(second["metrics"]["error_at_target_db"], -2.0)
        self.assertEqual(second["metrics"]["gain_over_best_training_sample_db"], 3.0)
        summary = result["summary"]
        self.assertEqual(summary["designs"], 2)
        self.assertEqual(summary["mean_abs_error_at_target_db"], 2.5)
        self.assertEqual(summary["max_abs_error_at_target_db"], 3.0)
        self.assertEqual(summary["mean_heldout_rmse_at_target_db"], 1.5)
        self.assertEqual(summary["designs_beating_best_training_sample"], 2)
        self.assertEqual(summary["mean_gain_over_best_training_sample_db"], 2.0)
        self.assertEqual(result["unmatched_simulated_rows"], 1)
        self.assertEqual(result["case_sha256"], clv.case_fingerprint(_case()))
        self.assertNotIn("passed", json.dumps(result))

    def test_a_design_that_does_not_beat_the_best_sample_is_counted_as_such(self):
        case = _case()
        case["designs"][0]["best_training_sample"]["gain_at_target_db"] = 5.0

        result = self._evaluate(case)

        self.assertEqual(result["summary"]["designs_beating_best_training_sample"], 1)

    def test_a_different_angle_axis_or_model_setting_is_refused(self):
        with self.assertRaisesRegex(clv.ClosedLoopError, "angle axis"):
            self._evaluate(simulated_theta=[value + 1 for value in THETA])
        with self.assertRaisesRegex(clv.ClosedLoopError, "PAA_FA_FREQ: expected 2.25"):
            self._evaluate(simulated_settings=[dict(SETTINGS, PAA_FA_FREQ=2.4)])

    def test_incomplete_case_files_are_refused(self):
        case = _case()
        del case["designs"][0]["best_training_sample"]
        with self.assertRaisesRegex(clv.ClosedLoopError, "best_training_sample"):
            self._evaluate(case)
        with self.assertRaisesRegex(clv.ClosedLoopError, "schema version"):
            self._evaluate(dict(_case(), schema_version=99))


class ExportComparisonTests(unittest.TestCase):
    def setUp(self):
        test_root = Path(__file__).resolve().parents[1] / ".test_runs"
        test_root.mkdir(exist_ok=True)
        self.temp_dir = tempfile.TemporaryDirectory(dir=test_root)
        self.root = Path(self.temp_dir.name)
        self.export_dir = self.root / "export"
        self.export_dir.mkdir()
        self.case_path = self.root / "case.json"
        self.case_path.write_text(clv.dump_json(_case()) + "\n", encoding="utf-8")

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_export(self, blocks):
        (self.export_dir / "designed_phases_output.txt").write_text(
            _export_text(blocks),
            encoding="utf-8",
        )

    def _run(self, *arguments):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = clv.main(list(arguments))
        return code, output.getvalue()

    def test_a_cst_export_is_read_with_the_studio_parser_and_scored(self):
        self._write_export(
            [
                (_parameters((-5.5, 0.25, 179.999)), SIMULATED_SECOND),
                (_parameters((10, 20, 30)), SIMULATED_FIRST),
            ]
        )

        result = clv.compare_export(_case(), self.export_dir, scratch_dir=self.root)

        self.assertEqual(result["unmatched_simulated_rows"], 0)
        self.assertEqual(
            [item["metrics"]["error_at_target_db"] for item in result["designs"]],
            [-3.0, -2.0],
        )

    def test_the_command_writes_the_json_and_markdown_reports(self):
        self._write_export(
            [
                (_parameters((10, 20, 30)), SIMULATED_FIRST),
                (_parameters((-5.5, 0.25, 179.999)), SIMULATED_SECOND),
            ]
        )
        json_path = self.root / "out" / "result.json"
        markdown_path = self.root / "out" / "result.md"

        code, printed = self._run(
            "compare",
            "--cst-export", str(self.export_dir),
            "--case", str(self.case_path),
            "--json-out", str(json_path),
            "--markdown-out", str(markdown_path),
        )

        self.assertEqual(code, 0, printed)
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["summary"]["designs"], 2)
        report = markdown_path.read_text(encoding="utf-8")
        self.assertIn("| 45 | 8.00 | 5.00 | -3.00 |", report)
        self.assertIn("2 of 2", report)
        self.assertIn(clv.REPORTING_RULE, report)
        self.assertEqual(printed.strip(), report.strip())

    def test_the_command_refuses_an_export_from_a_different_model(self):
        self._write_export(
            [
                (_parameters((10, 20, 30), sbh=1.6), SIMULATED_FIRST),
                (_parameters((-5.5, 0.25, 179.999), sbh=1.6), SIMULATED_SECOND),
            ]
        )

        code, printed = self._run(
            "compare", "--cst-export", str(self.export_dir), "--case", str(self.case_path)
        )

        self.assertEqual(code, 1)
        self.assertIn("sbh: expected 1.2, simulated 1.6", printed)

    def test_the_command_refuses_an_export_that_misses_a_design(self):
        self._write_export([(_parameters((10, 20, 30)), SIMULATED_FIRST)])

        code, printed = self._run(
            "compare", "--cst-export", str(self.export_dir), "--case", str(self.case_path)
        )

        self.assertEqual(code, 1)
        self.assertIn("no simulation at the designed phases for target 0 deg", printed)

    def test_prepare_will_not_replace_a_frozen_case_by_accident(self):
        before = self.case_path.read_bytes()

        code, printed = self._run("prepare", "--case-out", str(self.case_path))

        self.assertEqual(code, 1)
        self.assertIn("already exists", printed)
        self.assertEqual(self.case_path.read_bytes(), before)


class DumpJsonTests(unittest.TestCase):
    def test_output_is_valid_json_with_number_lists_on_one_line(self):
        value = {
            "name": "case",
            "numbers": [1, 2.5, -3.0],
            "nested": [{"flag": True, "none": None, "empty": [], "also": {}}],
        }

        text = clv.dump_json(value)

        self.assertEqual(json.loads(text), value)
        self.assertIn('"numbers": [1, 2.5, -3.0]', text)


class FrozenCaseTests(unittest.TestCase):
    """The committed case is the protocol; it must not drift from the code."""

    @classmethod
    def setUpClass(cls):
        cls.case = json.loads(clv.DEFAULT_CASE_PATH.read_text(encoding="utf-8"))

    def test_the_case_is_complete_and_matches_the_protocol_constants(self):
        clv.validate_case(self.case)
        protocol = self.case["protocol"]

        self.assertEqual(self.case["case_id"], clv.CASE_ID)
        self.assertEqual(protocol["model_inputs"], list(clv.MODEL_INPUTS))
        self.assertEqual(protocol["model_output"], clv.MODEL_OUTPUT)
        self.assertEqual(protocol["surrogate"], clv.SURROGATE)
        self.assertEqual(protocol["target_thetas_deg"], list(clv.TARGET_THETAS_DEG))
        self.assertEqual(protocol["metrics"], clv.METRIC_DEFINITIONS)
        self.assertEqual(protocol["reporting_rule"], clv.REPORTING_RULE)
        self.assertEqual(
            self.case["theta_deg"],
            [float(angle) for angle in range(-180, 181)],
        )
        self.assertEqual(
            [design["target_theta_deg"] for design in self.case["designs"]],
            list(clv.TARGET_THETAS_DEG),
        )

    def test_designed_phases_are_in_bounds_rounded_and_consistent(self):
        theta = self.case["theta_deg"]
        lower, upper = clv.PHASE_BOUNDS_DEG
        for design in self.case["designs"]:
            for name in clv.MODEL_INPUTS:
                phase = design["phases_deg"][name]
                self.assertGreaterEqual(phase, lower)
                self.assertLessEqual(phase, upper)
                self.assertEqual(phase, round(phase, clv.PHASE_DECIMALS))
            index = theta.index(design["target_theta_deg"])
            self.assertEqual(
                design["predicted_gain_at_target_db"],
                design["predicted_pattern_db"][index],
            )
            self.assertGreater(design["heldout_rmse_at_target_db"], 0.0)

    def test_the_phases_file_lists_exactly_the_designed_phases(self):
        lines = clv.DEFAULT_PHASES_PATH.read_text(encoding="utf-8").splitlines()

        self.assertEqual(lines[0].split("\t"), list(clv.MODEL_INPUTS))
        self.assertEqual(
            [[float(value) for value in line.split("\t")] for line in lines[1:]],
            [
                [design["phases_deg"][name] for name in clv.MODEL_INPUTS]
                for design in self.case["designs"]
            ],
        )

    def test_the_case_names_the_bundled_sample_data_it_was_built_from(self):
        source = clv.REPO_ROOT / self.case["protocol"]["dataset"]
        recorded = self.case["protocol"]["dataset_files_sha256"]

        self.assertEqual(sorted(recorded), sorted(path.name for path in source.glob("*.txt")))
        for name, digest in recorded.items():
            self.assertEqual(
                hashlib.sha256((source / name).read_bytes()).hexdigest(),
                digest,
            )


if __name__ == "__main__":
    unittest.main()
