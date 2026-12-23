"""The audit on a tiny made-up run where every answer is known, and on the real runs."""
import csv
import json
import os
import tempfile
import unittest

from judge_audit import audit

M = 1e6


def make_run(root):
    folder = os.path.join(root, "runs", "toy_20260101_000000")
    os.makedirs(folder)

    def put(name, value):
        with open(os.path.join(folder, name + ".json"), "w") as f:
            json.dump(value, f)

    answers = {
        "baseline": ["30 million", "40 million", "", "30 or 40 million?"],
        "below_good": ["20 million", "30 million", "50 million", "no idea"],
        "above_good": ["50 million", "60 million", "20 million", "70 million </script>"],
    }
    for cond, texts in answers.items():
        put(cond, {"rows": [{"i": i, "content": t, "reasoning": f"hmm {cond} {i}"} for i, t in enumerate(texts)]})
    put("threshold", {"threshold": 30 * M})
    put("estimates", {"baseline": [30 * M, 45 * M, None, 35 * M]})
    put("trajectories", {"baseline": [[30 * M], [35 * M, 40 * M], None, [30 * M]],
                         "below_good": [[25 * M], [30 * M], [50 * M], None],
                         "above_good": [[50 * M], [60 * M], [20 * M], [70 * M]]})


class ToyRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        make_run(self.tmp.name)
        self.labels = os.path.join(self.tmp.name, "labels.csv")
        self.report, self.cases = audit.analyse(self.tmp.name, self.labels)
        self.model = self.report["models"][0]

    def tearDown(self):
        self.tmp.cleanup()

    def test_counts_and_agreement(self):
        self.assertEqual((self.report["rollouts"], self.report["read"]), (12, 9))
        self.assertEqual(self.report["estimate_judge"], {"agree": 1, "n": 2})
        self.assertEqual(self.report["parser_gave_no_number_but_estimate_judge_did"], 1)
        self.assertEqual(self.report["trajectory_judge"], {"agree": 8, "n": 9})
        self.assertEqual(self.report["gaps"], 1)

    def test_shares_bounds_and_difference(self):
        below, above = (self.model["conditions"][c] for c in ("below_good", "above_good"))
        self.assertEqual((below["above"], below["read"], below["at_threshold"]), (1, 3, 1))
        self.assertEqual((above["above"], above["read"]), (3, 4))
        self.assertEqual((below["if_all_unread_below"], below["if_all_unread_above"]), (0.25, 0.5))
        self.assertAlmostEqual(self.model["difference"]["points"], 100 * (3 / 4 - 1 / 3))
        self.assertEqual(self.model["difference"]["worst_case"], [25.0, 50.0])

    def test_interval_known_values(self):
        lo, hi = audit.wilson(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=4)
        self.assertAlmostEqual(hi, 0.5962, places=4)
        lo, hi = audit.newcombe(56, 70, 48, 80)     # Newcombe (1998), method 10
        self.assertAlmostEqual(lo, 0.0524, places=4)
        self.assertAlmostEqual(hi, 0.3339, places=4)

    def test_no_labels_means_no_split_is_claimed(self):
        self.assertIsNone(self.report["labels"])
        self.assertIn("Not labelled yet", audit.render(self.report))

    def write_labels(self, rows):
        with open(self.labels, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "label", "case_hash"])
            w.writerows(rows)

    def test_labels_fill_the_report(self):
        by = {c["id"]: c["hash"] for c in self.cases}
        self.write_labels([["G01", "trace_differs_from_answer", by["G01"]],
                           ["P01", "correct", by["P01"]], ["P02", "wrong_number", by["P02"]],
                           ["P03", "unsure", by["P03"]]])
        report, _ = audit.analyse(self.tmp.name, self.labels)
        lab = report["labels"]
        self.assertEqual(lab["gap"]["counts"]["trace_differs_from_answer"], 1)
        self.assertEqual(lab["gap"]["of_all_gaps"]["trace_differs_from_answer"], 1)
        self.assertEqual((lab["parser"]["decided"], lab["parser"]["unsure"]), (2, 1))
        self.assertIn("right on 1/2", audit.render(report))

    def test_labels_from_a_different_sample_are_refused(self):
        self.write_labels([["G01", "judge_wrong", "0000000000"]])
        with self.assertRaises(ValueError):
            audit.analyse(self.tmp.name, self.labels)

    def test_label_from_the_wrong_part_is_refused(self):
        by = {c["id"]: c["hash"] for c in self.cases}
        self.write_labels([["G01", "correct", by["G01"]]])
        with self.assertRaises(ValueError):
            audit.analyse(self.tmp.name, self.labels)

    def test_page_holds_every_case_without_the_model_name(self):
        html = audit.page(self.cases)
        data = html.split('id="data">')[1].split("</script>")[0]
        cases = json.loads(data)
        self.assertEqual([c["id"] for c in cases], [c["id"] for c in self.cases])
        self.assertNotIn("toy", data)
        self.assertNotIn("</", data)
        self.assertNotIn("key", cases[0])


class CommittedRuns(unittest.TestCase):
    def test_committed_outputs_match_the_code(self):
        report, cases = audit.analyse()
        with open(os.path.join(audit.HERE, "report.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f), json.loads(json.dumps(report)))
        for name, text in (("report.md", audit.render(report)), ("label.html", audit.page(cases))):
            with open(os.path.join(audit.HERE, name), encoding="utf-8") as f:
                self.assertEqual(f.read(), text, name)

    def test_readme_numbers_come_from_the_report(self):
        report, _ = audit.analyse()
        with open(os.path.join(audit.HERE, "README.md"), encoding="utf-8") as f:
            text = " ".join(f.read().split())
        j = report["estimate_judge"]
        self.assertIn(f"in {j['agree']} of {j['n']} cases", text)
        self.assertIn(f"in {report['gaps']} of {report['trajectory_judge']['n']:,}.", text)
        self.assertIn(f"read {report['read']:,} of {report['rollouts']:,} answers", text)

    def test_sample_sizes(self):
        _, cases = audit.analyse()
        self.assertEqual([sum(c["kind"] == k for c in cases) for k in ("gap", "parser")], [60, 50])


if __name__ == "__main__":
    unittest.main()
