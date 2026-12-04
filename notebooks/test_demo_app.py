"""Tests for the Streamlit demo (issue #46). Run from the repository root:

    python -m unittest discover -s notebooks -p "test_demo_app.py"

The app tests use Streamlit's headless AppTest and are skipped if streamlit isn't installed.
"""

import unittest
from pathlib import Path

import pandas as pd

import contract_scoring as C
import demo_data as D
import risk_rules as R

try:
    from streamlit.testing.v1 import AppTest
except ImportError:      # streamlit is only needed for the demo
    AppTest = None

APP = str(Path(__file__).resolve().parent / "demo_app.py")


class Highlight(unittest.TestCase):
    def test_marks_span_and_escapes_html(self):
        text = "Intro. Licensee may <audit> at any time. End."
        out = D.highlight_html(text, [(7, 38)], context=5)
        self.assertIn("<mark", out)
        self.assertIn("&lt;audit&gt;", out)
        self.assertNotIn("<audit>", out)
        self.assertTrue(out.count("…") >= 1)

    def test_nearby_spans_share_one_excerpt(self):
        text = "a" * 50 + "SPAN1" + "b" * 10 + "SPAN2" + "c" * 50
        out = D.highlight_html(text, [(50, 55), (65, 70)], context=20)
        self.assertEqual(out.count("<mark"), 2)
        self.assertNotIn("<hr", out)

    def test_far_spans_get_separate_excerpts(self):
        text = "x" * 2000
        out = D.highlight_html(text, [(10, 20), (1500, 1510)], context=50)
        self.assertEqual(out.count("<hr"), 1)

    def test_bad_span_fails_loudly(self):
        with self.assertRaises(AssertionError):
            D.highlight_html("short", [(2, 99)])


class CategoryStatus(unittest.TestCase):
    def test_found_missed_and_false_alarm(self):
        pred = pd.DataFrame({"contract_id": ["c", "c"], "category": ["Audit Rights", "Insurance"]})
        gold = pd.DataFrame({"contract_id": ["c", "c"], "category": ["Audit Rights", "Non-Compete"]})
        status = D.category_status("c", pred, gold).set_index("category")["status"]
        self.assertTrue(status["Audit Rights"].startswith("Found, matches"))
        self.assertIn("false alarm", status["Insurance"])
        self.assertTrue(status["Non-Compete"].startswith("Missed"))


class RealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pred, cls.texts, cls.clause_scores, cls.flags, cls.queue, cls.gold = D.load_demo_data()

    def test_covers_all_validation_contracts(self):
        ids = D.read_ids(D.VAL_IDS)
        self.assertEqual(sorted(self.queue["contract_id"]), sorted(ids))
        self.assertEqual(self.queue["rank"].tolist(), list(range(1, len(ids) + 1)))

    def test_queue_follows_contract_triage(self):
        order = {p: i for i, p in enumerate(C.PRIORITIES)}
        keys = list(zip(self.queue["priority"].map(order), -self.queue["risk_points"]))
        self.assertEqual(keys, sorted(keys))
        expected = C.triage(self.clause_scores, self.flags)
        self.assertEqual(self.queue["contract_id"].tolist(), expected["contract_id"].tolist())

    def test_every_clause_has_a_confidence_and_unconfirmed_ones_hide_the_fallback(self):
        self.assertTrue(self.clause_scores["confidence"].between(0, 1).all())
        unconfirmed = self.clause_scores[~self.clause_scores["confirmed"]]
        self.assertTrue(len(unconfirmed))
        self.assertTrue((unconfirmed["evidence_text"] == "").all())
        self.assertTrue(unconfirmed["reasons"].str.contains("no wording|no cap wording").all())

    def test_other_clauses_show_no_fallback_sentence(self):
        fallback = set(self.pred.loc[self.pred["method"] == D.FALLBACK_METHOD, "evidence_text"])
        for cid in self.queue["contract_id"][:10]:
            info = D.other_clauses(self.pred[self.pred["contract_id"] == cid])
            self.assertFalse(set(info["evidence"]) & (fallback - set(self.pred.loc[
                self.pred["method"] != D.FALLBACK_METHOD, "evidence_text"])), cid)
            self.assertTrue(info["confidence"].between(0, 1).all())

    def test_scores_in_range(self):
        scored = self.clause_scores[self.clause_scores["weight"] > 0]
        self.assertTrue(scored["score"].between(1, 5).all())
        self.assertTrue(set(scored["category"]) <= set(R.RULES))

    def test_buckets_follow_risk_rules(self):
        scored = self.clause_scores[self.clause_scores["weight"] > 0]
        self.assertEqual(scored["bucket"].tolist(), [R.risk_bucket(s) for s in scored["score"]])
        self.assertTrue(self.clause_scores.loc[self.clause_scores["category"] == R.CAP, "bucket"].isna().all())
        found = self.queue[self.queue["max_score"] > 0]
        self.assertEqual(found["highest_bucket"].tolist(), [R.risk_bucket(s) for s in found["max_score"]])
        self.assertTrue((self.queue.loc[self.queue["max_score"] == 0, "highest_bucket"] == "None found").all())
        high = self.clause_scores[self.clause_scores["bucket"] == "High"].groupby("contract_id").size()
        expected = self.queue["contract_id"].map(high).fillna(0).astype(int)
        self.assertEqual(self.queue["n_high_clauses"].tolist(), expected.tolist())


class CacheKey(unittest.TestCase):
    def test_fingerprint_covers_every_local_module_the_data_uses(self):
        """The app's cache key must change when any local module behind the cached data changes."""
        import ast

        here = Path(__file__).resolve().parent
        app = ast.parse((here / "demo_app.py").read_text(encoding="utf-8"))
        sources = next(ast.literal_eval(n.value) for n in app.body
                       if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "DATA_SOURCES")
        local, todo = set(), ["demo_data"]
        while todo:   # follow imports between local modules, starting from demo_data
            name = todo.pop()
            if name in local or not (here / f"{name}.py").exists():
                continue
            local.add(name)
            for node in ast.walk(ast.parse((here / f"{name}.py").read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    todo += [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    todo.append(node.module)
        self.assertEqual({f"{m}.py" for m in local}, set(sources))


@unittest.skipIf(AppTest is None, "streamlit not installed")
class App(unittest.TestCase):
    def test_runs_for_every_contract_without_errors(self):
        at = AppTest.from_file(APP, default_timeout=120).run()
        self.assertFalse(at.exception, at.exception)
        n = len(at.sidebar.selectbox[0].options)
        self.assertEqual(n, 82)
        for i in range(n):   # every contract renders, including ones with no risk clauses
            at = at.sidebar.selectbox[0].select_index(i).run()
            self.assertFalse(at.exception, f"contract #{i + 1}: {at.exception}")

    def test_compare_toggle(self):
        at = AppTest.from_file(APP, default_timeout=120).run()
        at = at.sidebar.toggle[0].set_value(True).run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("CUAD expert labels" in m.value for m in at.markdown))

    def test_queue_and_about_tabs(self):
        for view, marker in ((":material/format_list_numbered: Review queue", "Which contracts to open first"),
                             (":material/info: How it works", "Pipeline")):
            at = AppTest.from_file(APP, default_timeout=120)
            at.session_state["view"] = view
            at.run()
            self.assertFalse(at.exception, f"{view}: {at.exception}")
            self.assertTrue(any(marker in m.value for m in at.markdown), view)


if __name__ == "__main__":
    unittest.main()
