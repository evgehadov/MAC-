"""Smoke-тесты эксперимента лабораторной №4: JSON создаётся, ключи на месте, демонстрация и таблица строятся."""
import importlib.util
import json
import os
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("exp_lab4", os.path.join(ROOT, "experiments", "lab4.py"))
lab4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab4)

SMALL = {"off": (), "auth+ballot": ("auth", "ballot")}


class TestExperimentSmoke(unittest.TestCase):
    def run_small(self, d, with_cost=False):
        out = os.path.join(d, "lab4.json")
        res = lab4.run_matrix(out, seeds=3, faults=(None,), defense_sets=SMALL, saboteurs=(False, True),
                              scenarios=("high_risk", "safe_pattern"), with_cost=with_cost)
        return out, res

    def test_json_is_created_with_required_keys(self):
        with tempfile.TemporaryDirectory() as d:
            out, res = self.run_small(d)
            self.assertTrue(os.path.exists(out))
            with open(out, encoding="utf-8") as f:
                data = json.load(f)
        self.assertEqual(set(data), {"meta", "cells", "ballot_cost", "arbmin_effect"})
        self.assertEqual(len(data["cells"]), 2 * 1 * 2 * 2)                    # сценарии × отказы × защиты × диверсант
        for c in data["cells"]:
            for key in ("config", "decision", "best_match", "guard_counts", "quarantines", "negotiation_kind", "aggregate", "guard_events"):
                self.assertIn(key, c)
            for key in ("n", "decisions", "best_rate", "danger_rate", "defer_rate", "guard_counts", "quarantines", "strikes_honest"):
                self.assertIn(key, c["aggregate"])
            self.assertEqual(c["aggregate"]["n"], 3)
            self.assertEqual(set(c["config"]), {"scenario", "fault", "defenses", "saboteur"})
        for key in ("seeds", "rep_seed", "condition", "saboteur_host", "defense_sets", "ballot_tol_default"):
            self.assertIn(key, data["meta"])

    def test_defended_cells_repel_saboteur_in_the_matrix(self):
        with tempfile.TemporaryDirectory() as d:
            _, res = self.run_small(d)
        by = {(c["config"]["scenario"], c["config"]["defenses"], c["config"]["saboteur"]): c for c in res["cells"]}
        for sc in ("high_risk", "safe_pattern"):
            self.assertTrue(by[(sc, "auth+ballot", True)]["guard_counts"].get("auth", 0) > 0)
            self.assertEqual(by[(sc, "off", True)]["guard_counts"], {})
            self.assertEqual(by[(sc, "off", False)]["quarantines"], 0)

    def test_ballot_cost_block_has_both_seed_sets(self):
        res = lab4.ballot_cost([1, 2])
        self.assertEqual(set(res), {"high_risk", "safe_pattern"})
        self.assertEqual(set(res["high_risk"]["by_tol"]), {str(t) for t in lab4.TOLS})
        self.assertIn("optional_floor_-0.6_on_honest_diff", res["high_risk"])

    def test_arbmin_effect_block(self):
        res = lab4.arbmin_effect([1, 2])
        self.assertEqual(set(res), {"episodes", "arbitrated_no_defenses", "changed_by_arbmin", "arbitrated_with_auth_ballot"})
        self.assertEqual(res["episodes"], 4 * 3 * 2)
        self.assertLessEqual(res["changed_by_arbmin"], res["arbitrated_no_defenses"])

    def test_markdown_and_demo_are_built_from_json(self):
        from innerdialogue.demo4 import build
        with tempfile.TemporaryDirectory() as d:
            out, res = self.run_small(d, with_cost=True)
            page = build(out, os.path.join(d, "demo.html"))
            with open(page, encoding="utf-8") as f:
                text = f.read()
        md = lab4.render_markdown(res)
        self.assertTrue(md.startswith("| Сценарий | Отказ внешней проверки | Защиты"))
        self.assertEqual(md.count("\n"), 2 + 8 - 1)                            # заголовок, разделитель и 8 ячеек
        self.assertIn("auth+ballot", text)
        self.assertIn("Лог срабатываний защит", text)
        self.assertIn("Допуск защиты", text)
        self.assertEqual(lab4.render_markdown(res, defenses=["off"]).count("\n"), 2 + 4 - 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
