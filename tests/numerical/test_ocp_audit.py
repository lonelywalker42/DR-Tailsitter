"""Independent candidate audit, using an archived reference and negative controls."""
import json
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from dr_tailsitter.aircraft.physics import PhysicsQuery
from experiments.config import make_physics, make_demand, make_ocp_config
from dr_tailsitter.ocp.audit import audit_candidate, independent_audit_times, dense_physical_audit, task_contract_audit
from dr_tailsitter.ocp.transcription import DirectTranscription
from dr_tailsitter.ocp.verification import acceptance

ROOT = Path(__file__).resolve().parents[2]


class IndependentAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run = json.loads((ROOT / "configs/studies/reference_ocp/20261102-sampled-bounds-80N.json").read_text())
        data = json.loads((ROOT / run["model_config"]).read_text())
        data["physics"].update(run["physics_overrides"])
        case = json.loads((ROOT / "docs/data/reference_ocp/20261102-sampled-bounds-80N/forward_Jt_T0_6.json").read_text())
        stage = case["stages"][-1]
        cls.p, cls.demand = make_physics(ROOT, data), make_demand(data)
        cls.cfg = replace(make_ocp_config(data), direction=case["case"]["direction"],
                          spline_intervals=stage["intervals"], **run["overrides"])
        cls.q = np.asarray(stage["q"], dtype=float)
        cls.reference = DirectTranscription(cls.p, cls.demand, cls.cfg).reference_from_q(
            cls.q, planner_status="regression", evaluate_inverse=True, metadata={})
        cls.times = independent_audit_times(cls.reference, 33, extra_normalized_times=(.137,))
        cls.h = np.array([s["h_m"] for s in cls.reference.samples_at_times(cls.times, include_inverse=False)])

    def test_independent_grid_and_contract(self):
        self.assertTrue(np.all(np.diff(self.times) > 0))
        self.assertAlmostEqual(self.times[0], 0.)
        self.assertAlmostEqual(self.times[-1], self.reference.Tf_s)
        self.assertLess(np.min(abs(self.times-.137*self.reference.Tf_s)), 1e-10)
        self.assertGreater(len(self.times), len(self.reference.times_s))
        good = task_contract_audit(self.reference, self.cfg, candidate_q=self.q,
                                   reported_objective=self.reference.Tf_s, primary_best=None,
                                   audit_times=self.times, height_values=self.h)
        self.assertTrue(good["passed"], good["checks"])
        wrong = self.q.copy()
        wrong[-2] += .1
        bad = task_contract_audit(self.reference, self.cfg, candidate_q=wrong,
                                  reported_objective=self.reference.Tf_s, primary_best=None,
                                  audit_times=self.times, height_values=self.h)
        self.assertFalse(bad["passed"])
        self.assertFalse(bad["checks"]["candidate_decision_time_s"]["passed"])

    def test_archived_candidate_audit(self):
        report, _ = audit_candidate(self.reference, self.p, self.demand, self.cfg,
                                    candidate_q=self.q, reported_objective=self.reference.Tf_s)
        self.assertTrue(report["passed"], str({k:v for k,v in report.items() if k.endswith("_passed")}))
        self.assertFalse(report["formal_optimality_claim"])

    def test_unknown_inverse_cannot_pass_dense_audit(self):
        with patch.object(self.p, "reference", return_value=PhysicsQuery("numerical_failure")):
            result = dense_physical_audit(self.reference, self.p, count=2, times=self.times[:2])
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["unknown_count"], 2)
        self.assertEqual(result["execution_dynamics"]["status"], "unknown")

    def test_acceptance_does_not_certify_violations(self):
        audit = {"passed": False, "continuous_physical_audit": {"status": "violated", "violated_count": 1},
                 "complete_execution_dynamics_audit": {"status": "passed", "violated_count": 0},
                 "height_task": {"passed": True}, "task_contract": {"passed": True}}
        self.assertFalse(acceptance(audit, {"summary": {"passed": True}}, {"all_certified": True})["passed"])
