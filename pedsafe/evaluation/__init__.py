"""Evaluation for the risk model and the router.

Detection evaluation lives in `pedsafe.detection.evaluate`, next to the model
it measures. This package covers the two harder questions:

    risk_eval     Does the risk score actually predict where crime happens?
    routing_eval  Does the recommended route actually reduce risk, and at
                  what cost in distance?
"""

from .risk_eval import evaluate_risk_model  # noqa: F401
from .routing_eval import evaluate_routing  # noqa: F401

__all__ = ["evaluate_risk_model", "evaluate_routing"]
