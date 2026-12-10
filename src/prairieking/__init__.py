"""Local Prairie King observation and control; importing the package starts nothing."""

from pathlib import Path
import sys


SURVIVAL_SELECTION = "same-seed-deathless-v1"


def has_survival_selection(document):
    evaluation = document.get("evaluation")
    return isinstance(evaluation, dict) and evaluation.get("selection") == SURVIVAL_SELECTION


def resource_path(*parts):
    if getattr(sys, "frozen", False):
        root = Path(sys._MEIPASS)
    else:
        root = Path(__file__).resolve().parents[2]
    return root.joinpath(*parts)
