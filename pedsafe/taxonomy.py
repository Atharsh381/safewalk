"""
Crime taxonomy and severity model.

This module is the single source of truth for *what classes exist* and *how
dangerous each one is to a pedestrian walking past that spot*. Both the
detection model (which predicts these classes) and the risk engine (which
weights them) import from here, so the two can never drift apart.

--------------------------------------------------------------------------
WHY SEVERITY WEIGHTS ARE NOT ALL 1.0
--------------------------------------------------------------------------
A shoplifting incident inside a shop and a shooting on the pavement are both
"crime", but they mean very different things for someone deciding which street
to walk down at 9pm. If we treat them identically the risk map becomes a
crime-*density* map, not a pedestrian-*danger* map, and the router will detour
around busy retail streets (which are usually the SAFEST places to walk).

So each class carries a severity in [0, 1] answering one specific question:

    "If this event were happening as I walked past, how much would it
     threaten my physical safety as an uninvolved pedestrian?"

These are expert-judgement priors, not measured quantities. They are declared
here explicitly, with rationale, so that a reader of the report can disagree
with a specific number and re-run the system with their own. That is the
honest way to encode a value judgement in a model: make it visible and
tunable rather than burying it in code.
--------------------------------------------------------------------------
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

# The 13 anomaly classes of the UCF-Crime dataset, plus the Normal class.
# Order matters: this list defines the integer label index used by the model.
# Do not reorder without retraining.
# Reduced from the original 14 UCF-Crime classes. Vandalism, Burglary,
# Explosion, Shooting, Assault, and Arson were removed as a deployment
# decision for this Bengaluru instance: these events are rare enough in the
# local deployment context that the detector saw very few real examples of
# them, and keeping them in the taxonomy meant their rarity was doing double
# damage -- both starving the classifier of training signal and diluting the
# already-hard 14-way problem with categories the field data barely contains.
# See CHANGELOG / README for the full rationale and its limitation: a
# genuinely rare-but-catastrophic event (e.g. an actual shooting) would no
# longer be a class this system can recognise or route around.
UCF_CRIME_CLASSES: List[str] = [
    "Abuse",
    "Arrest",
    "Fighting",
    "RoadAccidents",
    "Robbery",
    "Shoplifting",
    "Stealing",
    "Normal",
]

NUM_CLASSES: int = len(UCF_CRIME_CLASSES)

CLASS_TO_INDEX: Dict[str, int] = {c: i for i, c in enumerate(UCF_CRIME_CLASSES)}
INDEX_TO_CLASS: Dict[int, str] = {i: c for i, c in enumerate(UCF_CRIME_CLASSES)}

NORMAL_CLASS: str = "Normal"
NORMAL_INDEX: int = CLASS_TO_INDEX[NORMAL_CLASS]

# The 8-class subset that most Kaggle mirrors of UCF-Crime ship with. Useful
# for a fast first training run before committing to the full 14-way problem.
UCF_CRIME_8_CLASSES: List[str] = [
    "Abuse",
    "Arrest",
    "Arson",
    "Assault",
    "Burglary",
    "Explosion",
    "Fighting",
    "Normal",
]


@dataclass(frozen=True)
class SeverityEntry:
    """One row of the severity rubric."""

    weight: float
    rationale: str


# --------------------------------------------------------------------------
# The severity rubric.
# --------------------------------------------------------------------------
#
# DEPLOYMENT NOTE (Bengaluru): these weights were re-calibrated from the
# original rubric for this deployment. The two substantive changes:
#
#   1. RoadAccidents raised 0.55 -> 0.85, making it the highest-severity
#      class. India has among the world's highest pedestrian road-fatality
#      rates, and for a person actually walking, traffic is plausibly a
#      greater threat than a crime they are not the target of. This follows
#      the rubric's own stated purpose -- pedestrian SAFETY, not crime
#      avoidance.
#   2. Stealing raised 0.35 -> 0.50 (snatching-type theft is common locally
#      and does involve pedestrians), and Abuse lowered 0.80 -> 0.60 (UCF
#      Abuse footage is largely domestic and less likely to spill onto a
#      passer-by). Both were kept on the correct side of the rubric's core
#      ordering principle: violence against people still outranks property
#      crime.
#
# These remain declared judgments, not measurements. See LIMITATIONS.
#
SEVERITY_RUBRIC: Dict[str, SeverityEntry] = {
    "RoadAccidents": SeverityEntry(
        0.85,
        "The leading cause of pedestrian death in this deployment context. "
        "Weighted highest because the system's stated purpose is pedestrian "
        "SAFETY, not crime avoidance -- a person walking is more likely to "
        "be killed by traffic here than by any offence in this taxonomy. "
        "Set this to 0.0 if you want a pure crime-risk model.",
    ),
    "Robbery": SeverityEntry(
        0.80,
        "Violence or threat of violence used against a person, and it "
        "specifically targets pedestrians. The highest-weighted offence "
        "class, just below traffic.",
    ),
    "Fighting": SeverityEntry(
        0.65,
        "Public violence, but typically between consenting participants. "
        "Dangerous to be near, less likely to target a passer-by.",
    ),
    "Abuse": SeverityEntry(
        0.60,
        "Sustained physical violence against a person, but in this dataset "
        "largely domestic and therefore less likely to spill onto a "
        "passer-by. Lowered from the original 0.80 on that basis, but kept "
        "above all property crime: violence against people still outranks "
        "theft.",
    ),
    "Stealing": SeverityEntry(
        0.50,
        "Theft without direct confrontation. Raised from the original 0.35 "
        "because snatching-type theft in this deployment context does "
        "involve pedestrians directly, but deliberately kept below every "
        "violent class.",
    ),
    "Shoplifting": SeverityEntry(
        0.30,
        "Occurs indoors, inside a commercial premises, and poses essentially "
        "no threat to someone on the pavement outside. Kept low, and above "
        "zero only as a weak disorder signal.",
    ),
    "Arrest": SeverityEntry(
        0.20,
        "AMBIGUOUS CLASS. An arrest is a police *response* to crime, not a "
        "crime. It is evidence that offences occur here, but it is also "
        "evidence of active policing, which reduces risk. The low weight "
        "reflects this genuine tension. See LIMITATIONS in README.",
    ),
    "Normal": SeverityEntry(
        0.00,
        "No incident. Contributes zero risk by construction.",
    ),
}

# Flat lookup used by the risk engine on the hot path.
SEVERITY_WEIGHTS: Dict[str, float] = {
    name: entry.weight for name, entry in SEVERITY_RUBRIC.items()
}

# Any class we do not recognise gets this. Chosen as the midpoint of the
# non-zero range so that an unknown class is neither ignored nor panicked over.
DEFAULT_SEVERITY: float = 0.50


def severity_of(class_name: str) -> float:
    """Return the pedestrian-severity weight of a class name in [0, 1]."""
    return SEVERITY_WEIGHTS.get(class_name, DEFAULT_SEVERITY)


def is_crime(class_name: str) -> bool:
    """True for every class except Normal."""
    return class_name != NORMAL_CLASS


def rubric_as_rows() -> List[tuple]:
    """Rubric as (class, weight, rationale) rows sorted by descending weight.

    Used to auto-generate the severity table in the report so the document
    can never disagree with the code.
    """
    rows = [(name, e.weight, e.rationale) for name, e in SEVERITY_RUBRIC.items()]
    rows.sort(key=lambda r: (-r[1], r[0]))
    return rows


def validate_taxonomy() -> None:
    """Fail loudly if the taxonomy and the rubric ever fall out of sync."""
    missing = set(UCF_CRIME_CLASSES) - set(SEVERITY_RUBRIC)
    if missing:
        raise ValueError(f"Classes without a severity weight: {sorted(missing)}")
    extra = set(SEVERITY_RUBRIC) - set(UCF_CRIME_CLASSES)
    if extra:
        raise ValueError(f"Severity weights for unknown classes: {sorted(extra)}")
    for name, entry in SEVERITY_RUBRIC.items():
        if not 0.0 <= entry.weight <= 1.0:
            raise ValueError(f"Severity for {name} is outside [0, 1]: {entry.weight}")
    if SEVERITY_WEIGHTS[NORMAL_CLASS] != 0.0:
        raise ValueError("Normal must have severity exactly 0.0")


validate_taxonomy()
