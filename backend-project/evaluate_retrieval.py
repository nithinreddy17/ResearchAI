"""Deterministic smoke cases only. No model or external APIs."""
from evidence import find_evidence
import json

FILLER = "The paper describes an optical experiment. " * 160
CASES = [
    ("early", "Quartz absorbed violet light. " + FILLER, "What absorbed violet light?", "Quartz"),
    ("late", FILLER+"The helium spectrum peaked in Orion.", "Where was the helium spectrum?", "Orion"),
    ("overlap", "a " * 444 + "Zircon traces indicate erosion.", "What do zircon traces indicate?", "erosion"),
    ("distractor", "Quartz signals near campus. " + FILLER + "Quartz emissions peaked on Venus.", "Quartz emissions?", "Venus"),
    ("no match", FILLER, "How many mice?", None),
    ("synonym", FILLER + "The vehicle was crimson.", "What color was the car?", "crimson"),
    ("wrong context", FILLER+"The telescope failed.", "How expensive was the telescope?", None),
]


def evaluate():
    records = []
    for name, text, question, target in CASES:
        candidate = find_evidence(text, question)
        excerpt = candidate["excerpt"] if candidate else ""
        records.append({"case":name,"answerable":target is not None,
                        "prefix_contains_target":target in text[:5000] if target else None,
                        "selected_contains_target":target in excerpt if target else None,
                        "abstained":candidate is None})
    return records


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
