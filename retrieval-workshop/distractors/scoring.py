"""Score names on the competing-chain task using the published word boundaries."""
from dataclasses import dataclass
import re


VARIABLE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]{5}(?![A-Za-z0-9_])")


@dataclass(frozen=True)
class ChainScore:
    target_names: int
    wrong: int
    recall: float
    clean: float
    exact: int


def score_window(text: str, targets: set[str], distractors: set[str]) -> ChainScore:
    names = set(VARIABLE.findall(text.upper()))
    hits = len(names & targets)
    wrong = int(bool(names & distractors))
    recall = hits / len(targets)
    return ChainScore(hits, wrong, recall, 0 if wrong else recall,
                      int(hits == len(targets) and not wrong))


def score_answer(answer: str, item: dict) -> tuple[ChainScore, ChainScore]:
    """Return the primary first-nonempty-line score and the full-completion score."""
    targets = set(item["answers"])
    distractors = set(item["meta"]["distractors"])
    first_line = next((line for line in answer.splitlines() if line.strip()), "")
    return (score_window(first_line, targets, distractors),
            score_window(answer, targets, distractors))
