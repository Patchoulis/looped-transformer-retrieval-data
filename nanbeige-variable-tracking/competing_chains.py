"""Generate interleaved variable chains for the pilot and extension datasets."""
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

from benchmark import (
    NIAH_NEEDLE_DIGITS, NOISE_SENTENCE, VT_CHAIN_LENGTH, VT_NAME_ALPHABET,
    VT_NAME_LETTERS, VT_TEMPLATE, ruler_vt,
)


CHAIN_COUNT = 3
PROMPT_TOKENS = 514
MIN_CHAIN_SWITCHES = 6
FILLER_SENTENCES = tuple(s.rstrip(".") + "." for s in NOISE_SENTENCE.split(". "))
ASSIGNMENT = re.compile(r"VAR ([A-Z]{5}) = (VAR [A-Z]{5}|\d+)\.")
TARGET_QUESTION = re.compile(r"assigned the value (\d+) in the text")
TokenCount = Callable[[str], int]


@dataclass(frozen=True)
class Chain:
    value: str
    names: tuple[str, ...]

    def assignments(self) -> list[str]:
        sources = [self.value, *(f"VAR {name}" for name in self.names[:-1])]
        return [f"VAR {name} = {source}." for name, source in zip(self.names, sources, strict=True)]


def target_chain(item: dict) -> Chain:
    match = TARGET_QUESTION.search(item["prompt"])
    names = tuple(item["answers"])
    if not match or len(names) != VT_CHAIN_LENGTH or len(set(names)) != len(names):
        raise ValueError("Expected a target value and four distinct target names")
    return Chain(match[1], names)


def add_distractors(target: Chain, rng: random.Random) -> list[Chain]:
    chains = [target]
    used_values = {target.value}
    used_names = set(target.names)
    while len(chains) < CHAIN_COUNT:
        value = f"{rng.randrange(10**NIAH_NEEDLE_DIGITS):0{NIAH_NEEDLE_DIGITS}d}"
        if value in used_values:
            continue
        used_values.add(value)
        names = []
        while len(names) < VT_CHAIN_LENGTH:
            name = "".join(rng.choices(VT_NAME_ALPHABET, k=VT_NAME_LETTERS))
            if name not in used_names:
                used_names.add(name)
                names.append(name)
        chains.append(Chain(value, tuple(names)))
    return chains


def interleave(chains: Sequence[Chain], rank: int, rng: random.Random) -> list[str]:
    """Keep each chain in order and put the target root at the requested zero-based rank."""
    while True:
        order = list(range(CHAIN_COUNT)) * VT_CHAIN_LENGTH
        rng.shuffle(order)
        root_order = list(dict.fromkeys(order))
        switches = sum(a != b for a, b in zip(order, order[1:]))
        if root_order[rank] == 0 and switches >= MIN_CHAIN_SWITCHES:
            statements = [iter(chain.assignments()) for chain in chains]
            return [next(statements[index]) for index in order]


def render_prompt(target: Chain, placements: list[tuple[float, str]], filler_count: int) -> str:
    sentences = [FILLER_SENTENCES[i % len(FILLER_SENTENCES)] for i in range(filler_count)]
    for depth, statement in reversed(placements):
        sentences.insert(int(filler_count * depth), statement)
    return VT_TEMPLATE.format(haystack=" ".join(sentences), value=target.value, n=len(target.names))


def fit_to_budget(target: Chain, placements: list[tuple[float, str]], count: TokenCount) -> str:
    # Preserve the original filler search and period padding for exact reproduction.
    for filler_count in range(100, -1, -1):
        prompt = render_prompt(target, placements, filler_count)
        if count(prompt) < PROMPT_TOKENS:
            break
    else:
        raise ValueError("Assignments alone exceed the prompt budget")
    for padding in range(1, 32):
        candidate = " ." * padding + " " + prompt
        if count(candidate) == PROMPT_TOKENS:
            return candidate
    raise ValueError(f"Could not pad prompt to {PROMPT_TOKENS} tokens")


def validate_assignments(prompt: str, chains: Sequence[Chain]) -> None:
    resolved = {}
    for name, source in ASSIGNMENT.findall(prompt):
        resolved[name] = resolved[source[4:]] if source.startswith("VAR ") else source
    expected = {name: chain.value for chain in chains for name in chain.names}
    if resolved != expected:
        raise ValueError("Rendered assignments do not reproduce the three chains")


def build_item(item: dict, rank: int, rng: random.Random, count: TokenCount) -> dict:
    target = target_chain(item)
    chains = add_distractors(target, rng)
    statements = interleave(chains, rank, rng)
    depths = sorted(rng.random() for _ in statements)
    prompt = fit_to_budget(target, list(zip(depths, statements, strict=True)), count)
    validate_assignments(prompt, chains)
    metadata = dict(target_value=target.value,
                    distractors=[name for chain in chains[1:] for name in chain.names],
                    target_root_rank=rank + 1)
    return {**item, "prompt": prompt, "meta": metadata}


def build_dataset(items: Sequence[dict], seed: int, count: TokenCount) -> list[dict]:
    if len(items) % CHAIN_COUNT:
        raise ValueError("A balanced dataset needs an equal number of targets at each root rank")
    rng = random.Random(seed)
    ranks = list(range(CHAIN_COUNT)) * (len(items) // CHAIN_COUNT)
    rng.shuffle(ranks)
    return [build_item(item, rank, rng, count) for item, rank in zip(items, ranks, strict=True)]


def extension_targets(count: TokenCount) -> list[dict]:
    # Target and distractor generation use independent random streams.
    rng = random.Random(6328501)
    return [asdict(ruler_vt(512, count, rng)) for _ in range(168)]
