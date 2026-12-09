from dataclasses import dataclass, field

from typing import Callable

NIAH_NEEDLE_DIGITS = 7

VT_CHAIN_LENGTH = 4

VT_NUM_CHAINS = 1

def first_answer_line(text: str) -> str:
    """The first non-empty line of the generated text, or "" if there is none."""
    stripped = text.strip()
    if not stripped:
        return ''
    return stripped.split('\n')[0]

NOISE_SENTENCE = 'The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.'

SENTENCE_SEPARATOR = '. '

FILLER_TRIM_DIVISOR = 50

@dataclass
class Example:
    """One benchmark item: the prompt, its acceptable answers and free-form metadata."""
    prompt: str
    answers: list
    meta: dict = field(default_factory=dict)

def _count_answers_found(pred: str, answers: list) -> int:
    """How many of the gold answers appear in the prediction, ignoring case."""
    prediction_lower = pred.lower()
    found = 0
    for answer in answers:
        if answer.lower() in prediction_lower:
            found += 1
    return found

def score_substring_all(pred: str, answers: list) -> float:
    """RULER convention: fraction of gold needles that appear in the prediction."""
    return _count_answers_found(pred, answers) / max(1, len(answers))

def _trim_words_to_budget(words: list, n_tokens: int, count_fn: Callable[[str], int]) -> list:
    """Drop words from the end, a small slice at a time, until the text fits the token budget."""
    while count_fn(' '.join(words)) > n_tokens and words:
        words_to_drop = max(1, len(words) // FILLER_TRIM_DIVISOR)
        words = words[:-words_to_drop]
    return words

def fill_to_tokens(n_tokens: int, count_fn: Callable[[str], int], unit: str=NOISE_SENTENCE) -> str:
    """Filler text of at most n_tokens tokens, made of repeated copies of `unit`."""
    tokens_per_unit = max(1, count_fn(unit))
    copies = n_tokens // tokens_per_unit + 1
    text = ' '.join([unit] * copies)
    words = _trim_words_to_budget(text.split(), n_tokens, count_fn)
    return ' '.join(words)

def insert_at_depth(haystack: str, needle: str, depth: float) -> str:
    """Insert the needle as its own sentence `depth` (0..1) of the way through the haystack."""
    sentences = haystack.split(SENTENCE_SEPARATOR)
    insert_position = int(len(sentences) * depth)
    needle_sentence = needle.rstrip('.')
    before = sentences[:insert_position]
    after = sentences[insert_position:]
    return SENTENCE_SEPARATOR.join(before + [needle_sentence] + after)

def _rand_key(rng):
    """A random zero-padded number with NIAH_NEEDLE_DIGITS digits, as a string."""
    number = rng.randrange(10 ** NIAH_NEEDLE_DIGITS)
    return f'{number:0{NIAH_NEEDLE_DIGITS}d}'

VT_NAME_PREFIX = 'VAR '

VT_NAME_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ'

VT_NAME_LETTERS = 5

VT_TEMPLATE = 'Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{haystack}\n\nQuestion: Find all variables that are assigned the value {value} in the text above.\nAnswer: According to the chain(s) of variable assignment in the text above, {n} variables are assigned the value {value}, they are:'

def _total_tokens(texts: list, count_fn) -> int:
    """Sum of the token counts of the given texts."""
    return sum((count_fn(text) for text in texts))

def _vt_variable_name(rng) -> str:
    """A random variable name such as "VAR QXKTB"."""
    letters = ''.join(rng.choices(VT_NAME_ALPHABET, k=VT_NAME_LETTERS))
    return f'{VT_NAME_PREFIX}{letters}'

def _vt_chain(rng) -> tuple:
    """One assignment chain: (value, variable names, statements "X1 = v.", "X2 = X1.", ...)."""
    names = [_vt_variable_name(rng) for _ in range(VT_CHAIN_LENGTH)]
    value = _rand_key(rng)
    statements = [f'{names[0]} = {value}.']
    for hop in range(1, VT_CHAIN_LENGTH):
        statements.append(f'{names[hop]} = {names[hop - 1]}.')
    return (value, names, statements)

def _insert_in_text_order(haystack: str, statements: list, rng) -> str:
    """Scatter the statements at random depths while keeping their order in the text."""
    depths = sorted((rng.random() for _ in statements), reverse=True)
    for depth, statement in zip(depths, statements[::-1]):
        haystack = insert_at_depth(haystack, statement, depth)
    return haystack

def ruler_vt(target_len: int, count_fn, rng) -> Example:
    """Variable tracking: name every variable that ends up holding the first chain's value."""
    chains = []
    golds = []
    for _ in range(VT_NUM_CHAINS):
        chain_value, chain_names, chain_statements = _vt_chain(rng)
        chains.append(chain_statements)
        golds.append((chain_value, chain_names))
    value, names = golds[0]
    statements = [statement for chain in chains for statement in chain]
    template_tokens = count_fn(VT_TEMPLATE.format(haystack='', value=value, n=len(names)))
    overhead = template_tokens + _total_tokens(statements, count_fn)
    haystack = fill_to_tokens(target_len - overhead, count_fn)
    haystack = _insert_in_text_order(haystack, statements, rng)
    prompt = VT_TEMPLATE.format(haystack=haystack, value=value, n=len(names))
    answers = [name.replace(VT_NAME_PREFIX, '') for name in names]
    meta = {'task': 'vt', 'hops': VT_CHAIN_LENGTH}
    return Example(prompt, answers, meta)