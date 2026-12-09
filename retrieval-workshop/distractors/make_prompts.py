"""Generate the archived synthetic distractor prompts using the pinned Ouro tokenizer."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "nanbeige-variable-tracking"))
from competing_chains import build_dataset, extension_targets

OURO_REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
PILOT_SEED = 918035
EXTENSION_SEED = 6481937


def generate(extension: bool, root: Path = HERE) -> Path:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        "ByteDance/Ouro-1.4B", revision=OURO_REVISION, trust_remote_code=True
    )

    def count(text: str, *, special_tokens: bool = True) -> int:
        return len(tokenizer.encode(text, add_special_tokens=special_tokens))

    if extension:
        targets = extension_targets(lambda text: count(text, special_tokens=False))
        destination = root / "extension"
        seed = EXTENSION_SEED
    else:
        targets = json.loads((root.parent / "prompts.json").read_text(encoding="utf8"))
        destination = root
        seed = PILOT_SEED

    items = build_dataset(targets, seed, count)
    destination.mkdir(exist_ok=True)
    path = destination / "prompts.json"
    path.write_text(json.dumps(items, indent=2), encoding="utf8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", action="store_true", help="Generate 168 new balanced distractor prompts")
    generate(parser.parse_args().extension)


if __name__ == "__main__":
    main()
