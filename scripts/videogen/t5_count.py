"""Count prompt tokens with the video server's own tokenizer code (#1562).

    VENV/bin/python -I t5_count.py MODEL_DIR < texts.json > counts.json

`make_clip.py` runs this file with the vLLM-Omni venv's python, not the
repository's: that venv holds the `transformers` the server uses. It reads a
JSON list of texts on stdin and writes a JSON list of token counts on stdout.

The count follows vllm_omni 0.32.0
`vllm_omni/diffusion/models/wan2_2/pipeline_wan2_2.py`:

- the tokenizer loads as the pipeline loads it,
  `AutoTokenizer.from_pretrained(model, subfolder="tokenizer")`;
- the text is `_prompt_clean(text)`: `" ".join(text.strip().split())`;
- `encode_prompt` tokenizes with `add_special_tokens=True`, so T5's `</s>`
  counts. It then truncates at 512; here truncation and padding are off, so
  the count is the full length.

It imports nothing from this repository, and works offline: the caller sets
HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE.
"""

from __future__ import annotations

import json
import sys


def prompt_clean(text: str) -> str:
    """vllm_omni's `Wan22Pipeline._prompt_clean`, character for character."""
    return " ".join(text.strip().split())


def main(argv: list[str]) -> int:
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    texts = json.loads(sys.stdin.read())
    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        sys.stderr.write("stdin must be a JSON list of strings\n")
        return 2
    tok = AutoTokenizer.from_pretrained(argv[1], subfolder="tokenizer")
    counts = [
        len(
            tok(
                prompt_clean(text),
                add_special_tokens=True,
                truncation=False,
                padding=False,
            ).input_ids
        )
        for text in texts
    ]
    sys.stdout.write(json.dumps(counts) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
