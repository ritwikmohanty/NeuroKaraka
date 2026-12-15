"""Small helpers shared by every inference entry point.

``SRLPipeline``, the FastAPI service, ``scripts/train.py``'s evaluation loop
and ``scripts/demo.py`` all need to (a) broadcast a word-level ontology mask
onto the backbone's subword positions and (b) turn decoded word-level BIO
labels into argument spans. Keeping one copy of each here stops the four
call sites from drifting apart.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch


def expand_word_mask_to_subwords(
    word_level_mask: torch.Tensor,
    word_ids: Sequence[Optional[int]],
    seq_len: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Copy each word's mask row onto all of its subwords.

    Args:
        word_level_mask: ``(num_words, num_labels)`` from ``MaskGenerator``.
        word_ids: the fast tokenizer's ``word_ids()`` for this sentence
            (``None`` for special tokens, which stay unmasked).
        seq_len: padded subword length; defaults to ``len(word_ids)``.

    Returns:
        ``(1, seq_len, num_labels)`` additive mask aligned with the emissions.
    """
    seq_len = seq_len if seq_len is not None else len(word_ids)
    subword_mask = torch.zeros(1, seq_len, word_level_mask.shape[-1], device=device)
    for position, word_id in enumerate(word_ids):
        if word_id is not None:
            subword_mask[0, position] = word_level_mask[word_id]
    return subword_mask


def extract_arguments(
    tokens: Sequence[str], word_labels: Sequence[str]
) -> List[Dict[str, object]]:
    """Collect ``B-X (I-X)*`` runs into ``{"span", "text", "role"}`` dicts.

    ``span`` is ``[start, end]``, inclusive, in word positions.
    """
    arguments: List[Dict[str, object]] = []
    i, n = 0, len(word_labels)
    while i < n:
        tag = word_labels[i]
        if tag.startswith("B-"):
            role = tag[2:]
            start = i
            j = i + 1
            while j < n and word_labels[j] == f"I-{role}":
                j += 1
            arguments.append(
                {"span": [start, j - 1], "text": " ".join(tokens[start:j]), "role": role}
            )
            i = j
        else:
            i += 1
    return arguments
