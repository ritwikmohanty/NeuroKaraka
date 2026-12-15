"""Tests for the shared inference helpers and the training loop's mask handling."""
from __future__ import annotations

import torch

from scripts.train import resolve_device, unmask_gold_labels
from src.data_pipeline.dataset import LABEL_PAD_ID
from src.inference.frame_utils import expand_word_mask_to_subwords, extract_arguments


class TestExpandWordMaskToSubwords:
    def test_each_subword_copies_its_words_row_and_specials_stay_zero(self) -> None:
        word_mask = torch.tensor([[0.0, -1.0], [-2.0, 0.0]])
        word_ids = [None, 0, 0, 1, None]
        subword_mask = expand_word_mask_to_subwords(word_mask, word_ids)
        assert subword_mask.shape == (1, 5, 2)
        assert torch.equal(subword_mask[0, 0], torch.zeros(2))
        assert torch.equal(subword_mask[0, 1], word_mask[0])
        assert torch.equal(subword_mask[0, 2], word_mask[0])
        assert torch.equal(subword_mask[0, 3], word_mask[1])
        assert torch.equal(subword_mask[0, 4], torch.zeros(2))

    def test_pads_to_requested_length(self) -> None:
        subword_mask = expand_word_mask_to_subwords(torch.ones(1, 3), [None, 0], seq_len=6)
        assert subword_mask.shape == (1, 6, 3)
        assert subword_mask[0, 2:].abs().sum() == 0


class TestExtractArguments:
    def test_collects_spans_and_ignores_orphan_i_tags(self) -> None:
        tokens = ["पुलिस", "ने", "चोर", "को", "देखा"]
        labels = ["B-ARG0", "I-ARG0", "I-ARG1", "O", "O"]
        assert extract_arguments(tokens, labels) == [
            {"span": [0, 1], "text": "पुलिस ने", "role": "ARG0"}
        ]


class TestUnmaskGoldLabels:
    def test_gold_label_is_unmasked_and_conflict_counted(self) -> None:
        mask = torch.zeros(1, 4, 3)
        mask[0, 1, 1] = -10000.0  # forbids the gold label at position 1
        mask[0, 2, 2] = -10000.0  # forbids a non-gold label: must survive
        mask[0, 3, 1] = -10000.0  # padding position: ignored
        label_ids = torch.tensor([[LABEL_PAD_ID, 1, 0, LABEL_PAD_ID]])

        adjusted, conflicts = unmask_gold_labels(mask, label_ids)

        assert conflicts == 1
        assert adjusted[0, 1, 1] == 0
        assert adjusted[0, 2, 2] == -10000.0
        assert adjusted[0, 3, 1] == -10000.0
        assert mask[0, 1, 1] == -10000.0  # input not modified in place

    def test_no_conflict_returns_mask_unchanged(self) -> None:
        mask = torch.zeros(1, 2, 3)
        mask[0, 0, 2] = -10000.0
        adjusted, conflicts = unmask_gold_labels(mask, torch.tensor([[0, 1]]))
        assert conflicts == 0
        assert adjusted is mask


def test_resolve_device_falls_back_to_cpu_without_cuda() -> None:
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert resolve_device("cuda_if_available").type == expected
    assert resolve_device("cpu").type == "cpu"
