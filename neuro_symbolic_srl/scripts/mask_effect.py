"""Quantifies what the ontology mask does to the model's beliefs, word by word.

For a sentence, computes each word's posterior marginal over roles,
P(role at word i | sentence), from the trained CRF twice: once on the neural
emissions alone (Phi = Psi_neural) and once with the IndoWordNet mask added
(Phi = Psi_neural + M). B-X and I-X are summed into one number per role, read
at each word's first subword (where the word's label is decided).

Marginals come from the forward algorithm via autograd: the gradient of the
log-partition log Z with respect to the emissions is exactly the matrix of
per-position label marginals. The BIO well-formedness penalties used at decode
time are added to the transitions, so these are the marginals of the same
model the decoder searches.

Usage:
    python scripts/mask_effect.py                       # चाबी ने ताला खोला
    python scripts/mask_effect.py --json-out ../docs/figures/data/mask_effect.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from src.data_pipeline.morphology_extractor import MorphologyExtractor  # noqa: E402
from src.inference.frame_utils import expand_word_mask_to_subwords  # noqa: E402
from src.inference.viterbi_decoder import bio_transition_constraints  # noqa: E402
from src.models.crf_layer import LinearChainCRF  # noqa: E402
from src.models.encoder import SRLEncoder, load_model_config  # noqa: E402
from src.models.role_scorer import RoleScorer  # noqa: E402
from src.ontology.hypernym_engine import HypernymEngine  # noqa: E402
from src.ontology.indowordnet_client import IndoWordNetClient  # noqa: E402
from src.ontology.mask_generator import MaskGenerator  # noqa: E402

_CHECKPOINT = _REPO_ROOT / "checkpoints" / "final_model.pt"


def _marginals(crf: LinearChainCRF, phi: torch.Tensor, label_list: List[str]) -> torch.Tensor:
    """``(seq_len, num_labels)`` posterior marginals of a single sequence."""
    transition_penalty, start_penalty = bio_transition_constraints(label_list)
    constrained = LinearChainCRF(len(label_list))
    with torch.no_grad():
        constrained.transitions.copy_(crf.transitions + transition_penalty)
        constrained.start_transitions.copy_(crf.start_transitions + start_penalty)
        constrained.end_transitions.copy_(crf.end_transitions)
    emissions = phi.detach().clone().unsqueeze(0).requires_grad_(True)
    mask = torch.ones(1, emissions.shape[1], dtype=torch.bool)
    log_z = constrained.log_partition(emissions, mask)
    (grad,) = torch.autograd.grad(log_z.sum(), emissions)
    return grad[0]


def _per_role(row: torch.Tensor, label_list: List[str]) -> Dict[str, float]:
    roles: Dict[str, float] = {}
    for index, label in enumerate(label_list):
        role = "O" if label == "O" else label[2:]
        roles[role] = roles.get(role, 0.0) + float(row[index])
    return roles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", default=["चाबी", "ने", "ताला", "खोला"])
    parser.add_argument("--lemmas", nargs="+", default=["चाबी", "ने", "ताला", "खोलना"])
    parser.add_argument("--predicate-index", type=int, default=3)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    if not _CHECKPOINT.exists():
        sys.exit(f"No checkpoint at {_CHECKPOINT}; train one first (see README).")

    config = load_model_config()
    label_list = config["crf"]["label_set"]
    encoder = SRLEncoder(config)
    role_scorer = RoleScorer(
        hidden_dim=encoder.output_dim,
        mlp_hidden_dim=config["role_scorer"]["mlp_hidden_dim"],
        num_labels=len(label_list),
        dropout=config["role_scorer"]["dropout"],
    )
    crf = LinearChainCRF(len(label_list))
    state = torch.load(_CHECKPOINT, map_location="cpu", weights_only=True)
    for prefix, module in (("encoder.", encoder), ("role_scorer.", role_scorer), ("crf.", crf)):
        module.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
        module.eval()

    tokens, lemmas, predicate_index = args.tokens, args.lemmas, args.predicate_index
    tokenizer = AutoTokenizer.from_pretrained(config["encoder"]["backbone_name"])
    encoding = tokenizer(tokens, is_split_into_words=True)
    word_ids = encoding.word_ids()
    morph = MorphologyExtractor().extract(tokens)

    def _expand(values: List[int]) -> torch.Tensor:
        return torch.tensor([[0 if wid is None else values[wid] for wid in word_ids]])

    with torch.no_grad():
        predicate_mask = torch.tensor([[1 if wid == predicate_index else 0 for wid in word_ids]])
        hidden = encoder(
            torch.tensor([encoding["input_ids"]]),
            torch.tensor([encoding["attention_mask"]]),
            _expand([m.case_marker_id for m in morph]),
            _expand([m.clitic_id for m in morph]),
            predicate_mask,
        )
        psi = role_scorer(hidden, predicate_mask)[0]

    mask_generator = MaskGenerator(hypernym_engine=HypernymEngine(client=IndoWordNetClient()))
    word_mask = mask_generator.generate(
        lemmas, lemmas[predicate_index], [m.case_marker for m in morph]
    )
    subword_mask = expand_word_mask_to_subwords(word_mask, word_ids)[0]

    without_mask = _marginals(crf, psi, label_list)
    with_mask = _marginals(crf, psi + subword_mask, label_list)

    first_subword = {}
    for position, word_id in enumerate(word_ids):
        if word_id is not None and word_id not in first_subword:
            first_subword[word_id] = position

    words = []
    for word_index, token in enumerate(tokens):
        position = first_subword[word_index]
        masked_roles = sorted(
            {label[2:] for label, value in zip(label_list, word_mask[word_index]) if value != 0}
        )
        words.append(
            {
                "token": token,
                "lemma": lemmas[word_index],
                "without_mask": _per_role(without_mask[position], label_list),
                "with_mask": _per_role(with_mask[position], label_list),
                "masked_roles": masked_roles,
            }
        )
        top = lambda d: max(d, key=d.get)  # noqa: E731
        print(
            f"{token:8s} no mask: {top(words[-1]['without_mask']):9s} "
            f"{max(words[-1]['without_mask'].values()):.3f}   "
            f"with mask: {top(words[-1]['with_mask']):9s} {max(words[-1]['with_mask'].values()):.3f}"
            f"   masked: {', '.join(masked_roles) or '-'}"
        )

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "sentence": " ".join(tokens),
                    "predicate_index": predicate_index,
                    "checkpoint": "checkpoints/final_model.pt (toy corpus, 80 epochs)",
                    "words": words,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
