# NeuroKaraka

**Neuro-symbolic semantic role labelling for Hindi.** A neural scorer (MuRIL →
BiLSTM → pairwise MLP) proposes who-did-what-to-whom for every word; a
symbolic layer built from **IndoWordNet** forbids readings that are
semantically impossible; and a **constrained Viterbi-CRF** decoder picks the
best parse that is left.

| Sentence | A surface-cue reading gets it wrong | NeuroKaraka |
|---|---|---|
| चाबी ने ताला खोला — *the key opened the lock* | ने marks agents, so चाबी = ARG0 | चाबी ने = **ARGM-INS** (the key is the instrument; keys can't act on purpose) |
| सेब को बच्चे ने खाया — *the apple, the child ate* | first noun = subject, so सेब = ARG0 | सेब को = **ARG1**, बच्चे ने = **ARG0** (object-first word order) |
| पुलिस ने दूरबीन से चोर को देखा — *the police saw the thief with a telescope* | से-phrase attaches to the nearest noun, चोर | दूरबीन से = **ARGM-INS** of देखा (the seeing), not of चोर |

The roles are PropBank labels, mapped from the Paninian *kāraka* relations
(k1 Karta, k2 Karma, k3 Karana, …) that Hindi treebanks are annotated with.
That mapping is where the project gets its name.

---

**Contents**
[The problem](#the-problem) ·
[How it works](#how-it-works) ·
[The ontology mask](#the-ontology-mask) ·
[Decoding](#decoding) ·
[Training](#training) ·
[Deployment and measured performance](#deployment-and-measured-performance) ·
[Quick start](#quick-start) ·
[Repository layout](#repository-layout) ·
[Limitations](#limitations)

---

## The problem

Hindi marks grammatical relations with postpositions (ने, को, से, में …) and
lets the arguments of a verb appear in almost any order. A purely statistical
tagger learns shortcuts from that surface form, and the shortcuts break in
three predictable ways:

1. **Surface-case traps.** ने usually marks the agent, but not always. In
   *चाबी ने ताला खोला* it sits on an inanimate instrument.
2. **Attachment ambiguity.** A से (instrumental) or में (locative) phrase can
   belong to the verb or to a nearby noun.
3. **Free word order.** A model that learned "first noun = doer" mislabels
   *सेब को बच्चे ने खाया*. It can also give a verb two agents.

NeuroKaraka keeps the neural model for what it does well (contextual
features and soft scores). It hands the decisions that must never be wrong
to explicit constraints: an inanimate noun cannot be the volitional agent of
an intentional verb, BIO spans must be well formed, and a verb has at most
one ARG0 and one ARG1.

## How it works

```mermaid
flowchart TB
    S["Hindi sentence: word tokens + lemmas"]
    S --> TK["MuRIL tokenizer<br/>subwords + word_ids"]
    S --> MX["Morphology extractor<br/>case and clitic ids"]

    subgraph NEURAL["Neural scorer — exported to INT8 ONNX"]
        direction TB
        BB["MuRIL encoder<br/>768-d per subword"]
        EM["case / clitic / predicate<br/>embeddings"]
        CAT["e_i = [ w_i ; m_i ; p_i ]"]
        LSTM["3-layer BiLSTM → h_i (1024-d)"]
        RS["Pairwise role scorer → ψ(i, r)"]
        BB --> CAT
        EM --> CAT
        CAT --> LSTM --> RS
    end
    TK --> BB
    MX --> EM

    subgraph SYMBOLIC["Symbolic layer — Python"]
        direction TB
        IWN[("IndoWordNet<br/>40,360 Hindi synsets")]
        MG["Mask generator<br/>M(i, r) = 0 or −10000"]
        WSD["WSD head<br/>attention over sense glosses"]
        IWN --> MG
        IWN -- "gloss embeddings" --> WSD
    end
    MX -- "case markers" --> MG
    LSTM -- "h_p (predicate state)" --> WSD

    RS --> PHI(("Φ = ψ + M"))
    MG --> PHI
    PHI --> VIT["Constrained Viterbi<br/>CRF transitions + BIO rules + one ARG0 / ARG1"]
    VIT --> OUT["Semantic frame: roles · kāraka labels · predicate sense"]
    WSD --> OUT
```

| Stage | What it computes | Code |
|---|---|---|
| Morphology | Case postposition (ने को से का के की में पर तक) and focus clitic (ही भी तो …) per word. A postposition's id is also copied onto the noun it governs. | [`morphology_extractor.py`](neuro_symbolic_srl/src/data_pipeline/morphology_extractor.py) |
| Encoder | `google/muril-base-cased` subword states, concatenated with case, clitic and predicate-indicator embeddings, then a 3-layer BiLSTM (512 per direction, dropout 0.33). | [`encoder.py`](neuro_symbolic_srl/src/models/encoder.py) |
| Role scorer | For each token *i* and the predicate *p*: `[h_i ; h_p ; h_i − h_p ; h_i ⊙ h_p]` → GELU MLP → one score per BIO label (17 labels). | [`role_scorer.py`](neuro_symbolic_srl/src/models/role_scorer.py) |
| WSD head | Projects `h_p` and each candidate sense's gloss embedding into a shared space and takes a softmax over the dot products, which picks the verb's IndoWordNet sense. | [`wsd_head.py`](neuro_symbolic_srl/src/models/wsd_head.py) |
| Ontology mask | For each word × role: `0` if allowed, `−10000` if IndoWordNet says it is impossible. | [`mask_generator.py`](neuro_symbolic_srl/src/ontology/mask_generator.py) |
| CRF + decoding | Linear-chain CRF over `Φ = ψ + M`, decoded with BIO and uniqueness constraints. | [`crf_layer.py`](neuro_symbolic_srl/src/models/crf_layer.py), [`viterbi_decoder.py`](neuro_symbolic_srl/src/inference/viterbi_decoder.py) |

In equations, with `y` a BIO label sequence and `A` the learned transition matrix:

$$
\Phi(i, r) = \psi(i, r) + M(i, r), \qquad
S(X, y) = \sum_i \Phi(i, y_i) + \sum_i A_{y_i, y_{i+1}}, \qquad
\hat{y} = \arg\max_{y \,\in\, \mathcal{Y}_{\text{valid}}} S(X, y)
$$

The mask is **additive and finite**. `−10000` drives a forbidden reading's
probability to effectively zero. A literal `−∞` would turn the CRF's
log-sum-exp gradients into NaN whenever every path through a position is
forbidden ([`crf_layer.py`](neuro_symbolic_srl/src/models/crf_layer.py)
explains why). The full design spec is in [`context.txt`](context.txt).

## The ontology mask

Each word is checked by three independent gates. A gate that fires forbids
both the `B-` and the `I-` label of its role:

```mermaid
flowchart LR
    W["word i<br/>(postpositions are skipped)"] --> A["<b>Animacy gate</b><br/>verb is intentional<br/>and NOT is_animate(lemma)"]
    W --> L["<b>Location gate</b><br/>no में / पर / तक after it<br/>and NOT is_location(lemma)"]
    W --> T["<b>Time gate</b><br/>NOT is_time(lemma)"]
    A -- fires --> A1["forbid ARG0"]
    L -- fires --> L1["forbid ARGM-LOC"]
    T -- fires --> T1["forbid ARGM-TMP"]
```

"Intentional" verbs are listed in
[`ontology_rules.yaml`](neuro_symbolic_srl/config/ontology_rules.yaml)
(देखना, खोलना, खाना, लिखना …). `is_animate`, `is_location` and `is_time` come
from [`hypernym_engine.py`](neuro_symbolic_srl/src/ontology/hypernym_engine.py).

### Why the semantic checks can't rely on hypernym chains

The textbook way to ask "is a key animate?" is to walk up the WordNet is-a
hierarchy until you reach *animate* or *inanimate*. In the free IndoWordNet
data, that hierarchy barely exists for the words that matter:

![Hypernym coverage by part of speech](docs/figures/hypernym_coverage.svg)

Overall, 8.7% of synsets have a hypernym. That average hides the real
problem: the links are almost all on verbs, and only 10 of 29,846 noun
synsets have one. The engine therefore classifies a lemma by building a text
pool for each of its senses and matching that pool against category keywords:

```mermaid
flowchart TB
    LM["lemma"] --> SN["all IndoWordNet senses"]
    SN --> GL["gloss + synonyms"]
    SN --> HC["hypernym chain<br/>(almost always empty for nouns)"]
    GL --> POOL["text pool per sense"]
    HC --> POOL
    POOL --> KW["category keyword in the pool?<br/>चेतन · प्राणी · व्यक्ति · स्थान · समय …"]
    POOL --> AG["agentive gloss idiom?<br/>वह जो … करता · … करने वाला"]
    KW -- "any sense matches" --> YES["category = true"]
    AG -- "animate only" --> YES
```

The agentive-idiom patterns exist because role nouns are defined by what the
person does, not by what they are. चोर is glossed "वह जो चोरी करता हो" and
पुलिस "…रक्षा करने वाला सिपाही…". Neither gloss contains an animacy word,
and without these patterns both failed the animacy check. Run
`python scripts/ontology_coverage.py` to recompute the coverage numbers.

### What the mask changes

The trained model's posterior over roles for each word of *चाबी ने ताला
खोला*, with and without the mask:

![Effect of the ontology mask](docs/figures/mask_effect.svg)

On its own, the neural scorer falls into the surface-case trap: it gives
चाबी a 94% probability of being ARG0. The mask forbids ARG0 (and, for this
noun, ARGM-LOC and ARGM-TMP), and the CRF moves that probability to the
reading the annotation intended, ARGM-INS (100%). ने is a postposition and is
never masked. It still changes, because the CRF's transitions carry the
ARGM-INS span across it. ताला and खोला are unaffected, because their mask
entries only forbid roles the model wasn't predicting anyway.

**A caveat about this example:** the model was trained on the toy corpus,
which contains this very sentence. During training the mask was always on,
so the network never had to learn to keep चाबी out of ARG0 by itself. The
figure shows the mechanism, not generalisation. Run
`python scripts/mask_effect.py` to recompute it.

## Decoding

[`viterbi_decoder.py`](neuro_symbolic_srl/src/inference/viterbi_decoder.py)
finds the highest-scoring label sequence under three constraints:

| Constraint | Kind | Enforced by |
|---|---|---|
| Ontology (semantic) | per-token emission penalty | `M` added to the emissions |
| BIO well-formedness: `I-X` only after `B-X`/`I-X`, never first | transition penalty | `bio_transition_constraints` |
| At most one ARG0 and one ARG1 span per verb | global, post-decode | `enforce_uniqueness` keeps the highest-scoring span |

The CRF usually learns BIO well-formedness from data, but nothing forces it
to, and an orphan `I-` tag would be silently dropped from the output. The
uniqueness rule cannot be written as a first-order transition at all, which
is why it runs after Viterbi. Finally, subword labels are collapsed to one
label per word, taken from each word's first subword.

## Training

$$
\mathcal{L} = \underbrace{\log Z(X) - S(X, y^\star)}_{\text{CRF negative log-likelihood}} \;+\; \lambda_{\text{wsd}} \cdot \text{CE}(\alpha, \text{gold sense}), \qquad \lambda_{\text{wsd}} = 0.4
$$

- **Data.** CoNLL-U with kāraka labels in the DEPREL column, as in the Hindi
  Dependency Treebank. Each verb's k1/k2/k3/k4/k5/k7p/k7t dependents become
  argument spans covering their dependency subtree (k1 → ARG0, k2 → ARG1,
  k3 → ARGM-INS, k4 → ARGM-GOL, k5 → ARGM-SRC, k7p → ARGM-LOC, k7t → ARGM-TMP).
  Only the predicate's *own* dependents count, so arguments of an embedded
  verb are not attached to the main one. An optional
  `# predicate_synset_id = <id>` comment supplies the gold verb sense.
- **Optimiser.** AdamW with separate learning rates (2e-5 for MuRIL, 1e-3 for
  everything else), linear warm-up then cosine decay, gradient clipping at
  1.0, and early stopping on validation span Macro-F1 (`seqeval`).
- **Mask vs. gold labels.** The gates are per word, but an argument span also
  contains modifiers. The adjective in *बड़ा बच्चा ने* is inside the ARG0
  span but is not animate itself. Masking its gold label would add a
  constant ~10,000 to the loss that no parameter can reduce. Training
  therefore never masks a position's own gold label and logs every such case
  as `gold_mask_conflicts`. Inference always applies the full mask.
- **Run records.** Every run writes `history.json` (per-epoch loss, val
  Macro-F1, conflict count) and `run_config.json` (seed, device, data paths,
  both config files) next to its checkpoints.

## Deployment and measured performance

`scripts/export_onnx.py` exports only the neural scorer (encoder + BiLSTM +
role scorer) to ONNX, then applies dynamic INT8 quantisation. Mask
generation, Viterbi decoding and the WSD head stay in Python, because
dictionary lookups and dynamic-programming search don't belong in a static
graph. The FastAPI service loads the INT8 graph once at startup.

The project started with two deployment targets. The numbers are reported
as measured, not tuned until they passed:

| Target | Measured | Status |
|---|---|---|
| INT8 ONNX ≤ 160 MB | **258 MB** | missed |
| CPU p95 ≤ 20 ms, single-threaded, 7-word sentence | **16.9 ms** (p50 15.8, p99 19.5) on an Apple M1 (logged sweep below); an earlier, unlogged run on a Windows laptop gave 20.8 ms | met on the M1, narrowly missed on Windows |

**Where the size comes from.** The exported graph has 257.9M parameters, and
dynamic INT8 stores about one byte per weight, which gives the 258 MB file.
MuRIL accounts for 237.6M of those parameters, and **151.9M of MuRIL's are
its embedding table**: a 197,285-token vocabulary shared across all 17 of
MuRIL's pretraining languages. The BiLSTM and role scorer add only 20.4M. The
cheapest route to the 160 MB budget is therefore to prune the vocabulary
down to the subwords Hindi actually uses, not to shrink the network. A
distilled backbone would cut latency as well.

**Latency by thread count.** The sweep below runs every combination of
intra-op thread count and sentence length, interleaving them over 10 rounds
so that background load hits all of them equally:

![Latency of the INT8 ONNX graph by thread count and sentence length](docs/figures/latency_sweep.svg)

- **Single-threaded, short and medium sentences meet the target.** The p95 is
  18.2 ms for 4 words and 16.9 ms for 7 words. A 22-word sentence takes
  40.0 ms at p95, double the budget.
- **Extra threads cut the median.** At 2 or 4 threads the medium sentence's
  p50 drops from 15.8 ms to about 11.7 ms.
- **On short input, the tail doesn't follow the median.** For the 7-word
  sentence p99 *rises* with threads (19.5 → 20.8 → 23.4 ms). For the 4-word
  sentence p95 is 18.2 ms on one thread, 20.2 ms on two and 18.1 ms on four.
  With so little work to split, synchronisation eats the gain, and a mean
  alone would hide that.
- **Long sentences benefit across the board.** At 22 words, p95 falls from
  40.0 ms to 29.8 ms with 2 threads.

The service therefore defaults to one thread, which gives the most
predictable tail for typical short input. The best setting depends on the
hardware and on sentence length, so it is a per-machine setting
(`SRL_ONNX_INTRA_OP_THREADS`, default 1). To re-measure on the deployment
machine:

```bash
python scripts/benchmark_latency.py --intra-op-threads 1 2 4 --lengths short medium long \
    --num-requests 2000 --rounds 10 --json-out ../docs/figures/data/latency_sweep.json
python scripts/make_figures.py     # adds docs/figures/latency_sweep.svg
```

Run it on a quiet machine connected to power. The script records the power
source and load average in the JSON and prints a warning when conditions are
noisy. The run above was on AC power, but macOS background services kept the
1-minute load average at 4.2–6.9 on 8 cores, so treat the p99 figures as
approximate. On battery with other apps busy, single-threaded p99 swung from
16 ms to 194 ms between runs, which says more about the laptop than about the
model.

## Quick start

All commands run from [`neuro_symbolic_srl/`](neuro_symbolic_srl/).

**1. Install** (Python 3.10+, ~8 GB free disk for model caches and checkpoints)

```bash
cd neuro_symbolic_srl
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

On first use these resources download automatically and are cached after
that. Set `HF_HUB_OFFLINE=1` afterwards to skip the Hub's freshness checks.

| Resource | Size | Cached at |
|---|---|---|
| IndoWordNet Hindi data (pyiwn) | ~140 MB | `~/iwn_data` |
| `google/muril-base-cased` | ~1.8 GB | `~/.cache/huggingface/hub` |
| `paraphrase-multilingual-mpnet-base-v2` (gloss embeddings) | ~1.1 GB | `~/.cache/huggingface/hub` |

**2. Train, export, serve**

```bash
python scripts/train.py --train data/raw/toy_train.conllu --val data/raw/toy_val.conllu \
    --epochs 80 --seed 42 --checkpoint-dir checkpoints
python scripts/export_onnx.py                     # -> checkpoints/srl_net_int8.onnx
uvicorn api.main:app --port 8000
```

```bash
curl -X POST http://localhost:8000/api/v1/parse_frame \
     -H "Content-Type: application/json" \
     -d '{"text": "पुलिस ने दूरबीन से चोर को देखा"}'
```

```json
{
  "predicate": {
    "text": "देखा",
    "lemma": "देखना",
    "sense": "दृष्टि-शक्ति अथवा नेत्रों से किसी चीज का ज्ञान प्राप्त करना या …",
    "synset_id": 6229
  },
  "arguments": [
    {"span": [0, 1], "text": "पुलिस ने",  "karaka": "k1", "role": "ARG0"},
    {"span": [2, 3], "text": "दूरबीन से", "karaka": "k3", "role": "ARGM-INS"},
    {"span": [4, 5], "text": "चोर को",   "karaka": "k2", "role": "ARG1"}
  ]
}
```

The response comes from the toy-corpus checkpoint. The lemma `देखना` was
recovered from the inflected `देखा` by the API's lemma guesser, and the sense
is the IndoWordNet gloss the WSD head picked.

`target_predicate` (0-indexed word) is optional. Without it, the last word is
taken as the verb, following Hindi's verb-final order.

**3. Demo, tests, measurements**

```bash
python scripts/demo.py                  # neural-only vs. neural + mask, side by side
pytest tests/ -q                        # 144 tests; test_onnx_export needs ~1.5 GB free disk
python scripts/benchmark_latency.py     # p50 / p95 / p99 of the INT8 graph (see sweep mode above)
python scripts/ontology_coverage.py     # hypernym coverage by part of speech
python scripts/mask_effect.py           # per-word role posteriors with / without the mask
python scripts/make_figures.py          # redraw docs/figures/*.svg from docs/figures/data/*.json
```

Every figure in this README is drawn by `make_figures.py` from JSON written by
the measurement scripts. The data lives in
[`docs/figures/data/`](docs/figures/data/).

On Windows, pyiwn's UTF-8 data files are already handled inside
[`indowordnet_client.py`](neuro_symbolic_srl/src/ontology/indowordnet_client.py).
For readable Devanagari in pytest output, set `PYTHONIOENCODING=utf-8`.

## Repository layout

```
.
├── README.md · LICENSE · DEMO_GUIDE.md (setup + presentation script) · context.txt (design spec)
├── docs/figures/            README charts (SVG) and the measured data behind them
└── neuro_symbolic_srl/
    ├── config/
    │   ├── model_config.yaml        backbone, BiLSTM / MLP sizes, label set, mask value
    │   ├── training_config.yaml     optimiser, schedule, epochs, λ_wsd, seed, device
    │   └── ontology_rules.yaml      kāraka→PropBank map, postpositions, clitics, gates, keywords
    ├── data/raw/                    toy CoNLL-U train / val corpora
    ├── src/
    │   ├── data_pipeline/           CoNLL-U → BIO, morphology, lemma guessers, Dataset/collator
    │   ├── ontology/                IndoWordNet client, semantic-class engine, mask, gloss cache
    │   ├── models/                  encoder, role scorer, WSD head, CRF
    │   └── inference/               constrained Viterbi, ONNX export, pipeline, shared helpers
    ├── api/                         FastAPI service + Pydantic schemas
    ├── scripts/                     train · export_onnx · demo · benchmark_latency ·
    │                                ontology_coverage · mask_effect · make_figures
    ├── tests/                       144 pytest tests
    └── checkpoints/                 weights, ONNX exports, run logs (git-ignored)
```

## Limitations

- **No real treebank yet.** `data/raw/` holds a hand-built corpus of 5
  training and 2 validation sentences, with real IndoWordNet synset ids. That
  is enough to show the training loop converges and the whole pipeline
  works. It cannot give a meaningful accuracy number, so this README reports
  none. Point `--train`/`--val` at HDTB-format CoNLL-U to train for real.
- **Raw-text input is approximate.** The API has no dependency parser or full
  lemmatiser. It splits on whitespace, assumes the last word is the verb, and
  recovers lemmas with small guessers that strip suffixes and then check the
  result against IndoWordNet
  ([`lemmatizer.py`](neuro_symbolic_srl/src/data_pipeline/lemmatizer.py)).
  These miss irregular verbs (जाना → गया) and most noun declension classes.
  The CoNLL-U path uses gold lemmas instead.
- **The semantic gates are permissive by design.** A lemma counts as animate
  if *any* of its senses matches, so ambiguous nouns are let through rather
  than wrongly masked. The keyword lists are short and Hindi-specific.
- **Only HDTB's main kāraka labels are mapped.** Generic `k7` (location
  without a place/time distinction) and finer labels such as `k1s` or `k4a`
  are left unlabelled rather than guessed.
- **Backbone choice.** The spec named `ai4bharat/indic-bert`, which is gated
  on Hugging Face. MuRIL has the same 768-d interface and is open. Switch
  `encoder.backbone_name` in `model_config.yaml` if you have access.
