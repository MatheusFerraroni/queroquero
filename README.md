# Quero-Quero

What changes when Brazilian Portuguese forum conversations replace part of the general web text used to continue training a language model?

Quero-Quero studies that question with two full-parameter training runs starting from [Tucano 2 0.6B Base](https://huggingface.co/Polygl0t/Tucano2-0.6B-Base). Both use the same tokenizer, sequence length, training schedule and token budget. The experiment changes which documents occupy specific positions in that schedule.

The repository contains the corpus preparation code, training configurations, Slurm jobs and evaluation protocols. Reproducing the runs requires access to the source data and compute. The detailed research and operations notes are in Portuguese.

## The paired experiment

Each run uses **416,000 sequences of 1,024 tokens**, or **425,984,000 input tokens** over 52,000 optimizer steps. The two runs share 250,441 sequences from BrWaC, GigaVerbo, WackyWacky and MultiWOZ-PTBR. The remaining 165,559 positions differ.

| Training run | What fills the remaining positions |
| --- | --- |
| [General](configs/training/l40s-real-general.json) | 165,559 additional BrWaC sequences |
| [Forum/Tech](configs/training/l40s-real-forum-tech.json) | 82,780 Adrenaline sequences and 82,779 OuterSpace sequences |

The [allocation](configs/allocations/paired-real-allocation.json) records source capacity and sampling without replacement. The [schedule code](queroquero/paired_plan.py) matches positions across runs. The original base model provides a third point of comparison.

### How the models are compared

- **Language modelling.** Measure loss and perplexity by corpus. The [Adrenaline re-evaluation](docs/adrenaline-corrective-evaluation.md) holds out entire threads and rejects blocks that share an exact span of at least 32 tokens with a prepared training block. It preserves the original evaluation and runs without retraining.
- **Classification.** Fit logistic regression on embeddings from each model using the same ten splits of a [private labelled dataset](docs/classification-dataset.md). The [primary comparison](docs/classification-evaluation.md) uses macro-F1 for broad forum categories, given the title and first post.
- **Training progress.** The [diagnostics](docs/classification-diagnostics.md) track conditional negative log-likelihood at steps 0, 13k, 26k, 39k and 52k. They also examine classification with fewer labelled examples. That analysis is exploratory because it reuses previously examined test sets.

These measurements answer different questions. A model can assign higher probability to forum text without making forum categories easier to separate with a linear classifier.

## Try the preparation code

For a first look, run the synthetic packing and allocation tests. They exercise document boundaries and the paired schedule without the private corpora or a GPU. Use Python 3.12 and `uv` from the repository root.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m unittest tests.test_packing tests.test_paired_plan tests.test_config
```

Preparation does not require PyTorch. The broader test suite is available with `.venv/bin/python -m unittest discover -v` in an environment with the relevant optional dependencies.

### Prepare one local source

Copy `.env.example` to `.env` on first setup. Set `PTBR_DATASET_ROOT` to the read-only source directory. The optional `PTBR_OUTPUT_ROOT` defaults to `derived/` in the project and can point to a separate volume. Keep the input and output trees separate. The private classification workflows also use `PTBR_CLASSIFICATION_ROOT`.

| CLI name | Expected source and preparation notes |
| --- | --- |
| `brwac` | [BrWaC-CLEAN](docs/datasets/brwac.md), text files inside `BrWac.zip` |
| `wackywacky` | [WackyWacky](docs/datasets/wackywacky.md), filtered rows from `wacky/pages.tsv` |
| `multiwoz_ptbr` | [MultiWOZ-PTBR](docs/datasets/multiwoz-ptbr.md), 17 dialogue JSON files |
| `outerspace` | [OuterSpace](docs/datasets/outerspace.md), conversation archives |
| `adrenaline` | [Adrenaline](docs/datasets/adrenaline.md), conversation archives |
| `gigaverbo` | [GigaVerbo-v2](docs/datasets/gigaverbo.md), 224 local Parquet files and their pinned Hugging Face tree index |

The first run needs access to the pinned tokenizer or a populated cache. Start with a small engineering check on one source.

```sh
uv run --env-file .env --python .venv/bin/python -m queroquero.prepare run \
  --dataset brwac --profile smoke
```

Progress goes to stderr and the final JSON summary goes to stdout. With the default output root, look under `derived/brwac/` for the preparation ID. It depends on the source fingerprint, configuration and tokenizer. The directory contains train and evaluation shards, a manifest, metrics and progress information.

Set `PREP` to that directory to verify the shards without rereading the source.

```sh
PREP="derived/brwac/REPLACE_WITH_PREPARATION_ID"
uv run --env-file .env --python .venv/bin/python -m queroquero.prepare validate --path "$PREP"
./scripts/inspect_preparation.sh "$PREP"
```

The inspector reports schema, counts, compression and provenance. For a private local inspection, append `--decode-sample --split train --row 0`. Decoded text can contain personal information. Keep it out of logs, fixtures, documentation and commits.

With all sources available, [prepare_smoke_all.sh](scripts/prepare_smoke_all.sh) runs them sequentially and reports failures. [inspect_smoke_all.sh](scripts/inspect_smoke_all.sh) **prints decoded text** from the latest smoke preparations.

## From documents to training batches

The [source adapters](queroquero/datasets/) read archives and streams in place. Preparation cleans text, removes exact duplicates within each source and assigns each document or conversation to a split by stable reference hash before [packing](queroquero/packing.py). Cross-source duplication can still occur.

The [shared configuration](configs/preparation.json) pins model and tokenizer revision `dad97dc864a8f9a1d240fb9351d098f3af9511d7` and seed 42. Packing inserts EOS between documents, keeps the original vocabulary and records discarded tails. Each sequence has exactly 1,024 tokens without padding.

Zstandard-compressed Parquet shards hold up to 1,024 sequences each. Rows contain a sequence ID, token IDs, hashed source references and per-reference token counts. Token IDs can be decoded, so the shards remain sensitive even without separate text or URL fields. Compatible runs resume from checkpoints. The writer validates shards before publishing them by atomic rename.

<details>
<summary>How repeated web text is handled</summary>

The [WackyWacky rules](configs/datasets/wackywacky.json) exclude listing pages before decompression, discard short lines and count invalid payloads by failure reason. The TSV parser remains strict. The smoke and MVP profiles remove exact repeated paragraphs across domains and repeated three-line blocks within a domain.

The paragraph threshold is 80 characters across at least five documents and three domains. The block threshold is 60 characters across at least five documents on one domain. Documents must retain at least 300 characters and at least 20% of their normalized text.

The aggregate boilerplate report omits source examples. A pending review stops final shard publication. A decision to keep or remove the candidates can reuse a compatible scan. Changing thresholds requires a new scan.

</details>

## Training and reproduction

For the paired runs, follow the [two-GPU experiment guide](docs/training-real-l40s.md). It covers capacity audits, allocation, preparation, verification and submission. The checked-in allocation and both training configurations define the experiment. Rebuilding them requires matching source reports.

For smaller checks, `smoke` and `mvp` use equal contributions from all six sources. Their budgets differ from the paired experiment.

| Profile | Train / eval sequences per source | Optimizer steps | Intermediate checkpoint |
| --- | ---: | ---: | ---: |
| `smoke` | 8 / 2 | 6 | 3 |
| `mvp` | 256 / 32 | 192 | 96 |

**One 12 GB P100.** The [P100 guide](docs/training-p100.md) uses CUDA 11.8 for Pascal, FP16 autocast, gradient checkpointing and an 8-bit AdamW optimizer. Install the pinned environment with [the P100 installer](scripts/install_training_dependencies.sh). After model caching and preparation, a small run in the allocated GPU environment looks like this.

```sh
python -m queroquero.train cache-model
python -m queroquero.train preflight --config configs/training/p100-smoke.json
python -m queroquero.train run --config configs/training/p100-smoke.json
```

**Two L40S GPUs on one node.** The [L40S guide](docs/training-l40s.md) and [installer](scripts/install_training_dependencies_l40s.sh) use DDP, NCCL, BF16 autocast and fused AdamW. Each rank accumulates four microbatches of one sequence. Gradients synchronize on the fourth, giving a global batch of eight sequences. Launch distributed preflight and training with `torchrun`.

```sh
torchrun --standalone --nproc_per_node=2 -m queroquero.train preflight --config configs/training/l40s-mvp.json
torchrun --standalone --nproc_per_node=2 -m queroquero.train run --config configs/training/l40s-mvp.json
```

Both paths update all model parameters. Preflight checks the hardware, software stack and six manifests and exercises a training step. Use `--resume` with a compatible run. The MVP compares loss and perplexity before and after training. A regression blocks promotion while retaining the technical artifact.

The [Slurm scripts](scripts/) also cover paired preparation, embedding extraction, CPU classification, diagnostics and the held-out evaluation. The [model artifact contract](docs/model-artifact-contract.md) describes Hugging Face export and validation with `python -m queroquero.train validate --artifact PATH`.

## Data access

Source data, caches, prepared shards, run outputs, checkpoints and model weights stay outside Git. GigaVerbo and its derivatives are marked `internal_research_only`. Review the permissions of every contributing corpus before distributing any derived artifact.
