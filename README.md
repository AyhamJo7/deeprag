<div align="center">

<img src=".github/assets/banner.png" alt="DeepRAG" width="800" />

# DeepRAG

**Retrieval-augmented generation where retrieval is learned, not looked up.**

A T5 *Differentiable Search Index* maps questions straight to document IDs, and a PPO-trained
agent decides *when* retrieval is worth its cost.

[![CI](https://github.com/AyhamJo7/deeprag/actions/workflows/ci.yml/badge.svg)](https://github.com/AyhamJo7/deeprag/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Config: Hydra](https://img.shields.io/badge/config-Hydra-89b8cd)](https://hydra.cc)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

[Why](#why-deeprag) · [How it works](#how-it-works) · [Quickstart](#quickstart) · [CLI](#cli-reference) · [Configuration](#configuration) · [Layout](#repository-layout) · [Status](#status)

</div>

---

## Why DeepRAG

A standard RAG pipeline bolts a *discrete* retriever (BM25, FAISS) onto a generator. The
retriever never sees the generator's loss, and it fires on every query, even when the model
already knows the answer.

DeepRAG changes both halves of that contract:

| Standard RAG | DeepRAG |
| --- | --- |
| External index, searched at inference time | The index lives in the model weights (a **DSI**) |
| Retriever is frozen or trained separately | Retriever receives gradients from the end-to-end task |
| Always retrieves, or follows a hand-written rule | An RL **policy** learns when to retrieve |
| Cost of retrieval is invisible to training | Every retrieval carries an explicit **reward penalty** |

The trade-off it optimises is the one that matters in production: **answer quality versus
number of retrievals per question.**

## How it works

```mermaid
flowchart LR
    Q([Question]) --> A

    subgraph Loop["Generation loop (one MDP episode)"]
        direction LR
        A["Agent<br/>(Transformer + value head)"] -->|"emits &lt;RET&gt;"| D["DSI<br/>(T5: query → doc ID)"]
        D -->|"retrieved document<br/>appended to context"| A
        A -->|"content token"| A
    end

    A --> Ans([Answer])
    Ans --> R["Reward<br/>task score − retrieval penalty"]
    R -.->|PPO update| A
    R -.->|"joint phase: gradients"| D
```

**Three components** (details in [`docs/architecture.md`](docs/architecture.md)):

1. **DSI** ([`deprag/models/dsi.py`](deprag/models/dsi.py)): an encoder-decoder T5 trained on
   `(query, doc_id)` pairs. Its parameters *are* the index.
2. **Agent** ([`deprag/models/agent.py`](deprag/models/agent.py)): a generator whose vocabulary
   is extended with a special retrieval token, `<RET>`, plus a value head for PPO. Emitting
   `<RET>` triggers a DSI lookup; the retrieved document is appended to the context and
   generation continues.
3. **MDP and rewards** ([`deprag/rl/`](deprag/rl)): generation is framed as a Markov decision
   process. The reward combines task performance (exact match, or ROUGE-L) with a
   per-retrieval penalty (`retrieval_penalty`, default `0.1`).

**Three training phases**, each its own CLI command (implementation status in
[Status](#status)):

| Phase | Command | Objective |
| --- | --- | --- |
| 1. DSI pre-training | `train-dsi` | Supervised `(query, doc_id)` mapping |
| 2. Agent RL | `train-agent` | PPO on task reward minus retrieval cost |
| 3. Joint fine-tuning | `train-joint` | PPO for the agent, task gradients flow back into the DSI |

## Quickstart

Requires Python 3.10+. Training needs a GPU; the unit and smoke tests run on CPU.

```bash
git clone https://github.com/AyhamJo7/deeprag.git
cd deeprag

python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,viz]"
```

Build the tiny synthetic document store and run the CPU test suite, exactly as CI does:

```bash
deeprag prepare-data --config-name=data/synthetic
pytest
```

Run one DSI pre-training step end to end on CPU (the same overrides as
[`tests/smoke/test_smoke_train.py`](tests/smoke/test_smoke_train.py)):

```bash
deeprag train-dsi data=synthetic model=dsi_small train=dsi_pretrain \
  train.max_steps=1 train.batch_size=1 device=cpu
```

Train on [HotpotQA](https://hotpotqa.github.io) (GPU recommended):

```bash
deeprag prepare-data --config-name=data/hotpotqa
deeprag train-dsi    data=hotpotqa model=dsi_small train=dsi_pretrain
deeprag train-agent  data=hotpotqa model=agent_small train=agent_ppo
```

`train-joint` and `evaluate-model` are wired into the CLI but are still stubs; see
[Status](#status).

Prefer a notebook? [`notebooks/01_quickstart.ipynb`](notebooks/01_quickstart.ipynb) walks
through the same flow.

## CLI reference

`deeprag` is a [Typer](https://typer.tiangolo.com) app; every command forwards its extra
arguments to [Hydra](https://hydra.cc) as config overrides.

| Command | What it does | State |
| --- | --- | --- |
| `prepare-data` | Download and preprocess a dataset and build the `docstore.jsonl` document store | Implemented |
| `train-dsi` | Pre-train the Differentiable Search Index | Implemented, smoke-tested on CPU |
| `train-agent` | Train the retrieval policy with PPO | Implemented |
| `train-joint` | Jointly fine-tune the DSI and the agent | Stub (logs a warning) |
| `evaluate-model` | Score a checkpoint: exact match, F1 and average retrievals per query | Stub (logs a warning) |

`--config-name=<group>/<file>` selects the root config for a command (as in `prepare-data`
above); everything else is a Hydra override such as `train.max_steps=10`.

## Configuration

Configs live in [`deprag/configs/`](deprag/configs) and compose four groups:

| Group | Options | Notes |
| --- | --- | --- |
| `data` | `synthetic`, `hotpotqa` | `synthetic` is for tests and smoke runs |
| `model` | `dsi_small`, `agent_small` | |
| `train` | `dsi_pretrain`, `agent_ppo`, `joint_finetune` | learning rate, steps, batch size, `retrieval_penalty` |
| top level | `seed`, `device`, `distributed` | `device` is `cuda` by default; use `cpu` for local runs |

Every run writes to `outputs/<date>/<time>/` and logs through Hydra's colorlog.

## Evaluation

[`deprag/eval/`](deprag/eval) provides the building blocks: **exact match** and **token-level
F1** ([`metrics.py`](deprag/eval/metrics.py)), a BM25 baseline
([`baselines.py`](deprag/eval/baselines.py)) and a plot of per-step retrieval decisions
([`viz.py`](deprag/eval/viz.py)). The `evaluate-model` command that ties them to a trained
checkpoint, including average retrievals per query, is not implemented yet. Tuning rewards
means watching both axes: improving accuracy often costs retrievals, and the reverse.

## Repository layout

```text
deprag/
├── cli.py            Typer entry point (the `deeprag` command)
├── configs/          Hydra configs: data/, model/, train/, defaults.yaml
├── data/             loaders, collators, document store, preparation
├── models/           DSI, agent, policy/value heads, tokenizer utilities
├── rl/               MDP, rollouts, PPO trainer, buffers, rewards
├── trainers/         train_dsi, train_agent, train_joint
├── eval/             metrics, BM25 baseline, evaluation, visualisation
└── utils/            seeding, I/O, logging, distributed helpers
docs/                 architecture, usage, FAQ
tests/                unit, model, RL and smoke tests (CPU only)
```

Note that the Python package is `deprag`; the project and command are `deeprag`.

## Development

```bash
make setup     # install in editable mode and set up pre-commit
make lint      # ruff and black through pre-commit
make test      # full test suite
```

CI runs `ruff check`, `black --check` and `pytest` on every push and pull request.
Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md), and
[SECURITY.md](SECURITY.md) for reporting vulnerabilities.

## Status

DeepRAG is research code under active development. **No benchmark results are published
yet**, so treat the design as a hypothesis under test rather than a claimed improvement.

| Area | State |
| --- | --- |
| DSI pre-training loop | Working; covered by a one-step CPU smoke test |
| Agent PPO loop (rollouts, rewards, PPO trainer) | Implemented; not yet covered by an end-to-end test |
| Joint DSI and agent fine-tuning | Stub: the orchestration is sketched in `train_joint.py` |
| Evaluation command | Stub: metrics and baselines exist, the checkpoint-to-metrics path does not |

Known gaps are tracked in the code as comments rather than hidden: for example, the agent
trainer still has to register the `<RET>` token on the tokenizer itself. These gaps come
before any benchmark claim.

## License

Apache-2.0. See [LICENSE](LICENSE).
