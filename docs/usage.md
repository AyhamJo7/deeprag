# Usage Guide

This guide provides detailed instructions on how to use the `deeprag` CLI.

## Configuration

All training and evaluation runs are configured via YAML files located in `deprag/configs`. The main configuration file is `defaults.yaml`, which sets the default data, model, and training configurations.

You can override any setting from the command line using Hydra's syntax. For example, to change the learning rate:

```bash
deeprag train-dsi train.learning_rate=1.0e-4
```

## Commands

### `prepare-data`

This command prepares the datasets and document stores.

**Usage:**
```bash
deeprag prepare-data --config-name=data/<dataset_name>
```

-   `dataset_name`: Can be `hotpotqa` or `synthetic`.

This script will download data if necessary and create a `docstore.jsonl` file in the path specified in the data config.

### `train-dsi`

Pre-trains the Differentiable Search Index.

**Usage:**
```bash
deeprag train-dsi [hydra overrides]
```

**Example:**
```bash
deeprag train-dsi data=hotpotqa model=dsi_small train.batch_size=64
```

### `train-agent`

Trains the agent using PPO.

**Usage:**
```bash
deeprag train-agent [hydra overrides]
```

**Example:**
```bash
deeprag train-agent data=hotpotqa model=agent_small train=agent_ppo
```

### `evaluate-model`

Evaluates a trained model.

**Usage:**
```bash
deeprag evaluate-model [hydra overrides]
```

This command will load a checkpoint, run inference on the test set, and compute metrics like Exact Match, F1, and average retrievals per query.
