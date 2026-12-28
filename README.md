<h1 align="center">Vast Lab</h1>

<p align="center">Start training on one Vast.ai machine. Resume on another GPU.</p>

<p align="center">
  <a href="https://github.com/woleigegg/vastai-training-template/actions/workflows/checks.yml"><img src="https://github.com/woleigegg/vastai-training-template/actions/workflows/checks.yml/badge.svg" alt="Checks"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3269a8" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-087e6b" alt="MIT"></a>
</p>

<p align="center">
  <a href="https://github.com/woleigegg/vastai-training-template/generate"><strong>Use this template</strong></a>
  &nbsp; / &nbsp;
  <a href="README.zh-CN.md">简体中文</a>
  &nbsp; / &nbsp;
  <a href="examples/fashion_mnist.py">Example</a>
  &nbsp; / &nbsp;
  <a href="AGENTS.md">Agent guide</a>
</p>

Vast Lab is a Python template for interruptible GPU training. Your task controls the training loop. The local `lab` CLI ships the committed code over SSH, pins dataset and model revisions, saves checkpoints on Hugging Face Hub and keeps one SwanLab run across machine changes.

![How Lab deploys code and transfers a checkpoint between two GPUs](docs/flow.svg)

**You or your agent choose the GPU and the bid.** Lab takes an existing instance ID. It never places a bid or rents a replacement. You can inspect the example without an account or a GPU.

## Quick start

### 1. Preview the example

[Create a repository from this template](https://github.com/woleigegg/vastai-training-template/generate), clone it and open the repository root. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), Git and OpenSSH. Lab uses Python 3.11 or newer.

```sh
uv sync --locked
uv run lab plan --task examples/fashion_mnist.toml
```

The plan lists the task, GPU preferences, budget and missing settings. It does not contact the cloud. The first dependency sync needs internet access. PyTorch stays on the remote machine.

### 2. Connect your accounts

Run `uv run lab auth` in an interactive terminal. Select a provider with the arrow keys and press Enter. Input is hidden. Leave a field blank to skip it. The [OS keyring](https://keyring.readthedocs.io/) is shared by projects using the same profile.

| Provider | What to prepare |
| --- | --- |
| [Vast.ai](https://cloud.vast.ai/manage-keys/) | API key or existing CLI login, plus a [registered SSH public key](https://docs.vast.ai/guides/instances/connect/ssh) |
| [Hugging Face](https://huggingface.co/settings/tokens) | A token with read access to inputs and write access to an [initialized model repository](https://huggingface.co/new). Prefer a private repository. |
| [SwanLab](https://swanlab.cn/) | An API key and a project name in [lab.toml](lab.toml) |

Copy [.env.example](.env.example) to `.env` and set the destination locally. Replace the sample value with your own repository.

```dotenv
LAB_HF_REPO=your-account/checkpoints
```

`LAB_HF_REPO` overrides `storage.repo` in `lab.toml`. The destination is an identifier, never a token. Use `LAB_PROFILE` to switch accounts and `LAB_SSH_KEY` to specify a private key path. Shell variables take precedence over `.env`, then the keyring. Headless environments can supply `VAST_API_KEY`, `HF_TOKEN` and `SWANLAB_API_KEY` directly.

```sh
uv run lab auth status
uv run lab check demo-01 --task examples/fashion_mnist.toml
```

`check` verifies the Git snapshot, resolves input revisions and checks Hub write access. It does not start a job or verify SSH and SwanLab connectivity. Commit any tracked changes before this step.

### 3. Run on an existing GPU

Choose an SSH-enabled Linux template with Python 3.11+. The example uses [PyTorch (Vast)](https://docs.vast.ai/pytorch). Use the [official CLI](https://docs.vast.ai/cli/hello-world) directly, or `uv run lab auth exec vastai ...` to supply a Vast key from the keyring. See [AGENTS.md](AGENTS.md) for bidding guidance.

Replace `12345678` with the **instance ID** returned by Vast.

```sh
uv run lab run demo-01 --task examples/fashion_mnist.toml --instance 12345678
```

> [!IMPORTANT]
> **Lab never destroys instances.** Remove the retired `--on-exit` option and its value from old commands. Billing can continue after success, errors, Ctrl+C or failed preflight. Arrange independent monitoring before launch. You or your agent should verify the worker, saved progress and charges before resuming, stopping or releasing the instance. Losing SSH can affect the remote worker.

| Local event | What to check |
| --- | --- |
| `completed` | The process returned successfully. Verify final weights, report, checkpoints and charges before releasing anything. |
| `interrupted` | Check the error, Vast status, session lock and remote processes. A single `missing` status, empty record or failed query cannot establish that the instance is gone. |
| `limit_reached`, `stop_unconfirmed` | Check billing immediately. Only the per-instance rent or duration limit can trigger an automatic stop. Lab rechecks identity first and preserves the disk. |
| `stopped` | Stop confirmed. Check storage charges and unsynced progress. |

These events include `needs_review: true`. An independent monitor must read the events. `lab status` does not wake an agent. Budget checks end when the controller exits. Track cumulative costs separately and allow for rent and traffic until the next check.

### 4. Resume on another host

Confirm the previous worker cannot restart. Use the original Git commit, task file, Hub repository, SwanLab project and run ID. Substitute the new instance ID.

```sh
uv run lab check demo-01 --task examples/fashion_mnist.toml --resume
uv run lab resume demo-01 --task examples/fashion_mnist.toml --instance 23456789 --from-hub
uv run lab status demo-01
```

`--from-hub` creates an isolated workspace and empty Hub cache while retaining the session lock on the same host. Without it, Lab prefers local snapshots at least as recent as the Hub checkpoint. The task validates their contents. `status` reads the last local event from `.lab/`. Check the Vast console for live state.

## Bring your own task

The default entrypoint is empty. Put your module and task file anywhere under the repository root. Removing `examples/` leaves the runner intact.

```toml
# tasks/classifier.toml
[job]
entrypoint = "tasks.classifier:main"

[inputs.dataset]
type = "dataset"
repo = "your-account/dataset"
revision = "main"
patterns = ["data/*.parquet"]

[params]
batch_size = 64
```

Your entrypoint is a Python function `main(run)`. Use `--task tasks/classifier.toml` on every command. A task file owns only `job`, `inputs` and `params`. It replaces those sections in `lab.toml`. Machine preferences, credentials, storage policy and budgets stay separate.

| [Run API](src/lab/runtime.py) | Contract |
| --- | --- |
| `run.id`, `run.params`, `run.inputs` | Run ID, parameters and local paths to [pinned input snapshots](https://huggingface.co/docs/huggingface_hub/en/guides/download) |
| `run.resume_dir`, `run.step` | Latest checkpoint directory and step. A fresh run starts at `None` and `-1`. |
| `run.log(metrics, step=n)` | Log scalar metrics at an explicit training step. Reserve `hardware/` and `hardware_*` for Lab. |
| `run.checkpoint_due()` | Check whether the local save interval has elapsed. Your loop must call the save method. |
| `run.save_checkpoint(folder, step=n, sync=True)` | Copy a complete directory at a strictly increasing step. Set `sync=True` to force a Hub commit. |
| `run.flush()`, `run.publish_weights(folder)` | Push the latest snapshot or publish separate final weights. |

The task owns serialization. Include model, optimizer, scheduler, data position and random number generator states needed for your workload. See the [Fashion-MNIST task](examples/fashion_mnist.py) and [its configuration](examples/fashion_mnist.toml).

## What survives an interruption?

- **Code** comes from `git archive HEAD`. The worker receives no GitHub credentials. Untracked files, submodule contents and Git LFS payloads are outside the archive.
- **Checkpoints** live under `runs/<id>/checkpoints/<step>/`. Lab updates the files and `state.json` in [one commit](https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api#huggingface_hub.HfApi.create_commit). The first save after every launch or resume syncs immediately. The Hub tree keeps two snapshots. Local pruning to two snapshots happens only after a successful commit. Allow space for snapshots between uploads. Weight updates must include every previously published file.
- **Progress** depends on the last completed save. By default the loop gets a local save hint every five minutes. The first save, the next save after 30 minutes, and a clean return sync pending state. A replacement machine can only recover uploaded progress.
- **Metrics** use the same SwanLab experiment ID. Lab requires that experiment to exist when resuming from a checkpoint. Lost samples are not reconstructed.

<details>
<summary><strong>Reproduce a cold restart with the included CNN</strong></summary>

The example verifies its [IDX files](https://huggingface.co/datasets/Beccsss/fashion-mnist-data/tree/5c67cabaf0a4e8265ed7863d8097cda393c8973c) against the [upstream checksums](https://github.com/zalandoresearch/fashion-mnist). It uses 55,000 training, 5,000 validation and 10,000 test images.

Set `simulate_preemption = true` in the example TOML and commit **before** starting a fresh run. With the example defaults the worker uploads step 860, then kills its own training process at step 865. Expect a nonzero exit. Check the saved state, then follow step 4 above.

Compare `SAVED` and `RESTORE` file hashes, then compare `REPLAY` loss and model hashes. Different hardware or library versions can change numerical results. The drill interrupts before the next metric log. It does not cover metrics that have already advanced beyond a saved checkpoint.

</details>

<details>
<summary><strong>SwanLab transport and hardware telemetry</strong></summary>

Choose `swanlab.transport` in [lab.toml](lab.toml). Lab selects a route at worker startup.

New hardware charts use SwanLab's default **Step** axis. If a historical chart is blank but its data exports correctly, edit its X-axis source in the hardware section or chart settings. Select **Step** or reselect **Relative Time** from the dropdown. SwanLab keeps [existing chart definitions](https://docs.swanlab.cn/api/py-define_metric.html) across runs. No data upload is needed.

| Mode | Route | SwanLab key |
| --- | --- | --- |
| `auto` (default) | Try direct first. Fall back to SSH on [transient startup failures](https://docs.swanlab.cn/en/api/py-init.html), including HTTP 522. | Sent to the instance for the direct attempt |
| `direct` | Only the worker uploads. Startup errors stop the job. | Sent to the instance |
| `ssh` | The local SDK uploads numeric metrics from the worker. | Stays on the controller |

The relay disables controller hardware probes and accepts finite numeric scalars, explicit steps and chart definitions. It does not forward media or arbitrary SDK calls. There is no mid-run transport switch. Permission errors and invalid configuration still fail.

Look under **Hardware** for utilization, instance IDs, training progress, free disk space and download speed. Traffic counters start with each worker and reset on restart. Use the provider's invoices for billing. Each **Hardware M…** section contains machine-specific memory, temperature and power readings. The [independent monitor](src/lab/monitor.py) samples every five seconds by default, even when [SwanLab disables native monitoring on resume](https://github.com/SwanHubX/SwanLab/blob/v0.10.7/swanlab/sdk/cmd/init.py#L635-L646). Without NVML, CPU and memory sampling remain available.

</details>

<details>
<summary><strong>Environment, trust and cost controls</strong></summary>

`uv.lock` pins the controller environment. Remote Python defaults to `/venv/main/bin/python` when present, then `python3`. The `missing` policy runs pip for worker requirements. Set `environment.install = "preinstalled"` to skip installation. Your chosen image must provide the task dependencies.

Use trusted hosts and narrowly scoped tokens. The worker always receives the HF token. Lab keeps the Vast account key and private SSH key local. Never commit credentials, datasets or checkpoints.

Lab estimates cost per instance from creation time, including waiting and a transfer reserve. On preemption it waits for the same GPU allocation to run again. A disconnected controller cannot guarantee cleanup. Monitor [actual charges](https://docs.vast.ai/guides/reference/billing) across machines.

</details>

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for local checks and the controller–worker boundary. The template is available under the [MIT License](LICENSE). Datasets, models and container images retain their own licenses.
