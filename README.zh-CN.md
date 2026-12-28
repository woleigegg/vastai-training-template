<h1 align="center">Vast Lab</h1>

<p align="center">在一台 Vast.ai 机器上开始训练，换一台 GPU 从检查点继续。</p>

<p align="center">
  <a href="https://github.com/woleigegg/vastai-training-template/actions/workflows/checks.yml"><img src="https://github.com/woleigegg/vastai-training-template/actions/workflows/checks.yml/badge.svg" alt="Checks"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3269a8" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-087e6b" alt="MIT"></a>
</p>

<p align="center">
  <a href="https://github.com/woleigegg/vastai-training-template/generate"><strong>使用此模板</strong></a>
  &nbsp; / &nbsp;
  <a href="README.md">English</a>
  &nbsp; / &nbsp;
  <a href="examples/fashion_mnist.py">训练示例</a>
  &nbsp; / &nbsp;
  <a href="AGENTS.md">Agent 操作指南</a>
</p>

Vast Lab 是一个适合竞价 GPU 的 Python 训练模板。训练循环由你编写，本地 `lab` 命令通过 SSH 分发已提交的代码，固定数据集和模型版本，把检查点保存到 Hugging Face Hub。即使换了机器，训练指标也会续写到同一个 SwanLab 实验。

![Lab 在两台 GPU 之间通过 Hugging Face 传递检查点](docs/flow.svg)

**你或 AI Agent 决定租哪台机器、报多少价。** Lab 只接管指定的实例，不会自动出价或租用下一台机器。预览示例不需要云端账号或 GPU。

## 快速开始

### 1. 预览示例

[使用此模板创建仓库](https://github.com/woleigegg/vastai-training-template/generate)，克隆后进入仓库根目录。准备 [uv](https://docs.astral.sh/uv/getting-started/installation/)、Git 和 OpenSSH。Lab 需要 Python 3.11 或更高版本。

```sh
uv sync --locked
uv run lab plan --task examples/fashion_mnist.toml
```

首次同步依赖需要联网。`plan` 在本地列出任务、GPU 偏好、预算和缺失配置，不调用云端服务。本机无需安装 PyTorch。

### 2. 配置账号

在终端运行 `uv run lab auth`。用方向键和回车选择服务，密钥输入不回显，留空即可跳过。相同配置名的项目共用[系统凭据库](https://keyring.readthedocs.io/)中的密钥。

| 平台 | 准备工作 |
| --- | --- |
| [Vast.ai](https://cloud.vast.ai/manage-keys/) | 保存 API 密钥或沿用官方 CLI 登录，并[登记 SSH 公钥](https://docs.vast.ai/guides/instances/connect/ssh) |
| [Hugging Face](https://huggingface.co/settings/tokens) | 准备能读取输入、写入输出的令牌，建议[创建私有模型仓库](https://huggingface.co/new)并确保至少有一次提交 |
| [SwanLab](https://swanlab.cn/) | 保存 API 密钥，在 [lab.toml](lab.toml) 里指定项目名 |

复制 [.env.example](.env.example) 为 `.env`，把输出仓库改成自己的地址。

```dotenv
LAB_HF_REPO=your-account/checkpoints
```

`LAB_HF_REPO` 优先于 `lab.toml` 的 `storage.repo`。这里填仓库标识，切勿填密钥。可用 `LAB_PROFILE` 区分账号，用 `LAB_SSH_KEY` 指定私钥路径。凭证按终端环境变量、项目 `.env`、系统凭据库的顺序读取。无交互环境可直接提供 `VAST_API_KEY`、`HF_TOKEN` 和 `SWANLAB_API_KEY`。

```sh
uv run lab auth status
uv run lab check demo-01 --task examples/fashion_mnist.toml
```

`check` 核对 Git 快照、解析输入版本并检查 HF 写权限，不会启动训练，也不验证 SSH 和 SwanLab 连通性。执行前先提交已跟踪文件的变更。

### 3. 在已有 GPU 上运行

选择支持 SSH 且配有 Python 3.11+ 的 Linux 模板。示例使用 [PyTorch (Vast)](https://docs.vast.ai/pytorch)。已登录时直接使用[官方 CLI](https://docs.vast.ai/cli/hello-world)。密钥存在系统凭据库时，运行 `uv run lab auth exec vastai ...` 将 Vast 密钥交给官方 CLI。竞价原则见 [AGENTS.md](AGENTS.md)。

将 `12345678` 替换为 Vast 创建成功后返回的**实例 ID**。

```sh
uv run lab run demo-01 --task examples/fashion_mnist.toml --instance 12345678
```

> [!IMPORTANT]
> **Lab 不会销毁实例。** 已移除 `--on-exit`，请从旧命令中删去这个选项及其值。正常完成、异常、Ctrl+C 或预检失败后，实例都可能继续计费。启动前安排独立巡检。控制器退出后，由你或 Agent 核验训练进程、存档和费用，再决定继续、停机或释放。断开 SSH 可能影响远端进程。

| 本地事件 | 巡检动作 |
| --- | --- |
| `completed` | 进程正常返回。核验最终权重、报告、检查点和账单后再处理实例。 |
| `interrupted` | 查看异常、Vast 状态、会话锁和远端进程。单次 `missing`、空记录或查询失败都不能证明实例已丢失。 |
| `limit_reached`、`stop_unconfirmed` | 立即核对是否仍在计费。只有控制器检测到单机租金或时长到限且复核实例身份后，才会尝试停机保盘。 |
| `stopped` | 已确认停机。核对磁盘费用和未上传的存档。 |

以上事件带有 `needs_review: true`，供巡检读取。`lab status` 不会主动唤醒 Agent。控制器退出后不再执行预算检查，巡检必须独立核算总预算，预留下一次检查前的租金和流量费用。

### 4. 换机恢复

确认旧任务已退出且不会自行重启。沿用原来的 Git 提交、任务文件、HF 仓库、SwanLab 项目与实验 ID，把下方实例 ID 换成新机器的 ID。

```sh
uv run lab check demo-01 --task examples/fashion_mnist.toml --resume
uv run lab resume demo-01 --task examples/fashion_mnist.toml --instance 23456789 --from-hub
uv run lab status demo-01
```

`--from-hub` 使用独立工作目录和空 HF 缓存，同机仍使用原会话锁。省略时，Lab 优先读取步数等于或高于 HF 的本地存档。任务负责核验文件内容。`status` 显示 `.lab/` 中最后一条本地事件。实时状态请查看 Vast 控制台。

## 接入自己的任务

默认训练入口留空。将任务模块和配置放在仓库根目录下任意可导入的位置。删除 `examples/` 不影响调度器。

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

入口是 Python 函数 `main(run)`。每次运行或恢复时使用 `--task tasks/classifier.toml`。任务文件只接受 `job`、`inputs` 和 `params` 三个区段，整体替换 `lab.toml` 中对应的配置。机器偏好、凭证、存储策略和预算独立管理。

| [Run 接口](src/lab/runtime.py) | 用途 |
| --- | --- |
| `run.id`、`run.params`、`run.inputs` | 实验 ID、参数和[固定版本的输入快照](https://huggingface.co/docs/huggingface_hub/en/guides/download)目录 |
| `run.resume_dir`、`run.step` | 检查点目录和步数，首次运行时为 `None` 和 `-1` |
| `run.log(metrics, step=n)` | 记录显式步数的标量指标。请为 Lab 保留 `hardware/` 和 `hardware_*` 指标名 |
| `run.checkpoint_due()` | 判断是否达到本地保存间隔，训练循环需主动调用保存接口 |
| `run.save_checkpoint(folder, step=n, sync=True)` | 复制完整目录，步数须严格递增。`sync=True` 强制立即提交到 HF |
| `run.flush()`、`run.publish_weights(folder)` | 同步最新检查点，或单独发布最终权重 |

任务自行保存与加载完整状态。通常包括模型、优化器、学习率调度器、数据位置和随机数状态。可参考 [Fashion-MNIST 代码](examples/fashion_mnist.py)和[任务配置](examples/fashion_mnist.toml)。

## 中断后能保留什么？

- **代码**来自 `git archive HEAD`。远端无需 GitHub 凭证。未跟踪文件、子模块内容和 Git LFS 实体不会随包发送。
- **检查点**位于 `runs/<id>/checkpoints/<step>/`。文件和 `state.json` 通过[同一次提交](https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api#huggingface_hub.HfApi.create_commit)更新。每次启动或恢复后的首次保存立即同步。HF 当前目录保留最近两份，提交成功后本地才清理至最近两份。请为两次同步间的快照留足磁盘。重新发布权重时必须包含已有清单中的全部文件。
- **训练进度**取决于最近一次完整存档。默认每 5 分钟提示本地保存。首次保存、距上次上传满 30 分钟后的下一次保存、任务正常返回时会同步待上传的状态。换机只能恢复已经上传的进度。
- **实验指标**沿用原 SwanLab 实验 ID。从检查点恢复时，原实验必须存在。中断期间缺失的采样点无法补录。

<details>
<summary><strong>用示例 CNN 复现一次冷恢复</strong></summary>

示例按照[原作者公布的校验值](https://github.com/zalandoresearch/fashion-mnist)核对 [IDX 数据文件](https://huggingface.co/datasets/Beccsss/fashion-mnist-data/tree/5c67cabaf0a4e8265ed7863d8097cda393c8973c)。训练集 55,000 张，验证集 5,000 张，独立测试集 10,000 张。

新建实验前，将示例 TOML 的 `simulate_preemption` 设为 `true` 并提交。按示例默认参数，任务在第 860 步上传检查点，在第 865 步强制终止自己的训练进程。此时命令非零退出符合预期。检查 HF 存档，然后按上面的第 4 步恢复。

对照日志中的 `SAVED` 和 `RESTORE` 文件摘要，再比较两次 `REPLAY` 的损失和参数摘要。GPU 或软件版本不同可能带来数值差异。演练在下一次记录指标前中断，未覆盖云端指标已领先检查点的情况。

</details>

<details>
<summary><strong>SwanLab 上传模式与硬件监控</strong></summary>

在 [lab.toml](lab.toml) 设置 `swanlab.transport`。每次启动 Worker 时选择一次路径。

新建的硬件图表使用 SwanLab 默认的 **Step** 横轴。若历史图表能导出数据却显示空白，请在对应硬件分区或图表设置中将 X 轴数据源改为 **Step**，或从下拉菜单重新选择 **Relative Time**。已有图表的[指标定义](https://docs.swanlab.cn/api/py-define_metric.html)不会在下一次训练时自动更新。无需重新上传数据。

| 模式 | 上传方式 | SwanLab 密钥 |
| --- | --- | --- |
| `auto`（默认） | 优先直连，遇到 [SDK 判定的临时启动故障](https://docs.swanlab.cn/api/py-init.html)时切换到 SSH，包括 HTTP 522 | 尝试直连时已发送到实例 |
| `direct` | 只能由远端上传，初始化失败即报错 | 发送到实例 |
| `ssh` | 通过现有 SSH 连接传回远端数据，由本机 SDK 上传 | 仅留在本机 |

中继关闭本机硬件探针，支持有限数值标量、显式步数和图表定义，不转发媒体或任务自行调用的 SDK 函数。训练过程中不热切换。权限或配置错误会直接报错。

打开自定义图表中的 **Hardware** 可查看利用率、实例 ID、训练进度、磁盘余量和下载速度。收发流量从本次 Worker 开始采样时计算，重启后重新计数，结算以实际账单为准。各个 **Hardware M…** 分组展示对应机器的内存、显存、温度和功耗。[独立监控模块](src/lab/monitor.py)默认每 5 秒采样一次，即使 [SwanLab 在恢复时关闭原生采集](https://github.com/SwanHubX/SwanLab/blob/v0.10.7/swanlab/sdk/cmd/init.py#L635-L646)，自定义指标仍可续写。缺少 NVML 时继续采集 CPU 和内存。

</details>

<details>
<summary><strong>环境、信任边界与费用</strong></summary>

`uv.lock` 锁定本机工具。远端优先使用 `/venv/main/bin/python`，否则使用 `python3`。`missing` 通过 pip 安装所需的 Worker 依赖，`environment.install = "preinstalled"` 跳过安装。训练所需的依赖由选定的镜像提供。

只在信任的主机和镜像上运行，尽量缩小令牌权限。HF 令牌会传给实例，Vast 账户密钥和 SSH 私钥留在本机。不要提交凭证、数据集或检查点。

Lab 从实例创建时间起估算单机成本，包括等待时间和流量预留。抢占后会等待原机重新获得 GPU。若本机断线，无法保证回收。跨机总支出以 [Vast 实际账单](https://docs.vast.ai/guides/reference/billing)为准。

</details>

## 参与贡献

本地检查和模块职责见 [CONTRIBUTING.md](CONTRIBUTING.md)。模板采用 [MIT 许可证](LICENSE)。数据集、模型和容器镜像沿用各自的许可条款。
