"""Fashion-MNIST classifier with optional hard interruption and deterministic replay."""

import gzip
import hashlib
import os
import signal
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from lab.runtime import Run

# Published by https://github.com/zalandoresearch/fashion-mnist
FILES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def load_split(root, split, count):
    def read(name, offset):
        raw = (root / name).read_bytes()
        if hashlib.md5(raw, usedforsecurity=False).hexdigest() != FILES[name]:
            raise ValueError(f"Unexpected Fashion-MNIST data: {name}")
        return torch.frombuffer(bytearray(gzip.decompress(raw)), dtype=torch.uint8, offset=offset)

    x = read(f"{split}-images-idx3-ubyte.gz", 16).reshape(count, 1, 28, 28)
    y = read(f"{split}-labels-idx1-ubyte.gz", 8).reshape(count)
    return x.cuda().float().div_(255), y.cuda().long()


def classifier():
    layers = []
    channels = 1
    for out in (32, 64, 128):
        for _ in range(2):
            layers.extend(
                [nn.Conv2d(channels, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU()]
            )
            channels = out
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(0.25), nn.Linear(128 * 3 * 3, 10))


@torch.inference_mode()
def evaluate(model, images, labels):
    model.eval()
    scores = torch.cat([model(batch) for batch in images.split(512)])
    return F.cross_entropy(scores, labels).item(), (
        scores.argmax(1) == labels
    ).float().mean().item()


def fingerprint(model):
    digest = hashlib.sha256()
    for tensor in model.state_dict().values():
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main(run: Run):
    p = run.params
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(p["seed"])
    print("GPU", torch.cuda.get_device_name(0), "torch", torch.__version__, flush=True)
    images, labels = load_split(run.inputs["fashion"], "train", 60000)
    test_x, test_y = load_split(run.inputs["fashion"], "t10k", 10000)
    split = torch.randperm(60000, generator=torch.Generator().manual_seed(p["seed"])).cuda()
    train, val = split[:55000], split[55000:]
    model = classifier().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["learning_rate"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=p["epochs"])
    first, step = 0, 0
    if run.resume_dir is not None:
        path = run.resume_dir / "train.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        first, step = state["epoch"], state["step"]
        if step != run.step:
            raise ValueError("Checkpoint step does not match the Hub manifest")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        print("RESTORE", first, step, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)

    save_dir = Path("checkpoints")
    save_dir.mkdir(exist_ok=True)
    for epoch in range(first + 1, p["epochs"] + 1):
        model.train()
        started = time.perf_counter()
        order = train[torch.randperm(len(train), device="cuda")]
        total = torch.zeros(2, device="cuda")
        seen = 0
        batches = order.split(p["batch_size"])
        for i, ids in enumerate(batches, start=1):
            x, y = images[ids], labels[ids]
            dy, dx = torch.randint(5, (2,)).tolist()
            x = F.pad(x, (2, 2, 2, 2))[:, :, dy : dy + 28, dx : dx + 28]
            x = torch.where(torch.rand(len(ids), 1, 1, 1, device="cuda") < 0.5, x.flip(3), x)
            optimizer.zero_grad(set_to_none=True)
            scores = model(x)
            loss = F.cross_entropy(scores, y)
            loss.backward()
            optimizer.step()
            step += 1
            total[0] += loss.detach() * len(ids)
            total[1] += (scores.detach().argmax(1) == y).sum()
            seen += len(ids)
            if epoch == p["checkpoint_epochs"] + 1 and i == 5:
                print("REPLAY", step, loss.item(), fingerprint(model), flush=True)
                if p["simulate_preemption"] and run.resume_dir is None:
                    print("SIMULATED_PREEMPTION", step, flush=True)
                    os.kill(os.getpid(), signal.SIGKILL)
            if i % p["log_steps"] == 0 or i == len(batches):
                avg_loss, accuracy = (total / seen).tolist()
                metrics = {
                    "train/loss": avg_loss,
                    "train/accuracy": accuracy,
                    "train/lr": optimizer.param_groups[0]["lr"],
                }
                if i == len(batches):
                    val_loss, val_acc = evaluate(model, images[val], labels[val])
                    seconds = time.perf_counter() - started
                    metrics.update(
                        {
                            "val/loss": val_loss,
                            "val/accuracy": val_acc,
                            "epoch": epoch,
                            "perf/images_per_second": len(train) / seconds,
                        }
                    )
                    print("EPOCH", epoch, step, val_loss, val_acc, round(seconds, 2), flush=True)
                run.log(metrics, step=step)
                total.zero_()
                seen = 0
        schedule.step()
        if epoch % p["checkpoint_epochs"] == 0 or epoch == p["epochs"]:
            path = save_dir / "train.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(),
                    "epoch": epoch,
                    "step": step,
                    "cpu_rng": torch.get_rng_state(),
                    "gpu_rng": torch.cuda.get_rng_state(),
                },
                path,
            )
            run.save_checkpoint(save_dir, step=step, sync=True)
            print("SAVED", epoch, step, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)

    test_loss, test_acc = evaluate(model, test_x, test_y)
    run.log({"test/accuracy": test_acc, "test/loss": test_loss}, step=step + 1)
    print("TEST", test_loss, test_acc, flush=True)
    weights = Path("weights")
    weights.mkdir(exist_ok=True)
    torch.save(model.state_dict(), weights / "fashion-cnn.pt")
    run.publish_weights(weights)
