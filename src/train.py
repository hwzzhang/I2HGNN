"""Train and evaluate I2HGNN for one benchmark condition."""

import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.nn import functional as F

from data import load_benchmark, random_split
from experiments import EXPERIMENTS
from model import I2HGNN


def fit_split(model, features, labels, split, config):
    train, valid, test = split
    model.reset_parameters()
    optimizer_type = torch.optim.AdamW if config.optimizer == "adamw" else torch.optim.Adam
    optimizer = optimizer_type(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [2000, 2000], gamma=0.5)
    best_accuracy = -1.0
    best_loss = float("inf")
    best_epoch = 0
    best_prediction = None

    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(features)
        if config.label_smoothing:
            loss = F.cross_entropy(logits[train], labels[train], label_smoothing=config.label_smoothing)
        else:
            loss = F.nll_loss(F.log_softmax(logits, dim=-1)[train], labels[train])
        loss.backward()
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            output = F.log_softmax(model(features), dim=-1)
            prediction = output.argmax(dim=-1)
            accuracy = prediction[valid].eq(labels[valid]).float().mean().item()
            valid_loss = F.nll_loss(output[valid], labels[valid]).item() if config.loss_tiebreak else float("inf")
        if accuracy > best_accuracy or (accuracy == best_accuracy and valid_loss < best_loss):
            best_epoch, best_accuracy, best_loss = epoch, accuracy, valid_loss
            best_prediction = prediction

    correct = best_prediction[test].eq(labels[test]).sum().item()
    return best_epoch, 100 * best_accuracy, 100 * correct / test.numel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=EXPERIMENTS, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="PyTorch device, such as cpu or cuda:0")
    parser.add_argument("--runs", type=int, default=20, help="Number of independent train/validation/test splits")
    args = parser.parse_args()
    config = EXPERIMENTS[args.dataset]
    if args.runs < 1:
        parser.error("--runs must be positive")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        parser.error("--device must identify a CPU or CUDA device")
    if device.type == "cuda" and (
        not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        parser.error(f"CUDA device {device} is unavailable")

    features, labels, incidence = load_benchmark(config, args.data_dir)
    model = I2HGNN(features.size(1), int(labels.max()) + 1, incidence, config).to(device)
    features = features.to(device)
    device_labels = labels.to(device)
    print(f"I2HGNN | {args.dataset} | {device} | {args.runs} runs | {config.epochs} epochs", flush=True)

    split_rng = np.random.default_rng()
    test_scores = []
    for run in range(args.runs):
        split = tuple(indices.to(device) for indices in random_split(labels, split_rng))
        epoch, valid, test = fit_split(model, features, device_labels, split, config)
        test_scores.append(test)
        print(f"Run {run + 1:2d} | epoch {epoch:4d} | validation {valid:6.2f}% | test {test:6.2f}%", flush=True)

    deviation = stdev(test_scores) if len(test_scores) > 1 else 0.0
    print(f"Test accuracy {mean(test_scores):.2f}% ± {deviation:.2f}%")


if __name__ == "__main__":
    main()
