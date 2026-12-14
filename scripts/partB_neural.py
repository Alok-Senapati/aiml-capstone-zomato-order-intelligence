"""Train and evaluate a neural challenger using the cancellation feature map."""

import json
from pathlib import Path

import joblib
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.neural import CancelMLP
from src.reporting import split, table, write
from src.risk import operating_point, sweep


def main():
    """Train the PyTorch challenger, verify its checkpoint and compare test predictions."""
    torch.manual_seed(42)
    torch.set_num_threads(2)
    train, test = split()
    fit, val = train_test_split(train, test_size=0.2, random_state=42, stratify=train["cancelled"])
    champion = joblib.load("models/cancel_pipeline.joblib")
    threshold = json.loads(Path("models/cancel_threshold.json").read_text())["threshold"]
    transform = champion[:2]

    def tensor(frame):
        """Transform orders with the fitted champion preprocessing and return CPU float tensors.

        Args:
            frame (pd.DataFrame): Orders with the champion's required raw input columns.
        """
        return torch.tensor(transform.transform(frame), dtype=torch.float32)

    x_fit, x_val = tensor(fit), tensor(val)
    y_fit = torch.tensor(fit["cancelled"].to_numpy(), dtype=torch.float32)
    width = x_fit.shape[1]
    network = CancelMLP(width)
    count = sum(p.numel() for p in network.parameters())
    formula = (width + 1) * 64 + (64 + 1) * 32 + (32 + 1) + 2 * (64 + 32)
    assert count == formula
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(y_fit) - y_fit.sum()) / y_fit.sum())
    optimiser = torch.optim.Adam(network.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode="max", patience=2)
    loader = DataLoader(TensorDataset(x_fit, y_fit), batch_size=256, shuffle=True)
    path = Path("models/cancel_mlp.pt")
    best, stale = -1.0, 0
    history = []
    for epoch in range(1, 61):
        total = 0.0
        network.train()
        lr = optimiser.param_groups[0]["lr"]
        for features, target in loader:
            optimiser.zero_grad()
            logits = network(features)
            loss = loss_fn(logits, target)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(target)
        network.eval()
        with torch.no_grad():
            logits = network(x_val)
            score = average_precision_score(val["cancelled"], logits.sigmoid())
        history.append(
            dict(epoch=epoch, training_loss=total / len(fit), validation_AP=score, lr=lr)
        )
        schedule.step(score)
        if score > best:
            best, stale, best_logits = score, 0, logits.clone()
            torch.save(network.state_dict(), path)
        else:
            stale += 1
            if stale == 8:
                break
    restored = CancelMLP(width)
    restored.load_state_dict(torch.load(path, weights_only=True))
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(x_val), best_logits, atol=1e-6, rtol=0)
        scores = restored(tensor(test)).sigmoid().numpy()
    joblib.dump(transform, "models/cancel_mlp_preprocessing.joblib", compress=3)
    costs = sweep(val["cancelled"], best_logits.sigmoid().numpy())
    challenger_threshold = costs.loc[costs["cost_per_1000"].idxmin(), "threshold"]
    target = test["cancelled"]
    simple = champion.predict_proba(test)[:, 1]
    results = pd.DataFrame(
        [
            dict(
                model=name,
                AP=average_precision_score(target, probability),
                **operating_point(target, probability, cut),
            )
            for name, probability, cut in [
                ("Champion", simple, threshold),
                ("MLP", scores, challenger_threshold),
            ]
        ]
    )
    write(
        "reports/partB_neural_challenger.md",
        "# Neural cancellation challenger",
        f"Manual and PyTorch parameter counts both equal {count:,}. "
        "We reuse the champion's fitted order transformation as specified. The preprocessing "
        "statistics use all training orders, while the network's weights and stopping rule "
        "use separate splits. Weighted BCE uses the inner training class ratio.",
        table(pd.DataFrame(history)),
        f"Stopped after {epoch} epochs ({'patience exhausted' if stale == 8 else 'epoch cap'}). "
        "Reloaded logits agree with the best checkpoint within 1e-6.",
        table(results),
        f"Keep the champion in service. Test AP was {results.AP.iloc[0]:.4f} against "
        f"{results.AP.iloc[1]:.4f}; costs per 1,000 were INR {results.cost_per_1000.iloc[0]:.0f} "
        f"and {results.cost_per_1000.iloc[1]:.0f}. The champion already has a supported explanation workflow. "
        "The challenger would need stable gains across repeat splits to justify a second serving stack.",
    )
    print(
        f"MLP {count} parameters; {epoch} epochs; reloaded logits match; test AP {results.AP.iloc[1]:.4f}"
    )


if __name__ == "__main__":
    main()
