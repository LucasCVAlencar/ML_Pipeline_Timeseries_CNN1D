"""Train a small window-based regressor for arbitrary input/output columns."""

import random

import numpy as np
import torch

if __package__.startswith("generic."):
    from ..model import CNN1DSeriesPredictor
else:
    from model import CNN1DSeriesPredictor


def train_model(
    train_set,
    validation_set,
    output_dir,
    input_columns,
    target_columns,
    scalers,
    window_steps,
    epochs=100,
    patience=10,
    batch_size=64,
    learning_rate=0.001,
    hidden_features=128,
    dense_layer_sizes=(128, 64),
    dropout=0.1,
    temporal_kernel_size=3,
    seed=42,
    device_name="auto",
):
    if epochs <= 0 or patience <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError(
            "epochs, patience, batch_size, and learning_rate must be positive."
        )
    if not dense_layer_sizes or any(size <= 0 for size in dense_layer_sizes):
        raise ValueError("dense_layer_sizes must contain positive integers.")
    if device_name not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'.")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device_name == "cuda" or (
        device_name == "auto" and torch.cuda.is_available()
    ):
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model_config = {
        "window_steps": window_steps,
        "input_features": len(input_columns),
        "output_features": len(target_columns),
        "hidden_features": hidden_features,
        "dense_layer_sizes": list(dense_layer_sizes),
        "dropout": dropout,
        "temporal_kernel_size": temporal_kernel_size,
    }
    model = CNN1DSeriesPredictor(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    train_inputs = torch.as_tensor(train_set["inputs"], device=device)
    train_targets = torch.as_tensor(train_set["targets"], device=device)
    train_mask = torch.as_tensor(train_set["target_mask"], device=device)
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_inputs), device=device)
        batch_losses = []
        for indices in permutation.split(batch_size):
            batch_mask = train_mask[indices]
            if not batch_mask.any():
                continue
            predictions = model(train_inputs[indices]).squeeze(1)
            squared_errors = (predictions - train_targets[indices]).square()
            loss = squared_errors[batch_mask].mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))
        if not batch_losses:
            raise ValueError("Training data contains no valid output values.")

        validation_loss = _evaluate(model, validation_set, device, batch_size)
        epoch_row = {
            "epoch": epoch,
            "train_loss": float(np.mean(batch_losses)),
            "validation_loss": validation_loss,
        }
        history.append(epoch_row)
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss {epoch_row['train_loss']:.6g} | "
            f"validation loss {validation_loss:.6g}"
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model checkpoint.")
    model.load_state_dict(best_state)
    checkpoint = {
        "model_state_dict": best_state,
        "model_config": model_config,
        "input_columns": list(input_columns),
        "target_columns": list(target_columns),
        "scalers": {
            name: np.asarray(values).tolist()
            for name, values in scalers.items()
        },
        "best_epoch": best_epoch,
    }
    torch.save(checkpoint, output_dir / "model.pt")
    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "device": device,
        "batch_size": batch_size,
    }


def predict(model, data_set, device, batch_size=64):
    model.eval()
    inputs = torch.as_tensor(data_set["inputs"], device=device)
    predictions = []
    with torch.no_grad():
        for batch in inputs.split(batch_size):
            predictions.append(model(batch).squeeze(1).cpu().numpy())
    return np.concatenate(predictions, axis=0)


def _evaluate(model, data_set, device, batch_size):
    target_mask = np.asarray(data_set["target_mask"], dtype=bool)
    if not target_mask.any():
        raise ValueError("Validation data contains no valid output values.")
    predictions = predict(model, data_set, device, batch_size)
    targets = np.asarray(data_set["targets"])
    return float(np.mean(np.square(predictions[target_mask] - targets[target_mask])))
