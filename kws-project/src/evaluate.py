"""Accuracy and loss of a model on one dataset."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(model, loader, device):
    """Returns dict(acc, loss, preds, labels)."""
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
        all_preds.append(pred.cpu())
        all_labels.append(y.cpu())
    return dict(acc=correct / total, loss=loss_sum / total,
                preds=torch.cat(all_preds), labels=torch.cat(all_labels))
