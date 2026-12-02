import math
import torch
import torch.nn.functional as F


def calc_loss_batch(input_batch, target_batch, model, device, ignore_index=-100):
  """Calcula a perda (Cross Entropy) para um único lote de dados (próximo token / instruções)."""
  input_batch, target_batch = input_batch.to(device), target_batch.to(device)

  logits = model(input_batch)
  logits_flat = logits.flatten(0, 1)
  targets_flat = target_batch.flatten()

  loss = F.cross_entropy(logits_flat, targets_flat, ignore_index=ignore_index)
  return loss


def calc_loss_loader(
    data_loader, model, device, num_batches=None, ignore_index=-100
):
  """Calcula a perda média sobre os conjuntos de treinamento, validação ou teste."""
  total_loss = 0.0
  if num_batches is None:
    num_batches = len(data_loader)
  else:
    num_batches = min(num_batches, len(data_loader))

  if num_batches == 0:
    return float("nan")

  for i, (input_batch, target_batch) in enumerate(data_loader):
    if i < num_batches:
      loss = calc_loss_batch(
          input_batch, target_batch, model, device, ignore_index=ignore_index
      )
      total_loss += loss.item()
    else:
      break

  return total_loss / num_batches


def evaluate_metrics(model, train_loader, val_loader, device, ignore_index=-100):
  """Mede a perda e calcula a perplexidade nos conjuntos de treino e validação."""
  model.eval()

  with torch.no_grad():
    train_loss = calc_loss_loader(
        train_loader, model, device, ignore_index=ignore_index
    )
    val_loss = calc_loss_loader(
        val_loader, model, device, ignore_index=ignore_index
    )

  model.train()

  try:
    train_perplexity = math.exp(train_loss)
  except OverflowError:
    train_perplexity = float("inf")

  try:
    val_perplexity = math.exp(val_loss)
  except OverflowError:
    val_perplexity = float("inf")

  return train_loss, val_loss, train_perplexity, val_perplexity


# =====================================================================
# FUNÇÕES PARA CLASSIFICAÇÃO (ÚLTIMO TOKEN)
# =====================================================================


def calc_cls_loss_batch(input_batch, target_batch, model, device):
  """Calcula a perda de classificação usando o último token da sequência."""
  input_batch, target_batch = input_batch.to(device), target_batch.to(device)
  logits = model(input_batch)[:, -1, :]
  return F.cross_entropy(logits, target_batch)


def calc_cls_loss_loader(data_loader, model, device, num_batches=None):
  """Calcula a perda média de classificação sobre um DataLoader."""
  total_loss = 0.0
  if len(data_loader) == 0:
    return float("nan")

  num_batches = (
      len(data_loader)
      if num_batches is None
      else min(num_batches, len(data_loader))
  )

  for i, (input_batch, target_batch) in enumerate(data_loader):
    if i < num_batches:
      loss = calc_cls_loss_batch(input_batch, target_batch, model, device)
      total_loss += loss.item()
    else:
      break

  return total_loss / num_batches


def calc_accuracy_loader(data_loader, model, device, num_batches=None):
  """Calcula a acurácia de classificação sobre um DataLoader."""
  model.eval()
  correct_predictions, num_examples = 0, 0
  if len(data_loader) == 0:
    return float("nan")

  num_batches = (
      len(data_loader)
      if num_batches is None
      else min(num_batches, len(data_loader))
  )

  for i, (input_batch, target_batch) in enumerate(data_loader):
    if i < num_batches:
      input_batch, target_batch = input_batch.to(device), target_batch.to(device)
      with torch.no_grad():
        logits = model(input_batch)[:, -1, :]
      predicted_labels = torch.argmax(logits, dim=-1)
      num_examples += predicted_labels.shape[0]
      correct_predictions += (predicted_labels == target_batch).sum().item()
    else:
      break

  return correct_predictions / num_examples


def evaluate_classification_metrics(
    data_loader, model, device, positive_class=1
):
  """Calcula acurácia, precisão, revocação e F1-score para classificação binária."""
  model.eval()
  all_preds, all_targets = [], []

  with torch.no_grad():
    for input_batch, target_batch in data_loader:
      input_batch = input_batch.to(device)
      logits = model(input_batch)[:, -1, :]
      preds = torch.argmax(logits, dim=-1).cpu()
      all_preds.append(preds)
      all_targets.append(target_batch.cpu())

  preds = torch.cat(all_preds)
  targets = torch.cat(all_targets)

  accuracy = (preds == targets).float().mean().item()
  tp = ((preds == positive_class) & (targets == positive_class)).sum().item()
  fp = ((preds == positive_class) & (targets != positive_class)).sum().item()
  fn = ((preds != positive_class) & (targets == positive_class)).sum().item()

  precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
  recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
  f1 = (
      2 * precision * recall / (precision + recall)
      if (precision + recall) > 0
      else 0.0
  )

  return {
      "accuracy": accuracy,
      "precision": precision,
      "recall": recall,
      "f1": f1,
  }