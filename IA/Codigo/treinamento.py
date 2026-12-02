from avaliacao import (
    calc_accuracy_loader,
    calc_cls_loss_batch,
    calc_cls_loss_loader,
    calc_loss_batch,
    calc_loss_loader,
)
import torch


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs,
    eval_freq,
    eval_iter,
    ignore_index=-100,
):
  """
    Executa o loop de treinamento iterando por épocas e lotes,
    realizando a retropropagação e atualização dos pesos.
    """
  train_losses, val_losses, track_tokens_seen = [], [], []
  tokens_seen, global_step = 0, -1

  for epoch in range(num_epochs):
    model.train()
    for input_batch, target_batch in train_loader:
      # 1. Zera os gradientes do passo anterior
      optimizer.zero_grad()

      # 2. Calcula a função de perda (Forward pass)
      loss = calc_loss_batch(
          input_batch, target_batch, model, device, ignore_index=ignore_index
      )

      # 3. Retropropagação dos gradientes (Backward pass)
      loss.backward()

      # 4. Atualização dos pesos
      optimizer.step()

      tokens_seen += input_batch.numel()
      global_step += 1

      # Avaliação periódica do modelo
      if global_step % eval_freq == 0:
        model.eval()  # Desativa dropout para avaliação
        with torch.no_grad():
          train_loss = calc_loss_loader(
              train_loader,
              model,
              device,
              num_batches=eval_iter,
              ignore_index=ignore_index,
          )
          val_loss = calc_loss_loader(
              val_loader,
              model,
              device,
              num_batches=eval_iter,
              ignore_index=ignore_index,
          )

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        track_tokens_seen.append(tokens_seen)

        print(
            f"Época {epoch+1:02d} | Step {global_step:04d} | Train Loss:"
            f" {train_loss:.4f} | Val Loss: {val_loss:.4f}"
        )
        model.train()  # Retorna ao modo de treinamento

  return train_losses, val_losses, track_tokens_seen


def train_classifier_simple(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs,
    eval_freq,
    eval_iter,
):
  """Executa o loop de fine-tuning para classificação no último token."""
  train_losses, val_losses, train_accs, val_accs = [], [], [], []
  examples_seen, global_step = 0, -1

  for epoch in range(num_epochs):
    model.train()
    for input_batch, target_batch in train_loader:
      optimizer.zero_grad()
      loss = calc_cls_loss_batch(input_batch, target_batch, model, device)
      loss.backward()
      optimizer.step()

      examples_seen += input_batch.shape[0]
      global_step += 1

      if global_step % eval_freq == 0:
        model.eval()
        with torch.no_grad():
          train_loss = calc_cls_loss_loader(
              train_loader, model, device, num_batches=eval_iter
          )
          val_loss = calc_cls_loss_loader(
              val_loader, model, device, num_batches=eval_iter
          )
        model.train()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(
            f"Ep {epoch+1} (Step {global_step:06d}): Train loss"
            f" {train_loss:.3f}, Val loss {val_loss:.3f}"
        )

    train_acc = calc_accuracy_loader(
        train_loader, model, device, num_batches=eval_iter
    )
    val_acc = calc_accuracy_loader(
        val_loader, model, device, num_batches=eval_iter
    )
    train_accs.append(train_acc)
    val_accs.append(val_acc)
    print(
        f"Training accuracy: {train_acc*100:.2f}% | Validation accuracy:"
        f" {val_acc*100:.2f}%"
    )

  return train_losses, val_losses, train_accs, val_accs, examples_seen