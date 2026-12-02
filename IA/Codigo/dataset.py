import pandas as pd
import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset


class GPTDatasetV1(Dataset):
  """Dataset para criar pares de sequências de Entrada (X) e Alvo (Y) com janela deslizante."""

  def __init__(self, txt: str, tokenizer, max_length: int, stride: int):
    self.input_ids = []
    self.target_ids = []

    token_ids = tokenizer.encode(txt)

    # Utiliza janela deslizante para extrair sequências de entrada e alvos (deslocados por 1 token)
    for i in range(0, len(token_ids) - max_length, stride):
      input_chunk = token_ids[i : i + max_length]
      target_chunk = token_ids[i + 1 : i + max_length + 1]
      self.input_ids.append(torch.tensor(input_chunk))
      self.target_ids.append(torch.tensor(target_chunk))

  def __len__(self):
    return len(self.input_ids)

  def __getitem__(self, idx):
    return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(
    txt: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
  """Função utilitária para inicializar o DataLoader dos lotes de treinamento."""
  tokenizer = tiktoken.get_encoding("gpt2")
  dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

  dataloader = DataLoader(
      dataset,
      batch_size=batch_size,
      shuffle=shuffle,
      drop_last=drop_last,
      num_workers=num_workers,
  )
  return dataloader


# =====================================================================
# DATASET E DATALOADER PARA CLASSIFICAÇÃO (EX.: SPAM / NÃO SPAM)
# =====================================================================


class SpamDataset(Dataset):
  """Tokeniza textos com padding/truncamento para tamanho uniforme e retorna (input_ids, label)."""

  def __init__(self, csv_file: str, tokenizer, max_length=None, pad_token_id=50256):
    self.data = pd.read_csv(csv_file)
    self.encoded_texts = [tokenizer.encode(text) for text in self.data["Text"]]

    if max_length is None:
      self.max_length = self._longest_encoded_length()
    else:
      self.max_length = max_length
      self.encoded_texts = [
          encoded_text[: self.max_length] for encoded_text in self.encoded_texts
      ]

    self.encoded_texts = [
        encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
        for encoded_text in self.encoded_texts
    ]

  def __getitem__(self, index: int):
    encoded = self.encoded_texts[index]
    label = self.data.iloc[index]["Label"]
    return torch.tensor(encoded, dtype=torch.long), torch.tensor(
        label, dtype=torch.long
    )

  def __len__(self) -> int:
    return len(self.data)

  def _longest_encoded_length(self) -> int:
    max_length = 0
    for encoded_text in self.encoded_texts:
      encoded_length = len(encoded_text)
      if encoded_length > max_length:
        max_length = encoded_length
    return max_length


def create_spam_dataloader(
    dataset: SpamDataset,
    batch_size: int = 8,
    shuffle: bool = True,
    drop_last: bool = False,
    num_workers: int = 0,
) -> DataLoader:
  """Cria um DataLoader a partir de uma instância de SpamDataset."""
  return DataLoader(
      dataset=dataset,
      batch_size=batch_size,
      shuffle=shuffle,
      drop_last=drop_last,
      num_workers=num_workers,
  )


# =====================================================================
# DATASET E COLLATE_FN PARA INSTRUCTION FINE-TUNING
# =====================================================================


def format_instruction_entry(entry: dict) -> str:
  """Formata os campos instruction e input no padrão Alpaca/Capítulo 7."""
  instruction_text = (
      "Below is an instruction that describes a task. "
      "Write a response that appropriately completes the request.\n\n"
      f"### Instruction:\n{entry['instruction']}"
  )
  input_text = (
      f"\n\n### Input:\n{entry['input']}" if entry.get("input") else ""
  )
  return instruction_text + input_text


class InstructionDataset(Dataset):
  """Prepara entradas de instrução/resposta tokenizadas para fine-tuning instrucional."""

  def __init__(self, data: list[dict], tokenizer):
    self.data = data
    self.encoded_texts = []

    for entry in data:
      prompt_and_input = format_instruction_entry(entry)
      desired_response = f"\n\n### Response:\n{entry['output']}"
      full_text = prompt_and_input + desired_response
      self.encoded_texts.append(tokenizer.encode(full_text))

  def __getitem__(self, index: int):
    return self.encoded_texts[index]

  def __len__(self) -> int:
    return len(self.data)


def make_instruction_collate_fn(pad_token_id: int = 50256, ignore_index: int = -100):
  """Retorna função collate_fn que faz padding no lote e mascara tokens ignorados com -100."""

  def collate_fn(batch: list[list[int]]):
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []

    for item in batch:
      new_item = item + [pad_token_id]
      padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
      inputs = torch.tensor(padded[:-1], dtype=torch.long)
      targets = torch.tensor(padded[1:], dtype=torch.long)

      mask = targets == pad_token_id
      indices = torch.nonzero(mask).squeeze()
      if indices.numel() > 1:
        targets[indices[1:]] = ignore_index

      inputs_lst.append(inputs)
      targets_lst.append(targets)

    return torch.stack(inputs_lst), torch.stack(targets_lst)

  return collate_fn