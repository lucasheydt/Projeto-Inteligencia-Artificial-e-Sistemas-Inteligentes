import numpy as np
import torch
import torch.nn as nn
from attention import MultiHeadAttention  # Importa a atenção criada na Sprint 3


# --- 1. Definição da LayerNorm (se não usou nn.LayerNorm nativo) ---
class LayerNorm(nn.Module):

  def __init__(self, emb_dim):
    super().__init__()
    self.eps = 1e-5
    self.scale = nn.Parameter(torch.ones(emb_dim))
    self.shift = nn.Parameter(torch.zeros(emb_dim))

  def forward(self, x):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    norm_x = (x - mean) / torch.sqrt(var + self.eps)
    return self.scale * norm_x + self.shift


# --- 2. Definição do FeedForward ---
class FeedForward(nn.Module):

  def __init__(self, cfg):
    super().__init__()
    self.layers = nn.Sequential(
        nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
        nn.GELU(),
        nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
    )

  def forward(self, x):
    return self.layers(x)


# --- 3. Definição do TransformerBlock ---
class TransformerBlock(nn.Module):

  def __init__(self, cfg):
    super().__init__()
    self.att = MultiHeadAttention(
        d_in=cfg["emb_dim"],
        d_out=cfg["emb_dim"],
        context_length=cfg["context_length"],
        num_heads=cfg["n_heads"],
        dropout=cfg["drop_rate"],
        qkv_bias=cfg["qkv_bias"],
    )
    self.ff = FeedForward(cfg)
    self.norm1 = LayerNorm(cfg["emb_dim"])
    self.norm2 = LayerNorm(cfg["emb_dim"])
    self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

  def forward(self, x):
    shortcut = x
    x = self.norm1(x)
    x = self.att(x)
    x = self.drop_shortcut(x)
    x = x + shortcut

    shortcut = x
    x = self.norm2(x)
    x = self.ff(x)
    x = self.drop_shortcut(x)
    x = x + shortcut
    return x


# --- 4. AQUI ENTRA O SEU GPTModel (No final do model.py) ---
class GPTModel(nn.Module):

  def __init__(self, cfg):
    super().__init__()
    self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
    self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
    self.drop_emb = nn.Dropout(cfg["drop_rate"])

    self.trf_blocks = nn.Sequential(
        *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
    )

    self.final_norm = LayerNorm(cfg["emb_dim"])
    self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

  def forward(self, in_idx):
    batch_size, seq_len = in_idx.shape

    tok_embeds = self.tok_emb(in_idx)
    pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))

    x = tok_embeds + pos_embeds
    x = self.drop_emb(x)

    x = self.trf_blocks(x)

    x = self.final_norm(x)
    logits = self.out_head(x)

    return logits


# --- 5. CARREGAMENTO DE PESOS PRÉ-TREINADOS ---
def _assign(left, right):
  if left.shape != right.shape:
    raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
  return nn.Parameter(torch.tensor(right, dtype=left.dtype, device=left.device))


def load_weights_into_gpt(gpt, params):
  """Associa os parâmetros pré-treinados aos componentes correspondentes do GPTModel."""
  gpt.pos_emb.weight = _assign(gpt.pos_emb.weight, params["wpe"])
  gpt.tok_emb.weight = _assign(gpt.tok_emb.weight, params["wte"])

  for b in range(len(params["blocks"])):
    block = gpt.trf_blocks[b]
    q_w, k_w, v_w = np.split(
        params["blocks"][b]["attn"]["c_attn"]["w"], 3, axis=-1
    )
    block.att.W_query.weight = _assign(block.att.W_query.weight, q_w.T)
    block.att.W_key.weight = _assign(block.att.W_key.weight, k_w.T)
    block.att.W_value.weight = _assign(block.att.W_value.weight, v_w.T)

    q_b, k_b, v_b = np.split(
        params["blocks"][b]["attn"]["c_attn"]["b"], 3, axis=-1
    )
    if block.att.W_query.bias is not None:
      block.att.W_query.bias = _assign(block.att.W_query.bias, q_b)
      block.att.W_key.bias = _assign(block.att.W_key.bias, k_b)
      block.att.W_value.bias = _assign(block.att.W_value.bias, v_b)

    block.att.out_proj.weight = _assign(
        block.att.out_proj.weight, params["blocks"][b]["attn"]["c_proj"]["w"].T
    )
    if block.att.out_proj.bias is not None:
      block.att.out_proj.bias = _assign(
          block.att.out_proj.bias, params["blocks"][b]["attn"]["c_proj"]["b"]
      )

    block.ff.layers[0].weight = _assign(
        block.ff.layers[0].weight, params["blocks"][b]["mlp"]["c_fc"]["w"].T
    )
    if block.ff.layers[0].bias is not None:
      block.ff.layers[0].bias = _assign(
          block.ff.layers[0].bias, params["blocks"][b]["mlp"]["c_fc"]["b"]
      )

    block.ff.layers[2].weight = _assign(
        block.ff.layers[2].weight, params["blocks"][b]["mlp"]["c_proj"]["w"].T
    )
    if block.ff.layers[2].bias is not None:
      block.ff.layers[2].bias = _assign(
          block.ff.layers[2].bias, params["blocks"][b]["mlp"]["c_proj"]["b"]
      )

    block.norm1.scale = _assign(
        block.norm1.scale, params["blocks"][b]["ln_1"]["g"]
    )
    block.norm1.shift = _assign(
        block.norm1.shift, params["blocks"][b]["ln_1"]["b"]
    )
    block.norm2.scale = _assign(
        block.norm2.scale, params["blocks"][b]["ln_2"]["g"]
    )
    block.norm2.shift = _assign(
        block.norm2.shift, params["blocks"][b]["ln_2"]["b"]
    )

  gpt.final_norm.scale = _assign(gpt.final_norm.scale, params["g"])
  gpt.final_norm.shift = _assign(gpt.final_norm.shift, params["b"])
  gpt.out_head.weight = _assign(gpt.out_head.weight, params["wte"])


# --- 6. ADAPTAÇÃO PARA CLASSIFICAÇÃO E CONTROLE DE CAMADAS ---
def prepare_classification_model(
    model, emb_dim, num_classes=2, train_last_block=True, train_all=False
):
  """Congela parâmetros base, adapta out_head e define camadas treináveis."""
  for param in model.parameters():
    param.requires_grad = False

  device = next(model.parameters()).device
  model.out_head = nn.Linear(emb_dim, num_classes).to(device)
  for param in model.out_head.parameters():
    param.requires_grad = True

  if train_all:
    for param in model.parameters():
      param.requires_grad = True
  elif train_last_block:
    for param in model.trf_blocks[-1].parameters():
      param.requires_grad = True
    for param in model.final_norm.parameters():
      param.requires_grad = True

  return model