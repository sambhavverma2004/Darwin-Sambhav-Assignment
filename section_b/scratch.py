import math
import torch


def sdpa(q, k, v, causal=False, key_padding_mask=None):
    """Masked scaled dot-product attention in plain PyTorch.

    q: (batch, heads, seq_q, head_dim); k, v: (batch, heads, seq_k, head_dim).
    key_padding_mask: bool (batch, seq_k), True marks a padding key to ignore.
    causal: query i may only attend to keys 0..i (assumes seq_q == seq_k).
    Returns (batch, heads, seq_q, head_dim).
    """
    d = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)  # (b, h, sq, sk)
    sq, sk = scores.shape[-2], scores.shape[-1]
    mask = torch.zeros(sq, sk, dtype=torch.bool, device=q.device)
    if causal:
        mask = torch.triu(torch.ones(sq, sk, dtype=torch.bool, device=q.device), diagonal=1)
    mask = mask.view(1, 1, sq, sk)
    if key_padding_mask is not None:
        mask = mask | key_padding_mask.to(torch.bool).view(-1, 1, 1, sk)
    # Use the dtype's lowest value instead of -inf so fully masked rows do not give NaN.
    scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    weights = weights.masked_fill(mask, 0.0)  # a row with every key masked returns zeros
    return torch.matmul(weights, v)
