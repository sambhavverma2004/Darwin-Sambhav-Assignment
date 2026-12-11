import torch
import torch.nn.functional as F
import pytest
from scratch import sdpa

torch.manual_seed(0)


def ref(q, k, v, causal=False, kpm=None):
    mask = None
    sq, sk = q.size(-2), k.size(-2)
    allowed = torch.ones(q.size(0), 1, sq, sk, dtype=torch.bool)
    if causal:
        allowed = allowed & torch.ones(sq, sk, dtype=torch.bool).tril()
    if kpm is not None:
        allowed = allowed & ~kpm[:, None, None, :]
    mask = allowed
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def rand(b=2, h=3, sq=5, sk=5, d=8, dtype=torch.float32):
    return (torch.randn(b, h, sq, d, dtype=dtype), torch.randn(b, h, sk, d, dtype=dtype),
            torch.randn(b, h, sk, d, dtype=dtype))


def test_shape_and_plain():
    q, k, v = rand(sq=4, sk=7)
    out = sdpa(q, k, v)
    assert out.shape == (2, 3, 4, 8)
    torch.testing.assert_close(out, ref(q, k, v), atol=1e-5, rtol=1e-5)


def test_causal():
    q, k, v = rand()
    torch.testing.assert_close(sdpa(q, k, v, causal=True), ref(q, k, v, causal=True), atol=1e-5, rtol=1e-5)
    # first query sees only the first key, so it returns v[..., 0, :]
    torch.testing.assert_close(sdpa(q, k, v, causal=True)[:, :, 0], v[:, :, 0], atol=1e-6, rtol=1e-6)


def test_padding_mask():
    q, k, v = rand(sq=3, sk=6)
    kpm = torch.tensor([[False] * 4 + [True] * 2, [False] * 6])
    torch.testing.assert_close(sdpa(q, k, v, key_padding_mask=kpm), ref(q, k, v, kpm=kpm), atol=1e-5, rtol=1e-5)
    # changing padded values must not change the output
    v2 = v.clone(); v2[0, :, 4:] = 1000.0
    torch.testing.assert_close(sdpa(q, k, v, key_padding_mask=kpm), sdpa(q, k, v2, key_padding_mask=kpm))


def test_causal_and_padding():
    q, k, v = rand(sq=6, sk=6)
    kpm = torch.zeros(2, 6, dtype=torch.bool); kpm[1, 5] = True
    torch.testing.assert_close(sdpa(q, k, v, causal=True, key_padding_mask=kpm),
                               ref(q, k, v, causal=True, kpm=kpm), atol=1e-5, rtol=1e-5)


def test_fully_masked_row_no_nan():
    q, k, v = rand(sq=2, sk=3)
    kpm = torch.ones(2, 3, dtype=torch.bool)
    out = sdpa(q, k, v, key_padding_mask=kpm)
    assert not torch.isnan(out).any() and torch.all(out == 0)


def test_gradients_flow():
    q, k, v = (t.requires_grad_() for t in rand())
    sdpa(q, k, v, causal=True).sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_dtypes(dtype):
    q, k, v = rand(dtype=dtype)
    out = sdpa(q, k, v, causal=True)
    assert out.dtype == dtype and torch.isfinite(out).all()
