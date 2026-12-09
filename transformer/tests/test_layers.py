"""Layer tests: positional encoding, residual switch, FFN, head configs and gradients."""

from __future__ import annotations

import math

import pytest
import torch

from src.layers import PositionwiseFeedForward, SinusoidalPositionalEncoding, SublayerConnection
from src.model import Encoder, EncoderLayer, Transformer, TransformerConfig


# --------------------------------------------------------------------------------------
# positional encoding
# --------------------------------------------------------------------------------------
def test_positional_encoding_matches_paper_formula():
    d_model, max_len = 16, 20
    pe_mod = SinusoidalPositionalEncoding(d_model, max_len, dropout=0.0)
    table = pe_mod.pe
    assert table.shape == (max_len, d_model)
    for pos in (0, 1, 5, 19):
        for i in range(0, d_model, 2):
            angle = pos / (10000 ** (i / d_model))
            assert table[pos, i].item() == pytest.approx(math.sin(angle), abs=1e-6)
            assert table[pos, i + 1].item() == pytest.approx(math.cos(angle), abs=1e-6)


def test_positional_encoding_is_deterministic_and_bounded():
    pe = SinusoidalPositionalEncoding(32, 100, dropout=0.0).pe
    assert pe.abs().max().item() <= 1.0 + 1e-6
    again = SinusoidalPositionalEncoding(32, 100, dropout=0.0).pe
    assert torch.equal(pe, again)


def test_positional_encoding_off_is_identity_modulo_dropout():
    x = torch.randn(2, 5, 16)
    off = SinusoidalPositionalEncoding(16, 32, dropout=0.0, use_pos_encoding=False)
    assert torch.equal(off(x), x)
    on = SinusoidalPositionalEncoding(16, 32, dropout=0.0, use_pos_encoding=True)
    assert not torch.allclose(on(x), x)


def test_positional_encoding_adds_position_dependent_offset():
    x = torch.zeros(1, 4, 8)
    pe = SinusoidalPositionalEncoding(8, 32, dropout=0.0)
    out = pe(x)
    # zero input -> output is exactly the PE table (the sqrt(d_model) scaling is
    # applied to the embedding inside Encoder/Decoder, not here)
    expected = pe.pe[:4].unsqueeze(0)
    assert torch.allclose(out, expected, atol=1e-6)
    assert not torch.allclose(out[0, 0], out[0, 1])


def test_positional_encoding_rejects_too_long_sequences():
    pe = SinusoidalPositionalEncoding(8, 4, dropout=0.0)
    with pytest.raises(ValueError):
        pe(torch.zeros(1, 5, 8))


# --------------------------------------------------------------------------------------
# sublayer connection / residual switch
# --------------------------------------------------------------------------------------
class _Scale(torch.nn.Module):
    """Deterministic sublayer used to check the residual wiring exactly."""

    def __init__(self, factor: float = 0.5):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        return x * self.factor


@pytest.mark.parametrize("use_residual", [True, False])
def test_sublayer_connection_residual_switch(use_residual):
    torch.manual_seed(0)
    d_model = 8
    conn = SublayerConnection(d_model, dropout=0.0, use_residual=use_residual)
    x = torch.randn(2, 3, d_model, requires_grad=True)
    sublayer = _Scale(0.5)

    out = conn(x, sublayer)
    expected_input = x + sublayer(x) if use_residual else sublayer(x)
    expected = torch.nn.functional.layer_norm(expected_input, (d_model,))
    # LayerNorm has affine weight=1/bias=0 by default
    assert torch.allclose(out, expected, atol=1e-6)

    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_sublayer_dropout_zero_keeps_identity_path():
    conn = SublayerConnection(4, dropout=0.0, use_residual=True)
    x = torch.randn(1, 2, 4)
    out = conn(x, _Scale(0.0))
    assert torch.allclose(out, torch.nn.functional.layer_norm(x, (4,)), atol=1e-6)


# --------------------------------------------------------------------------------------
# feed-forward
# --------------------------------------------------------------------------------------
def test_feed_forward_shape_and_gradients():
    ffn = PositionwiseFeedForward(d_model=16, d_ff=64, dropout=0.0)
    x = torch.randn(2, 5, 16, requires_grad=True)
    out = ffn(x)
    assert out.shape == x.shape
    out.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in ffn.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_feed_forward_is_positionwise():
    """The FFN must treat each position independently (no cross-time mixing)."""
    ffn = PositionwiseFeedForward(16, 32, dropout=0.0).eval()
    x = torch.randn(1, 6, 16)
    full = ffn(x)
    single = ffn(x[:, 2:3])
    assert torch.allclose(full[:, 2:3], single, atol=1e-6)


# --------------------------------------------------------------------------------------
# ablation switches end to end
# --------------------------------------------------------------------------------------
def _run_encoder(use_pos: bool, use_residual: bool, n_heads: int = 4):
    cfg = TransformerConfig(
        src_vocab_size=50, tgt_vocab_size=50, d_model=32, n_heads=n_heads, n_layers=2,
        d_ff=64, dropout=0.0, max_len=32,
        use_pos_encoding=use_pos, use_residual=use_residual,
    )
    torch.manual_seed(0)
    enc = Encoder(cfg)
    src = torch.randint(4, 50, (2, 6))
    mask = (src == 0).unsqueeze(1).unsqueeze(2)
    out = enc(src, mask)
    out.sum().backward()
    return enc, out


@pytest.mark.parametrize("use_pos", [True, False])
@pytest.mark.parametrize("use_residual", [True, False])
@pytest.mark.parametrize("n_heads", [1, 2, 4, 8])
def test_encoder_forward_backward_all_switch_combinations(use_pos, use_residual, n_heads):
    enc, out = _run_encoder(use_pos, use_residual, n_heads)
    assert out.shape == (2, 6, 32)
    assert torch.isfinite(out).all()
    for name, p in enc.named_parameters():
        assert p.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(p.grad).all(), name


def test_encoder_layer_output_shape_with_attention_weights():
    cfg = TransformerConfig(
        src_vocab_size=20, tgt_vocab_size=20, d_model=16, n_heads=2, n_layers=1,
        d_ff=32, dropout=0.0, max_len=16,
    )
    layer = EncoderLayer(cfg).eval()
    x = torch.randn(2, 5, 16)
    out, attn = layer(x, None, return_attn=True)
    assert out.shape == x.shape
    assert attn.shape == (2, 2, 5, 5)


def test_xavier_initialization_is_applied():
    cfg = TransformerConfig(
        src_vocab_size=30, tgt_vocab_size=30, d_model=16, n_heads=2, n_layers=1,
        d_ff=32, dropout=0.0, max_len=16,
    )
    model = Transformer(cfg)
    linear = model.generator
    bound = math.sqrt(6.0 / (linear.in_features + linear.out_features))
    assert linear.weight.abs().max().item() <= bound + 1e-6
    assert torch.all(linear.bias == 0)
    # padding row of every embedding is exactly zero
    assert torch.all(model.encoder.embed.weight[cfg.pad_idx] == 0)
    assert torch.all(model.decoder.embed.weight[cfg.pad_idx] == 0)


def test_padding_embedding_stays_zero_after_step():
    """padding_idx rows must not receive gradient updates."""
    cfg = TransformerConfig(
        src_vocab_size=30, tgt_vocab_size=30, d_model=16, n_heads=2, n_layers=1,
        d_ff=32, dropout=0.0, max_len=16,
    )
    model = Transformer(cfg)
    src = torch.tensor([[1, 5, 6, 7, 0, 0], [1, 8, 9, 0, 0, 0]])
    tgt = torch.tensor([[1, 4, 5, 0], [1, 6, 7, 8]])
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    loss = model(src, tgt).pow(2).mean()
    loss.backward()
    opt.step()
    assert torch.all(model.encoder.embed.weight[0] == 0)
    assert torch.all(model.decoder.embed.weight[0] == 0)
