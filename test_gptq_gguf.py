import numpy as np
import pytest
import torch

from gptq_gguf import hessian_cholesky_inv, pack_k, rel_output_error, round_k, unpack_k


@pytest.mark.parametrize("bits,block_bytes", [(4, 144), (5, 176)])
def test_roundtrip_and_block_size(bits: int, block_bytes: int) -> None:
    torch.manual_seed(0)
    w = torch.randn(32, 512) * 0.05
    deq, blocks = round_k(w, None, bits)
    assert blocks.shape == (32 * 512 // 256, block_bytes)
    assert blocks.dtype == torch.uint8
    unpacked = unpack_k(blocks, bits, 32, 512)
    assert np.allclose(unpacked, deq.numpy(), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("bits", [4, 5])
def test_matches_gguf_dequantizer_if_installed(bits: int) -> None:
    gguf = pytest.importorskip("gguf")
    torch.manual_seed(1)
    w = torch.randn(16, 256) * 0.08
    deq, blocks = round_k(w, None, bits)
    qtype = gguf.GGMLQuantizationType.Q4_K if bits == 4 else gguf.GGMLQuantizationType.Q5_K
    gguf_out = gguf.quants.dequantize(blocks.numpy().reshape(-1), qtype).reshape(16, 256)
    assert np.allclose(gguf_out, deq.numpy(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("bits", [4, 5])
def test_gptq_beats_plain_on_correlated_activations(bits: int) -> None:
    torch.manual_seed(42)
    rows, cols = 64, 512
    mix = torch.randn(cols, cols) / np.sqrt(cols)
    scales = torch.exp(torch.linspace(-1.5, 1.5, cols))
    x_all = (torch.randn(1536, cols) * scales) @ mix.T
    x_cal, x_eval = x_all[:1024], x_all[1024:]
    w = torch.randn(rows, cols) * 0.04
    h = x_cal.T @ x_cal / x_cal.shape[0]
    u = hessian_cholesky_inv(h, damp=0.01)

    plain, _ = round_k(w, None, bits)
    gptq, blocks = round_k(w, u, bits)
    unpacked = torch.from_numpy(unpack_k(blocks, bits, rows, cols))

    e_plain = rel_output_error(w, plain, x_eval)
    e_gptq = rel_output_error(w, gptq, x_eval)
    e_blocks = rel_output_error(w, unpacked, x_eval)
    assert e_gptq < e_plain * 0.85
    assert abs(e_blocks - e_gptq) < 1e-4


@pytest.mark.parametrize("bits", [4, 5])
def test_edge_cases_finite(bits: int) -> None:
    w = torch.zeros(8, 256)
    w[1, :] = 0.25
    w[2, :] = -0.25
    w[3, 17] = 5.0
    w[4] = torch.linspace(-1.0, 1.0, 256)
    h = torch.eye(256)
    u = hessian_cholesky_inv(h, damp=0.01)
    deq, blocks = round_k(w, u, bits)
    assert torch.isfinite(deq).all()
    unpacked = unpack_k(blocks, bits, 8, 256)
    assert np.isfinite(unpacked).all()


def test_pack_k_invalid_bits() -> None:
    zeros = torch.zeros((256,), dtype=torch.uint8)
    one = torch.zeros((1,), dtype=torch.uint8)
    fone = torch.zeros((1,), dtype=torch.float32)
    with pytest.raises(ValueError):
        pack_k(zeros, torch.zeros((8,), dtype=torch.uint8), torch.zeros((8,), dtype=torch.uint8), fone, fone, 6)
