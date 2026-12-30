# gptq-into-gguf

Minimal, pure-PyTorch **GPTQ error-feedback rounding directly into stock ggml `Q4_K` and `Q5_K` GGUF blocks** — same bytes, same loader, no new inference kernels required.

Value representation matches stock `ggml` K-quant blocks:

```text
value = d * ls * q - dm * lm
```

- 8 groups of 32 columns per 256-weight block
- 6-bit per-group scale (`ls`) and min (`lm`)
- FP16 block scale (`d`) and block min (`dm`)
- `Q4_K`: `144` bytes per 256 weights (`GGMLQuantizationType.Q4_K`)
- `Q5_K`: `176` bytes per 256 weights (`GGMLQuantizationType.Q5_K`)

At each group of 32 weights, `fit_group` searches weighted least-squares `(scale, min)` candidates (weighted by inverse Cholesky diagonal `1 / U[i,i]^2`), refines the 6-bit `(ls, lm)` integer grid around the rounded optimum, and propagates quantization error into remaining columns through the inverse Cholesky factor `U` (`U^T U = H^-1`).

## Install / Requirements

Python 3.10+, `torch`, and `numpy` (plus `gguf` and `pytest` for running the full test suite).

```sh
pip install torch numpy gguf pytest
```

## CLI Usage

```sh
python gptq_gguf.py \
  --weight layer.npy \
  --activations cal_inputs.npy \
  --eval-activations eval_inputs.npy \
  --bits 5 \
  --out layer.q5k
```

You can also pass a precomputed Hessian (`--hessian H.npy`) instead of raw activations, or `.pt` tensors.

## Python API

```python
import torch
from gptq_gguf import hessian_cholesky_inv, round_k, unpack_k

h = x_cal.T @ x_cal / x_cal.shape[0]
chol_inv = hessian_cholesky_inv(h, damp=0.01)
deq, blocks = round_k(weight, chol_inv, bits=5)
```

`blocks` is a `uint8` tensor of shape `[R * C / 256, 144 | 176]` that matches stock `ggml.quants.dequantize` byte for byte.

## Tests

```sh
pytest -v
```

Tests verify:
1. Exact block sizes (`144` B for `Q4_K`, `176` B for `Q5_K`) and unpack round-trip.
2. Byte-exact parity with `gguf.quants.dequantize` when `gguf` is installed.
3. GPTQ error-feedback significantly reducing held-out `X @ W^T` output error compared to plain rounding on correlated activations.
4. Finite output on degenerate rows (zeros, constants, outliers).

## Measured Context

When applied to dense `Q5_K` and MoE expert layers of Qwen4-35B-A3B (`rdna2-leap` `k5f` dense weights), GPTQ-into-GGUF reduced per-layer squared output error to **0.37–0.72×** plain rounding at identical byte sizes. Pre-rounded `k5f` dense weights are published at [`Stickman803/Strata` (`rdna2-leap-weights`)](https://github.com/Stickman803/Strata/releases/tag/rdna2-leap-weights).

See also [`Stickman803/Strata`](https://github.com/Stickman803/Strata) and [`Niko1221/Strata#9239`](https://github.com/Niko1221/Strata/issues/9239).

## License

MIT. Block layouts follow [ggml](https://github.com/ggml-org/llama.cpp) (MIT).
