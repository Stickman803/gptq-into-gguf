from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def fit_group(
    w: torch.Tensor,
    iw: torch.Tensor,
    nmax: int,
    rmin: float,
    steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    mn = w.amin(1).clamp(max=0)
    mx = torch.maximum(w.amax(1), mn + 1e-12)
    best = torch.full_like(mn, float("inf"))
    bs = (mx - mn) / nmax
    bm = mn.clone()
    sw = iw.sum()
    sx = (w * iw).sum(1)
    for k in range(steps + 1):
        inv = (rmin + 0.1 * k + nmax) / (mx - mn)
        q = torch.clamp(torch.round((w - mn[:, None]) * inv[:, None]), 0, nmax)
        qi = q * iw
        sq = qi.sum(1)
        sq2 = (qi * q).sum(1)
        sxq = (qi * w).sum(1)
        det = sw * sq2 - sq * sq
        ok = det > 0
        det = torch.where(ok, det, torch.ones_like(det))
        s = (sw * sxq - sx * sq) / det
        m = (sq2 * sx - sq * sxq) / det
        pos = m > 0
        s = torch.where(pos, sxq / sq2.clamp_min(1e-30), s)
        m = torch.where(pos, torch.zeros_like(m), m)
        err = (((s[:, None] * q + m[:, None] - w) ** 2) * iw).sum(1)
        better = ok & (err < best) & (s > 0)
        best = torch.where(better, err, best)
        bs = torch.where(better, s, bs)
        bm = torch.where(better, m, bm)
    return bs, -bm


def hessian_cholesky_inv(hessian: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    cols = hessian.shape[0]
    h = hessian.double().clone()
    diag = torch.diagonal(h)
    diag += damp * diag.mean() + 1e-12
    chol = torch.linalg.cholesky(h.flip(0, 1)).flip(0, 1)
    eye = torch.eye(cols, dtype=h.dtype, device=h.device)
    return torch.linalg.solve_triangular(chol, eye, upper=True).float()


def pack_k(
    codes: torch.Tensor,
    ls: torch.Tensor,
    lm: torch.Tensor,
    d: torch.Tensor,
    dm: torch.Tensor,
    bits: int,
) -> torch.Tensor:
    if bits not in (4, 5):
        raise ValueError(f"bits must be 4 or 5, got {bits}")
    n = codes.numel() // 256
    k = codes.reshape(n, 8, 32)
    s = ls.reshape(n, 8)
    m = lm.reshape(n, 8)
    block_bytes = 144 if bits == 4 else 176
    out = torch.zeros((n, block_bytes), dtype=torch.uint8, device=codes.device)
    out[:, 0:2] = d.reshape(n, 1).half().view(torch.uint8)
    out[:, 2:4] = dm.reshape(n, 1).half().view(torch.uint8)
    out[:, 4:8] = s[:, :4] | ((s[:, 4:] >> 4) << 6)
    out[:, 8:12] = m[:, :4] | ((m[:, 4:] >> 4) << 6)
    out[:, 12:16] = (s[:, 4:] & 15) | ((m[:, 4:] & 15) << 4)
    offset = 16
    if bits == 5:
        for j in range(8):
            out[:, 16:48] |= (k[:, j] >> 4) << j
        offset = 48
    for j in range(4):
        out[:, offset + 32 * j : offset + 32 * j + 32] = (
            (k[:, 2 * j] & 15) | ((k[:, 2 * j + 1] & 15) << 4)
        )
    return out


def unpack_k(blocks: torch.Tensor | np.ndarray, bits: int, rows: int, cols: int) -> np.ndarray:
    if bits not in (4, 5):
        raise ValueError(f"bits must be 4 or 5, got {bits}")
    arr = blocks.detach().cpu().numpy() if isinstance(blocks, torch.Tensor) else np.asarray(blocks)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)
    m = arr[:, 2:4].copy().view(np.float16).astype(np.float32)
    sc = arr[:, 4:16].astype(np.int32)
    out = np.empty((len(arr), 256), dtype=np.float32)
    q_off = 48 if bits == 5 else 16
    for j in range(8):
        if j < 4:
            ls = sc[:, j] & 63
            lm = sc[:, 4 + j] & 63
        else:
            ls = (sc[:, 4 + j] & 15) | ((sc[:, j - 4] >> 6) << 4)
            lm = (sc[:, 4 + j] >> 4) | ((sc[:, j] >> 6) << 4)
        base = q_off + (j // 2) * 32
        q = (arr[:, base : base + 32] >> (4 * (j & 1))) & 15
        if bits == 5:
            q = q | (((arr[:, 16:48] >> j) & 1) << 4)
        out[:, j * 32 : j * 32 + 32] = d * ls[:, None] * q - m * lm[:, None]
    return out.reshape(rows, cols)


def round_k(
    weight: torch.Tensor,
    chol_inv: torch.Tensor | None,
    bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if bits not in (4, 5):
        raise ValueError(f"bits must be 4 or 5, got {bits}")
    rows, cols = weight.shape
    if cols % 256 != 0:
        raise ValueError(f"columns must be a multiple of 256, got {cols}")
    w_work = weight.clone().float()
    nmax = (1 << bits) - 1
    rmin, steps = (-1.0, 20) if bits == 4 else (-0.5, 15)
    dev = w_work.device
    deq = torch.empty_like(w_work)
    codes = torch.empty((rows, cols), dtype=torch.uint8, device=dev)
    ls_all = torch.empty((rows, cols // 32), dtype=torch.uint8, device=dev)
    lm_all = ls_all.clone()
    d_all = torch.empty((rows, cols // 256), device=dev)
    dm_all = d_all.clone()
    diag = torch.diagonal(chol_inv) if chol_inv is not None else torch.ones(cols, device=dev)
    iw = 1.0 / (diag * diag).clamp_min(1e-30)
    iw = iw / iw.mean()
    err_buf = torch.zeros((rows, 256), device=dev)
    offsets = [(a, b) for a in (0, -1, 1) for b in (0, -1, 1)]
    for c0 in range(0, cols, 256):
        blk = w_work[:, c0 : c0 + 256]
        fits = [
            fit_group(blk[:, g : g + 32], iw[c0 + g : c0 + g + 32], nmax, rmin, steps)
            for g in range(0, 256, 32)
        ]
        headroom = 1.03 if chol_inv is not None else 1.0
        d = (torch.stack([s for s, _ in fits]).amax(0) * headroom / 63.0).half().float().clamp_min(6e-8)
        dm = (torch.stack([m for _, m in fits]).amax(0) * headroom / 63.0).half().float()
        d_all[:, c0 // 256] = d
        dm_all[:, c0 // 256] = dm
        dmx = dm.clamp_min(6e-8)
        for g in range(0, 256, 32):
            w_grp = blk[:, g : g + 32]
            if g == 0 or chol_inv is None:
                s, m = fits[g // 32]
            else:
                s, m = fit_group(w_grp, iw[c0 + g : c0 + g + 32], nmax, rmin, steps)
            l0 = torch.round(s / d)
            m0 = torch.round(m / dmx)
            best_e = None
            best_l = None
            best_m = None
            for da, db in offsets:
                ls = torch.clamp(l0 + da, 1, 63)
                lm = torch.clamp(m0 + db, 0, 63)
                sc = (d * ls)[:, None]
                mi = (dm * lm)[:, None]
                q = torch.clamp(torch.round((w_grp + mi) / sc), 0, nmax)
                e = (((q * sc - mi - w_grp) ** 2) * iw[c0 + g : c0 + g + 32]).sum(1)
                if best_e is None:
                    best_e, best_l, best_m = e, ls, lm
                else:
                    take = e < best_e
                    best_e = torch.where(take, e, best_e)
                    best_l = torch.where(take, ls, best_l)
                    best_m = torch.where(take, lm, best_m)
            ls_all[:, (c0 + g) // 32] = best_l.byte()
            lm_all[:, (c0 + g) // 32] = best_m.byte()
            sc = d * best_l
            mi = dm * best_m
            if chol_inv is None:
                q = torch.clamp(torch.round((w_grp + mi[:, None]) / sc[:, None]), 0, nmax)
                codes[:, c0 + g : c0 + g + 32] = q.byte()
                deq[:, c0 + g : c0 + g + 32] = q * sc[:, None] - mi[:, None]
                continue
            for i in range(c0 + g, c0 + g + 32):
                x = w_work[:, i]
                q = torch.clamp(torch.round((x + mi) / sc), 0, nmax)
                v = q * sc - mi
                codes[:, i] = q.byte()
                deq[:, i] = v
                e = (x - v) / chol_inv[i, i]
                err_buf[:, i - c0] = e
                if i + 1 < c0 + g + 32:
                    w_work[:, i + 1 : c0 + g + 32] -= e[:, None] * chol_inv[i, i + 1 : c0 + g + 32]
            if g + 32 < 256:
                w_work[:, c0 + g + 32 : c0 + 256] -= (
                    err_buf[:, g : g + 32] @ chol_inv[c0 + g : c0 + g + 32, c0 + g + 32 : c0 + 256]
                )
        if chol_inv is not None and c0 + 256 < cols:
            w_work[:, c0 + 256 :] -= err_buf @ chol_inv[c0 : c0 + 256, c0 + 256 :]
    return deq, pack_k(codes, ls_all, lm_all, d_all, dm_all, bits)


def rel_output_error(weight: torch.Tensor, approx: torch.Tensor, x: torch.Tensor) -> float:
    ref = x @ weight.T
    denom = float(torch.linalg.norm(ref))
    if denom == 0.0:
        return 0.0
    return 100.0 * float(torch.linalg.norm(x @ approx.T - ref)) / denom


def _load_array(path: Path) -> torch.Tensor:
    if path.suffix == ".npy":
        return torch.from_numpy(np.load(path)).float()
    if path.suffix == ".pt":
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(obj, torch.Tensor):
            raise TypeError(f"expected Tensor in {path}, got {type(obj).__name__}")
        return obj.float()
    raise ValueError(f"unsupported file extension: {path.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GPTQ error-feedback rounding straight into stock ggml Q4_K / Q5_K blocks."
    )
    parser.add_argument("--weight", type=Path, required=True, help="Weight matrix [R, C] (.npy or .pt)")
    parser.add_argument("--activations", type=Path, help="Calibration activations [N, C] (.npy or .pt)")
    parser.add_argument("--hessian", type=Path, help="Precomputed Hessian [C, C] = X^T X (.npy or .pt)")
    parser.add_argument("--eval-activations", type=Path, help="Optional held-out activations [M, C] for error reporting")
    parser.add_argument("--bits", type=int, choices=(4, 5), default=5)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True, help="Output raw GGUF block file (.q4k / .q5k)")
    args = parser.parse_args()

    w = _load_array(args.weight).to(args.device)
    if args.hessian is not None:
        h = _load_array(args.hessian).to(args.device)
    elif args.activations is not None:
        x = _load_array(args.activations).to(args.device)
        h = x.T @ x / x.shape[0]
    else:
        raise ValueError("provide either --activations or --hessian")

    chol_inv = hessian_cholesky_inv(h, damp=args.damp)
    plain, _ = round_k(w, None, args.bits)
    gptq, blocks = round_k(w, chol_inv, args.bits)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blocks.detach().cpu().numpy().tobytes())
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes, Q{args.bits}_K)")

    if args.eval_activations is not None:
        xe = _load_array(args.eval_activations).to(args.device)
        e_plain = rel_output_error(w, plain, xe)
        e_gptq = rel_output_error(w, gptq, xe)
        print(f"held-out output error: plain {e_plain:.3f}% -> GPTQ {e_gptq:.3f}% (ratio {e_gptq / max(e_plain, 1e-12):.3f}x)")


if __name__ == "__main__":
    main()
