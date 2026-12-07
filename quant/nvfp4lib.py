"""NVFP4 helpers for the Ling-3.2-flash FP8 -> NVFP4 conversion.

Format written (vLLM compressed-tensors NVFP4 tensor layout, used by
CompressedTensorsW4A4Nvfp4MoEMethod):
  <p>.weight_packed        uint8   [N, K/2]   two E2M1 codes per byte, low nibble = even column
  <p>.weight_scale         f8e4m3  [N, K/16]  one scale per 16 input columns
  <p>.weight_global_scale  float32 [1]        = 448*6/amax  (dequant divides by it)
  dequant: w = e2m1(code) * float(weight_scale) / weight_global_scale

gate_proj and up_proj of one expert share one global scale (vLLM fuses them
into w13 and keeps a single global scale per expert).
"""
import torch

FP8_MAX = 448.0
FP4_MAX = 6.0
E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
# midpoints between grid values; bucketize gives the magnitude code 0..7
E2M1_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


def dequant_fp8_block(w_fp8: torch.Tensor, s_inv: torch.Tensor, block: int = 128) -> torch.Tensor:
    """w_fp8 [..., N, K] float8_e4m3fn, s_inv [..., ceil(N/b), ceil(K/b)] fp32 -> fp32 [..., N, K]."""
    N, K = w_fp8.shape[-2:]
    nb, kb = s_inv.shape[-2:]
    lead = w_fp8.shape[:-2]
    w = w_fp8.to(torch.float32)
    if N % block == 0 and K % block == 0:
        w = w.view(*lead, nb, block, kb, block) * s_inv.to(torch.float32).view(*lead, nb, 1, kb, 1)
        return w.view(*lead, N, K)
    s = s_inv.to(torch.float32).repeat_interleave(block, -2)[..., :N, :].repeat_interleave(block, -1)[..., :K]
    return w * s


def _round_e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """x already scaled into [-6, 6]; returns uint8 codes (sign bit 3)."""
    mids = E2M1_MIDS.to(x.device)
    mag = torch.bucketize(x.abs().clamp(max=FP4_MAX), mids)  # 0..7
    code = mag.to(torch.uint8) | ((x < 0) & (mag > 0)).to(torch.uint8) << 3
    return code


def _decode_codes(code: torch.Tensor) -> torch.Tensor:
    grid = E2M1_GRID.to(code.device)
    v = grid[(code & 7).long()]
    return torch.where((code & 8) != 0, -v, v)


def quantize_nvfp4(w: torch.Tensor, global_amax: torch.Tensor, factors=(1.0,)):
    """w fp32 [E, N, K] (K % 16 == 0), global_amax fp32 [E].

    factors: candidate block-scale multipliers. 1.0 = plain absmax (block amax -> 6).
    With more than one factor each 16-block keeps the candidate with the lowest
    squared error (data-free MSE scale search; same format, only scale values differ).

    returns packed uint8 [E,N,K/2], scale f8e4m3 [E,N,K/16], gscale fp32 [E], dequant fp32 [E,N,K]
    """
    E, N, K = w.shape
    wb = w.view(E, N, K // 16, 16)
    amax_b = wb.abs().amax(-1)  # [E,N,K/16]
    gscale = (FP8_MAX * FP4_MAX) / global_amax.clamp(min=1e-12)  # [E]
    g = gscale.view(E, 1, 1)
    best_err = None
    best_code = None
    best_s8 = None
    for f in factors:
        s_ideal = (amax_b / FP4_MAX) * g * f  # in e4m3 units
        s8 = s_ideal.clamp(min=2.0 ** -9, max=FP8_MAX).to(torch.float8_e4m3fn)
        s_real = s8.to(torch.float32) / g  # [E,N,K/16]
        s_safe = torch.where(s_real > 0, s_real, torch.ones_like(s_real))
        code = _round_e2m1_codes(wb / s_safe.unsqueeze(-1))
        deq = _decode_codes(code) * s_real.unsqueeze(-1)
        err = (deq - wb).pow(2).sum(-1)  # [E,N,K/16]
        if best_err is None:
            best_err, best_code, best_s8 = err, code, s8
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_code = torch.where(take.unsqueeze(-1), code, best_code)
            best_s8 = torch.where(take, s8.to(torch.float32), best_s8.to(torch.float32)).to(torch.float8_e4m3fn)
    code = best_code.view(E, N, K)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).contiguous()
    deq = (_decode_codes(best_code) * (best_s8.to(torch.float32) / g).unsqueeze(-1)).view(E, N, K)
    return packed, best_s8.contiguous(), gscale.to(torch.float32), deq


def dequant_nvfp4(packed: torch.Tensor, scale: torch.Tensor, gscale: torch.Tensor) -> torch.Tensor:
    """Independent decoder of the written format (used to verify the files).
    packed [..., N, K/2] uint8, scale [..., N, K/16] f8e4m3, gscale [1] or [E] fp32."""
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    code = torch.stack([lo, hi], dim=-1).flatten(-2)  # [..., N, K]
    v = _decode_codes(code)
    shp = v.shape
    g = gscale.to(torch.float32).reshape(-1)
    g = g.view(-1, 1, 1) if packed.dim() == 3 else g.view(1, 1)
    s = scale.to(torch.float32) / g
    v = v.view(*shp[:-1], shp[-1] // 16, 16) * s.unsqueeze(-1)
    return v.view(shp)


def err_stats(ref: torch.Tensor, q: torch.Tensor) -> dict:
    ref = ref.double()
    q = q.double()
    d = q - ref
    nmse = (d.pow(2).sum() / ref.pow(2).sum()).item()
    cos = torch.nn.functional.cosine_similarity(ref.flatten(), q.flatten(), dim=0).item()
    import math
    return {
        "nmse": nmse,
        "snr_db": -10 * math.log10(nmse) if nmse > 0 else float("inf"),
        "cos": cos,
        "max_abs_err": d.abs().max().item(),
        "ref_absmax": ref.abs().max().item(),
        "rel_max_err": (d.abs().max() / ref.abs().max()).item(),
    }
