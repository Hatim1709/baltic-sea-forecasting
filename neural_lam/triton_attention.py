"""Fused sparse attention over incoming edges, as Triton GPU kernels.

Computes, for every receiver i and head h, over its incoming edges j -> i:

    s_ji   = scale * (q_i . (k_j + E_ji)  +  r_i . e_ji)
    a_ji   = softmax over the edges into i of s_ji
             (= exp(s_ji - max) / (sum exp(s - max) + 1e-16), as
             torch_geometric.utils.softmax)
    out_i  = sum_j a_ji (v_j + F_ji)
    eout_i = sum_j a_ji e_ji

where the per-edge terms E, F (added to keys / values) and the
associative edge term (back-projected query r, raw edge features e) are
optional. This is the same function as the gather / softmax / scatter
implementation in bipartite_attention.py, computed without storing anything
per edge:

  * forward: one program per receiver walks its incoming edges (edges sorted
    by receiver, CSR) and keeps an online softmax (running max m, running
    sum l and running weighted sums), as in FlashAttention. Only the results
    and (m, l) per receiver and head are written.
  * backward: recomputes the weights from (m, l) instead of storing them.
    Receiver and edge gradients are written directly; sender gradients are
    accumulated with atomic additions (several receivers share a sender).

Keys/values may be shared between heads (stride 0 on the head dimension, as
for sender_assoc).

Requires Triton and a CUDA device (or TRITON_INTERPRET=1 for CPU tests).
"""

# Standard library
import os

# Third-party
import torch

try:
    # Third-party
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - depends on the installation
    triton = tl = None
    HAS_TRITON = False

EPS = 1e-16  # added to the softmax denominator, as torch_geometric


def available(device):
    """If the fused kernels can run on tensors of this device"""
    if not HAS_TRITON:
        return False
    if os.environ.get("TRITON_INTERPRET") == "1":
        return True
    return torch.device(device).type == "cuda"


def _next_pow2(n):
    return max(1, 1 << (int(n) - 1).bit_length())


if HAS_TRITON:

    @triton.jit
    def _fwd_kernel(
        Q, K, V, E, F, R, EE,  # inputs
        O, AE, M, L,  # outputs
        ROWPTR, COL, EID,  # CSR: edges sorted by receiver
        sq_b, sq_n, sq_h,
        sk_b, sk_n, sk_h,
        sv_b, sv_n, sv_h,
        se_b, se_m, se_h,
        sf_b, sf_m, sf_h,
        sr_b, sr_n, sr_h,
        see_b, see_m,
        so_b, so_n, so_h,
        sae_b, sae_n, sae_h,
        sm_b, sm_n,
        scale, DK, DV, DE, NUM_BLOCKS: tl.constexpr,
        H: tl.constexpr,
        HAS_EF: tl.constexpr, HAS_ASSOC: tl.constexpr,
        BLOCK_E: tl.constexpr, BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr, BLOCK_DE: tl.constexpr,
    ):
        i = tl.program_id(0)
        b = tl.program_id(1)
        # CSR range of the incoming edges
        start = tl.load(ROWPTR + i)
        end = tl.load(ROWPTR + i + 1)
        dk = tl.arange(0, BLOCK_DK)
        dv = tl.arange(0, BLOCK_DV)
        de = tl.arange(0, BLOCK_DE)
        dk_ok = dk < DK
        dv_ok = dv < DV
        de_ok = de < DE
        for h in tl.static_range(H):
            q = tl.load(Q + b * sq_b + i * sq_n + h * sq_h + dk,
                        mask=dk_ok, other=0.0).to(tl.float32)
            if HAS_ASSOC:
                r = tl.load(R + b * sr_b + i * sr_n + h * sr_h + de,
                            mask=de_ok, other=0.0).to(tl.float32)
                acc_e = tl.zeros([BLOCK_DE], dtype=tl.float32)
            # fp32 scalars (loop-carried values must keep their type)
            m = tl.max(tl.full([BLOCK_E], float("-inf"), tl.float32), axis=0)
            l_sum = tl.sum(tl.zeros([BLOCK_E], dtype=tl.float32), axis=0)
            acc = tl.zeros([BLOCK_DV], dtype=tl.float32)
            for blk in range(0, NUM_BLOCKS):
                offs = start + blk * BLOCK_E + tl.arange(0, BLOCK_E)
                e_ok = offs < end
                j = tl.load(COL + offs, mask=e_ok, other=0)
                eid = tl.load(EID + offs, mask=e_ok, other=0)
                kmask = e_ok[:, None] & dk_ok[None, :]
                k = tl.load(K + b * sk_b + j[:, None] * sk_n + h * sk_h
                            + dk[None, :], mask=kmask, other=0.0)
                k = k.to(tl.float32)
                if HAS_EF:
                    k += tl.load(E + b * se_b + eid[:, None] * se_m
                                 + h * se_h + dk[None, :],
                                 mask=kmask, other=0.0).to(tl.float32)
                s = tl.sum(k * q[None, :], axis=1)
                if HAS_ASSOC:
                    emask = e_ok[:, None] & de_ok[None, :]
                    ee = tl.load(EE + b * see_b + eid[:, None] * see_m
                                 + de[None, :], mask=emask, other=0.0)
                    ee = ee.to(tl.float32)
                    s += tl.sum(ee * r[None, :], axis=1)
                s = tl.where(e_ok, s * scale, -float("inf"))
                m_new = tl.maximum(m, tl.max(s, axis=0))
                # A block without valid edges (or a receiver without any)
                # leaves m at -inf: shift by 0 then, so that nothing is NaN
                m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                rescale = tl.exp(m - m_safe)
                p = tl.where(e_ok, tl.exp(s - m_safe), 0.0)
                l_sum = l_sum * rescale + tl.sum(p, axis=0)
                vmask = e_ok[:, None] & dv_ok[None, :]
                v = tl.load(V + b * sv_b + j[:, None] * sv_n + h * sv_h
                            + dv[None, :], mask=vmask, other=0.0)
                v = v.to(tl.float32)
                if HAS_EF:
                    v += tl.load(F + b * sf_b + eid[:, None] * sf_m
                                 + h * sf_h + dv[None, :],
                                 mask=vmask, other=0.0).to(tl.float32)
                acc = acc * rescale + tl.sum(p[:, None] * v, axis=0)
                if HAS_ASSOC:
                    acc_e = acc_e * rescale + tl.sum(p[:, None] * ee, axis=0)
                m = m_new
            denom = l_sum + 1e-16
            tl.store(O + b * so_b + i * so_n + h * so_h + dv, acc / denom,
                     mask=dv_ok)
            if HAS_ASSOC:
                tl.store(AE + b * sae_b + i * sae_n + h * sae_h + de,
                         acc_e / denom, mask=de_ok)
            tl.store(M + b * sm_b + i * sm_n + h, m)
            tl.store(L + b * sm_b + i * sm_n + h, l_sum)

    @triton.jit
    def _bwd_kernel(
        Q, K, V, E, F, R, EE,  # forward inputs
        O, AE, M, L, DO, DAE,  # forward outputs, their gradients
        DQ, DK_, DV_, DE_, DF_, DR, DEE,  # gradients to compute
        ROWPTR, COL, EID,
        sq_b, sq_n, sq_h,
        sk_b, sk_n, sk_h,
        sv_b, sv_n, sv_h,
        se_b, se_m, se_h,
        sf_b, sf_m, sf_h,
        sr_b, sr_n, sr_h,
        see_b, see_m,
        so_b, so_n, so_h,
        sae_b, sae_n, sae_h,
        sm_b, sm_n,
        sdk_b, sdk_n, sdk_h,  # strides of DK_ (head stride 0 if shared)
        sdv_b, sdv_n, sdv_h,
        scale, DK, DV, DE, NUM_BLOCKS: tl.constexpr,
        H: tl.constexpr,
        HAS_EF: tl.constexpr, HAS_ASSOC: tl.constexpr,
        BLOCK_E: tl.constexpr, BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr, BLOCK_DE: tl.constexpr,
    ):
        i = tl.program_id(0)
        b = tl.program_id(1)
        # CSR range of the incoming edges
        start = tl.load(ROWPTR + i)
        end = tl.load(ROWPTR + i + 1)
        dk = tl.arange(0, BLOCK_DK)
        dv = tl.arange(0, BLOCK_DV)
        de = tl.arange(0, BLOCK_DE)
        dk_ok = dk < DK
        dv_ok = dv < DV
        de_ok = de < DE
        for h in tl.static_range(H):
            q = tl.load(Q + b * sq_b + i * sq_n + h * sq_h + dk,
                        mask=dk_ok, other=0.0).to(tl.float32)
            m = tl.load(M + b * sm_b + i * sm_n + h)
            denom = tl.load(L + b * sm_b + i * sm_n + h) + 1e-16
            o = tl.load(O + b * so_b + i * so_n + h * so_h + dv,
                        mask=dv_ok, other=0.0)
            do = tl.load(DO + b * so_b + i * so_n + h * so_h + dv,
                         mask=dv_ok, other=0.0)
            delta = tl.sum(o * do, axis=0)  # sum_j a_ji * da_ji
            if HAS_ASSOC:
                r = tl.load(R + b * sr_b + i * sr_n + h * sr_h + de,
                            mask=de_ok, other=0.0).to(tl.float32)
                ae = tl.load(AE + b * sae_b + i * sae_n + h * sae_h + de,
                             mask=de_ok, other=0.0)
                dae = tl.load(DAE + b * sae_b + i * sae_n + h * sae_h + de,
                              mask=de_ok, other=0.0)
                delta += tl.sum(ae * dae, axis=0)
                dr = tl.zeros([BLOCK_DE], dtype=tl.float32)
            dq = tl.zeros([BLOCK_DK], dtype=tl.float32)
            for blk in range(0, NUM_BLOCKS):
                offs = start + blk * BLOCK_E + tl.arange(0, BLOCK_E)
                e_ok = offs < end
                j = tl.load(COL + offs, mask=e_ok, other=0)
                eid = tl.load(EID + offs, mask=e_ok, other=0)
                kmask = e_ok[:, None] & dk_ok[None, :]
                vmask = e_ok[:, None] & dv_ok[None, :]
                k = tl.load(K + b * sk_b + j[:, None] * sk_n + h * sk_h
                            + dk[None, :], mask=kmask, other=0.0)
                k = k.to(tl.float32)
                v = tl.load(V + b * sv_b + j[:, None] * sv_n + h * sv_h
                            + dv[None, :], mask=vmask, other=0.0)
                v = v.to(tl.float32)
                if HAS_EF:
                    k += tl.load(E + b * se_b + eid[:, None] * se_m
                                 + h * se_h + dk[None, :],
                                 mask=kmask, other=0.0).to(tl.float32)
                    v += tl.load(F + b * sf_b + eid[:, None] * sf_m
                                 + h * sf_h + dv[None, :],
                                 mask=vmask, other=0.0).to(tl.float32)
                s = tl.sum(k * q[None, :], axis=1)
                if HAS_ASSOC:
                    emask = e_ok[:, None] & de_ok[None, :]
                    ee = tl.load(EE + b * see_b + eid[:, None] * see_m
                                 + de[None, :], mask=emask, other=0.0)
                    ee = ee.to(tl.float32)
                    s += tl.sum(ee * r[None, :], axis=1)
                s = s * scale
                a = tl.where(e_ok, tl.exp(s - m) / denom, 0.0)

                # d loss / d a_ji, then through the softmax
                da = tl.sum(v * do[None, :], axis=1)
                if HAS_ASSOC:
                    da += tl.sum(ee * dae[None, :], axis=1)
                ds = a * (da - delta) * scale

                # Values: senders (atomic), per-edge term (unique)
                dv_e = a[:, None] * do[None, :]
                tl.atomic_add(DV_ + b * sdv_b + j[:, None] * sdv_n
                              + h * sdv_h + dv[None, :], dv_e, mask=vmask)
                if HAS_EF:
                    tl.store(DF_ + b * sf_b + eid[:, None] * sf_m
                             + h * sf_h + dv[None, :], dv_e, mask=vmask)
                # Keys
                dk_e = ds[:, None] * q[None, :]
                tl.atomic_add(DK_ + b * sdk_b + j[:, None] * sdk_n
                              + h * sdk_h + dk[None, :], dk_e, mask=kmask)
                if HAS_EF:
                    tl.store(DE_ + b * se_b + eid[:, None] * se_m
                             + h * se_h + dk[None, :], dk_e, mask=kmask)
                dq += tl.sum(ds[:, None] * k, axis=0)
                if HAS_ASSOC:
                    dr += tl.sum(ds[:, None] * ee, axis=0)
                    dee = ds[:, None] * r[None, :] + a[:, None] * dae[None, :]
                    # one edge, several heads: accumulate
                    tl.atomic_add(DEE + b * see_b + eid[:, None] * see_m
                                  + de[None, :], dee, mask=emask)
            tl.store(DQ + b * sq_b + i * sq_n + h * sq_h + dk, dq,
                     mask=dk_ok)
            if HAS_ASSOC:
                tl.store(DR + b * sr_b + i * sr_n + h * sr_h + de, dr,
                         mask=de_ok)


def _strides(x, names):
    """Element strides of x for the kernel (0 for a missing tensor)"""
    if x is None:
        return [0] * names
    return list(x.stride())[:names]


def _block_sizes(dk, dv, de):
    block_dk, block_dv = _next_pow2(dk), _next_pow2(dv)
    block_de = _next_pow2(de) if de else 1
    # Keep the per-edge tiles (BLOCK_E x width) at a moderate size
    widest = max(block_dk, block_dv, block_de)
    block_e = max(1, min(16, 4096 // widest))
    return block_e, block_dk, block_dv, block_de


class FusedEdgeAttention(torch.autograd.Function):
    """
    Autograd wrapper of the kernels.

    q: (B, N_rec, H, DK); k: (B, N_send, H or 1, DK); v: (B, N_send, H or 1,
    DV); e_key, e_value: (B, M, H, DK / DV) or None; r: (B, N_rec, H, DE) or
    None; e: (B, M, DE) or None (r and e together). A head dimension of 1 for
    k / v means shared between heads.
    rowptr: (N_rec + 1,) CSR offsets; col, eid: (M,) sender and original edge
    index of the edges in CSR order; max_degree: largest number of incoming
    edges of a receiver (int).

    Returns out (B, N_rec, H, DV) and eout (B, N_rec, H, DE) (None without
    r, e), in the dtype of v / e.
    """

    @staticmethod
    def forward(ctx, q, k, v, e_key, e_value, r, e, rowptr, col, eid, scale,
                max_degree):
        B, N, H, DK = q.shape
        DV = v.shape[-1]
        has_ef = e_key is not None
        has_assoc = r is not None
        DE = e.shape[-1] if has_assoc else 0
        q, r = q.contiguous(), (r.contiguous() if has_assoc else None)
        # Head dimension 1 = shared between heads: stride 0 after expand
        k = k.contiguous().expand(B, k.shape[1], H, DK)
        v = v.contiguous().expand(B, v.shape[1], H, DV)
        if has_ef:
            e_key, e_value = e_key.contiguous(), e_value.contiguous()
        if has_assoc:
            e = e.contiguous()

        dev = q.device
        out = torch.empty(B, N, H, DV, device=dev, dtype=torch.float32)
        eout = (torch.empty(B, N, H, DE, device=dev, dtype=torch.float32)
                if has_assoc else out)
        m = torch.empty(B, N, H, device=dev, dtype=torch.float32)
        l_sum = torch.empty_like(m)
        blocks = _block_sizes(DK, DV, DE)
        num_blocks = -(-int(max_degree) // blocks[0])
        _fwd_kernel[(N, B)](
            q, k, v,
            e_key if has_ef else q, e_value if has_ef else q,
            r if has_assoc else q, e if has_assoc else q,
            out, eout, m, l_sum, rowptr, col, eid,
            *_strides(q, 3), *_strides(k, 3), *_strides(v, 3),
            *_strides(e_key, 3), *_strides(e_value, 3), *_strides(r, 3),
            *_strides(e, 2), *_strides(out, 3), *_strides(eout, 3),
            *_strides(m, 2),
            scale, DK, DV, DE, NUM_BLOCKS=num_blocks,
            H=H, HAS_EF=has_ef, HAS_ASSOC=has_assoc,
            BLOCK_E=blocks[0], BLOCK_DK=blocks[1], BLOCK_DV=blocks[2],
            BLOCK_DE=blocks[3],
        )
        ctx.save_for_backward(q, k, v, e_key, e_value, r, e, out,
                              eout if has_assoc else None, m, l_sum,
                              rowptr, col, eid)
        ctx.scale, ctx.blocks, ctx.num_blocks = scale, blocks, num_blocks
        ctx.dtypes = (q.dtype, k.dtype, v.dtype,
                      e_key.dtype if has_ef else None,
                      e_value.dtype if has_ef else None,
                      r.dtype if has_assoc else None,
                      e.dtype if has_assoc else None)
        result_out = out.to(v.dtype)
        if has_assoc:
            return result_out, eout.to(e.dtype)
        return result_out, None

    @staticmethod
    def backward(ctx, grad_out, grad_eout):
        (q, k, v, e_key, e_value, r, e, out, eout, m, l_sum,
         rowptr, col, eid) = ctx.saved_tensors
        B, N, H, DK = q.shape
        DV = v.shape[-1]
        has_ef, has_assoc = e_key is not None, r is not None
        DE = e.shape[-1] if has_assoc else 0
        f32 = dict(device=q.device, dtype=torch.float32)

        grad_out = grad_out.float().contiguous()
        if has_assoc:
            grad_eout = (torch.zeros_like(eout) if grad_eout is None
                         else grad_eout.float().contiguous())
        dq = torch.empty(B, N, H, DK, **f32)
        # Sender gradients in the original (possibly head-shared) shape;
        # the kernel adds into them through the expanded strides
        k_shared, v_shared = k.stride(2) == 0, v.stride(2) == 0
        dk = torch.zeros(B, k.shape[1], 1 if k_shared else H, DK, **f32)
        dv = torch.zeros(B, v.shape[1], 1 if v_shared else H, DV, **f32)
        dk_view = dk.expand(B, k.shape[1], H, DK)
        dv_view = dv.expand(B, v.shape[1], H, DV)
        de_k = torch.empty_like(e_key, dtype=torch.float32) if has_ef else None
        de_v = (torch.empty_like(e_value, dtype=torch.float32)
                if has_ef else None)
        dr = torch.empty_like(r, dtype=torch.float32) if has_assoc else None
        de = torch.zeros_like(e, dtype=torch.float32) if has_assoc else None

        dummy = q
        blocks = ctx.blocks
        _bwd_kernel[(N, B)](
            q, k, v,
            e_key if has_ef else dummy, e_value if has_ef else dummy,
            r if has_assoc else dummy, e if has_assoc else dummy,
            out, eout if has_assoc else dummy, m, l_sum,
            grad_out, grad_eout if has_assoc else dummy,
            dq, dk_view, dv_view,
            de_k if has_ef else dummy, de_v if has_ef else dummy,
            dr if has_assoc else dummy, de if has_assoc else dummy,
            rowptr, col, eid,
            *_strides(q, 3), *_strides(k, 3), *_strides(v, 3),
            *_strides(e_key, 3), *_strides(e_value, 3), *_strides(r, 3),
            *_strides(e, 2), *_strides(out, 3),
            *_strides(eout if has_assoc else None, 3), *_strides(m, 2),
            *_strides(dk_view, 3), *_strides(dv_view, 3),
            ctx.scale, DK, DV, DE, NUM_BLOCKS=ctx.num_blocks,
            H=H, HAS_EF=has_ef, HAS_ASSOC=has_assoc,
            BLOCK_E=blocks[0], BLOCK_DK=blocks[1], BLOCK_DV=blocks[2],
            BLOCK_DE=blocks[3],
        )
        t_q, t_k, t_v, t_ek, t_ev, t_r, t_e = ctx.dtypes
        return (
            dq.to(t_q), dk.to(t_k), dv.to(t_v),
            de_k.to(t_ek) if has_ef else None,
            de_v.to(t_ev) if has_ef else None,
            dr.to(t_r) if has_assoc else None,
            de.to(t_e) if has_assoc else None,
            None, None, None, None, None,
        )


def fused_edge_attention(q, k, v, e_key, e_value, r, e, rowptr, col, eid,
                         scale, max_degree):
    """See FusedEdgeAttention"""
    if not available(q.device):
        raise RuntimeError(
            "The triton attention backend needs Triton and a CUDA device "
            "(or TRITON_INTERPRET=1 for CPU tests)"
        )
    return FusedEdgeAttention.apply(q, k, v, e_key, e_value, r, e, rowptr,
                                    col, eid, scale, max_degree)
