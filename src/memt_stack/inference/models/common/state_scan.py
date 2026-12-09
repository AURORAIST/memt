"""WY state recurrence for dense output and exclusive in-place candidate slots."""

import triton
import triton.language as tl


@triton.jit
def _fwd_h_kernel(
    kg,
    w_wy,
    u_wy,
    gk,
    snaps,
    h0,  # [N_sample, H, K, V] fp32
    ht,  # [N_sample, H, K, V] fp32
    state_slots,
    write_slots,
    SLOT_CAPACITY: tl.constexpr,
    SPLIT_SLOTS: tl.constexpr,
    sample_chunk_offsets,  # [N_sample + 1]
    chunk_tok0,  # [NT]
    chunk_len,  # [NT]
    chunk_block_ids,
    chunk_is_block_start,
    chunk_commits,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_H0: tl.constexpr,
    STORE_HT: tl.constexpr,
    PAGED: tl.constexpr = False,
    STORE_SNAPS: tl.constexpr = True,
):
    pid = tl.program_id(0)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, BT)
    m_k, m_v = o_k < K, o_v < V
    m_kv = m_k[:, None] & m_v[None, :]
    d_kv = o_k[:, None] * V + o_v[None, :]

    slot = i_n
    write_slot = i_n
    m_read, m_write = m_kv, m_kv
    if SLOT_CAPACITY and not PAGED:
        slot = tl.load(state_slots + i_n).to(tl.int64)
        write_slot = slot
        m_read = m_kv & (slot >= 0) & (slot < SLOT_CAPACITY)
        m_write = m_read
    if SPLIT_SLOTS and not PAGED:
        # The write destination is a separate candidate slot than the source.
        write_slot = tl.load(write_slots + i_n).to(tl.int64)
        m_write = m_kv & (write_slot >= 0) & (write_slot < SLOT_CAPACITY)

    if PAGED:
        address = tl.load(state_slots + i_n * H + i_h)
        target = address
        if SPLIT_SLOTS:
            target = tl.load(write_slots + i_n * H + i_h)
        read_base = address.to(tl.pointer_type(tl.float32))
        write_base = target.to(tl.pointer_type(tl.float32))
        m_read = m_kv & (address != 0)
        m_write = m_kv & (target != 0)
    else:
        if USE_H0:
            read_base = h0 + (slot * H + i_h).to(tl.int64) * K * V
        if STORE_HT:
            write_base = ht + (write_slot * H + i_h).to(tl.int64) * K * V
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_H0:
        b_h += tl.load(read_base + d_kv, mask=m_read, other=0.0)

    c0 = tl.load(sample_chunk_offsets + i_n).to(tl.int64)
    c1 = tl.load(sample_chunk_offsets + i_n + 1).to(tl.int64)
    for c in range(c0, c1):
        i_block = tl.load(chunk_block_ids + c).to(tl.int64)
        is_block_start = tl.load(chunk_is_block_start + c)
        tok0 = tl.load(chunk_tok0 + c).to(tl.int64)
        clen = tl.load(chunk_len + c)

        if STORE_SNAPS and not SLOT_CAPACITY:
            tl.store(
                snaps + (i_block * H + i_h) * K * V + d_kv,
                b_h,
                mask=m_kv & (is_block_start != 0),
            )

        row = tok0 + o_t
        m_t = o_t < clen
        m_tk = m_t[:, None] & m_k[None, :]
        m_tv = m_t[:, None] & m_v[None, :]
        d_tk = (row[:, None] * H + i_h) * K + o_k[None, :]
        d_tv = (row[:, None] * H + i_h) * V + o_v[None, :]

        # v_new = u_wy − w_wy @ S
        b_w = tl.load(w_wy + d_tk, mask=m_tk, other=0.0)
        b_u = tl.load(u_wy + d_tv, mask=m_tv, other=0.0)
        b_vn = b_u - tl.dot(b_w, b_h.to(b_w.dtype))

        commit = tl.load(chunk_commits + c) != 0
        # S ← Diag(2^g_last) S + kgᵀ v_new
        b_gl = tl.load(
            gk + ((tok0 + clen - 1) * H + i_h) * K + o_k, mask=m_k, other=0.0
        )
        b_h = tl.where(commit, b_h * tl.exp2(b_gl.to(tl.float32))[:, None], b_h)
        b_k = tl.load(
            kg + (row[None, :] * H + i_h) * K + o_k[:, None],
            mask=m_k[:, None] & m_t[None, :],
            other=0.0,
        )
        b_h = tl.where(commit, b_h + tl.dot(b_k, b_vn.to(b_k.dtype)), b_h)

    if STORE_HT:
        tl.store(
            write_base + d_kv,
            b_h,
            mask=m_write,
        )


@triton.jit
def _fwd_h_wy_kernel(
    key,  # [1, T, H, K] bf16, erase gate already folded in
    value,  # [1, T, H, V] bf16
    w_gate,  # [1, T, H, V] bf16
    gk,  # [1, T, H, K] fp32 cumulative decay, log2 units
    akk,  # [1, T, H, BT] bf16 solved chunk inverse
    snaps,
    h0,  # [N_sample, H, K, V] fp32
    ht,  # [N_sample, H, K, V] fp32
    state_slots,
    write_slots,
    SLOT_CAPACITY: tl.constexpr,
    SPLIT_SLOTS: tl.constexpr,
    sample_chunk_offsets,  # [N_sample + 1]
    chunk_tok0,  # [NT]
    chunk_len,  # [NT]
    chunk_block_ids,
    chunk_is_block_start,
    chunk_commits,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_H0: tl.constexpr,
    STORE_HT: tl.constexpr,
    PAGED: tl.constexpr = False,
    STORE_SNAPS: tl.constexpr = True,
):
    """One pass for the WY write/value transforms and the state recurrence.

    The released path materializes ``w = A @ (k 2^g)`` and ``u = A @ (v w_gate)``
    in global memory and reads them back here. Forming both tiles from the solved
    chunk inverse removes that round trip and one kernel launch.
    """
    pid = tl.program_id(0)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, BT)
    m_k, m_v = o_k < K, o_v < V
    m_kv = m_k[:, None] & m_v[None, :]
    d_kv = o_k[:, None] * V + o_v[None, :]

    slot = i_n
    write_slot = i_n
    m_read, m_write = m_kv, m_kv
    if SLOT_CAPACITY and not PAGED:
        slot = tl.load(state_slots + i_n).to(tl.int64)
        write_slot = slot
        m_read = m_kv & (slot >= 0) & (slot < SLOT_CAPACITY)
        m_write = m_read
    if SPLIT_SLOTS and not PAGED:
        write_slot = tl.load(write_slots + i_n).to(tl.int64)
        m_write = m_kv & (write_slot >= 0) & (write_slot < SLOT_CAPACITY)

    if PAGED:
        address = tl.load(state_slots + i_n * H + i_h)
        target = address
        if SPLIT_SLOTS:
            target = tl.load(write_slots + i_n * H + i_h)
        read_base = address.to(tl.pointer_type(tl.float32))
        write_base = target.to(tl.pointer_type(tl.float32))
        m_read = m_kv & (address != 0)
        m_write = m_kv & (target != 0)
    else:
        if USE_H0:
            read_base = h0 + (slot * H + i_h).to(tl.int64) * K * V
        if STORE_HT:
            write_base = ht + (write_slot * H + i_h).to(tl.int64) * K * V
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_H0:
        b_h += tl.load(read_base + d_kv, mask=m_read, other=0.0)

    c0 = tl.load(sample_chunk_offsets + i_n).to(tl.int64)
    c1 = tl.load(sample_chunk_offsets + i_n + 1).to(tl.int64)
    for c in range(c0, c1):
        i_block = tl.load(chunk_block_ids + c).to(tl.int64)
        is_block_start = tl.load(chunk_is_block_start + c)
        tok0 = tl.load(chunk_tok0 + c).to(tl.int64)
        clen = tl.load(chunk_len + c)

        if STORE_SNAPS and not SLOT_CAPACITY:
            tl.store(
                snaps + (i_block * H + i_h) * K * V + d_kv,
                b_h,
                mask=m_kv & (is_block_start != 0),
            )

        row = tok0 + o_t
        m_t = o_t < clen
        m_tk = m_t[:, None] & m_k[None, :]
        m_tv = m_t[:, None] & m_v[None, :]
        m_tt = m_t[:, None] & (o_t[None, :] < clen)
        d_tk = (row[:, None] * H + i_h) * K + o_k[None, :]
        d_tv = (row[:, None] * H + i_h) * V + o_v[None, :]
        d_ta = (row[:, None] * H + i_h) * BT + o_t[None, :]

        b_g = tl.load(gk + d_tk, mask=m_tk, other=0.0).to(tl.float32)
        b_key = tl.load(key + d_tk, mask=m_tk, other=0.0)
        b_A = tl.load(akk + d_ta, mask=m_tt, other=0.0)
        b_v = tl.load(value + d_tv, mask=m_tv, other=0.0)
        b_wg = tl.load(w_gate + d_tv, mask=m_tv, other=0.0)

        # w = A @ (k 2^g), u = A @ (v w_gate), both rounded as the stored copies.
        b_w = tl.dot(b_A, (b_key * tl.exp2(b_g)).to(b_key.dtype)).to(b_key.dtype)
        b_u = tl.dot(b_A, (b_v * b_wg).to(b_v.dtype)).to(b_v.dtype)
        b_vn = b_u - tl.dot(b_w, b_h.to(b_w.dtype))

        commit = tl.load(chunk_commits + c) != 0
        # S ← Diag(2^g_last) S + kgᵀ v_new, with kg = k 2^(g_last - g).
        b_gl = tl.load(
            gk + ((tok0 + clen - 1) * H + i_h) * K + o_k, mask=m_k, other=0.0
        )
        b_gl = b_gl.to(tl.float32)
        b_h = tl.where(commit, b_h * tl.exp2(b_gl)[:, None], b_h)
        b_kg = (b_key * tl.exp2(b_gl[None, :] - b_g)).to(b_key.dtype)
        b_h = tl.where(commit, b_h + tl.dot(tl.trans(b_kg), b_vn.to(b_key.dtype)), b_h)

    if STORE_HT:
        tl.store(
            write_base + d_kv,
            b_h,
            mask=m_write,
        )
