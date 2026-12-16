// ---------------------------------------------------------------------------
// qwen4exp (Qwen3.8 Flash Next): the kernels of the hyper-connections, the
// n-gram embeddings, the sparse attention (QSA) and the control vector, after
// `model/qwen4exp.rs` and `control.rs`. Appended to kernels.metal, whose
// helpers they use.

// the hc streams of a row are `hc` rows of `e` floats in a row of `hc*e`

struct HcArgs {
    int e;        // floats of a stream
    int hc;       // streams
    int rows;     // tokens
    float eps;
    float inv;    // 1/hc
};

// rms norm of every stream (`rows*hc` rows of `e`), each with its stream's
// weights `w[stream*e..]`
kernel void hc_norm(
        constant HcArgs & a [[buffer(0)]],
        device const float * x [[buffer(1)]],
        device const float * w [[buffer(2)]],
        device       float * out [[buffer(3)]],
        uint   row  [[threadgroup_position_in_grid]],
        ushort tid  [[thread_position_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[32];
    device const float * xr = x + row*a.e;
    device const float * wr = w + (row % a.hc)*a.e;
    float ss = 0.f;
    for (int i = tid; i < a.e; i += ntg) {
        ss += xr[i]*xr[i];
    }
    ss = simd_sum(ss);
    if (ntg > 32) {
        if (lane == 0) {
            partial[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = lane < (ntg + 31)/32 ? partial[lane] : 0.f;
        ss = simd_sum(ss);
    }
    const float scale = rsqrt(ss/a.e + a.eps);
    device float * o = out + row*a.e;
    for (int i = tid; i < a.e; i += ntg) {
        o[i] = xr[i]*scale*wr[i];
    }
}

// silu(x / hc), in place: the gate's bottleneck, `rows` rows of `e` (its width)
kernel void hc_silu(
        constant HcArgs & a [[buffer(0)]],
        device float * x [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
    if ((int) i < a.rows*a.e) {
        x[i] = silu(x[i]*a.inv);
    }
}

// the block's input: the mean of the normed streams `xn` gated by
// sigmoid(gate), `rows` rows of `e`
kernel void hc_mix(
        constant HcArgs & a [[buffer(0)]],
        device const float * xn   [[buffer(1)]],
        device const float * gate [[buffer(2)]],
        device       float * out  [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int i = gid.x, t = gid.y;
    if (i >= a.e) {
        return;
    }
    float acc = 0.f;
    for (int s = 0; s < a.hc; s++) {
        const int at = (t*a.hc + s)*a.e + i;
        acc += xn[at]*sigmoid(gate[at]);
    }
    out[t*a.e + i] = acc*a.inv;
}

// the block's output `y` (`rows` rows of `e`) added to each stream of `res`
// with the weight 2 sigmoid(inject/hc) of the stream
kernel void hc_combine(
        constant HcArgs & a [[buffer(0)]],
        device       float * res    [[buffer(1)]],
        device const float * y      [[buffer(2)]],
        device const float * inject [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int j = gid.x, t = gid.y;
    if (j >= a.hc*a.e) {
        return;
    }
    const int s = j / a.e, i = j % a.e;
    const float w = 2.f*sigmoid(inject[t*a.hc + s]*a.inv);
    res[t*a.hc*a.e + j] += y[t*a.e + i]*w;
}

// ---------------------------------------------------------------------------
// control vector: a direction per layer on every stream row

struct CvecArgs {
    int e;
    int mode;     // 0 add, 1 project
    float scale;  // project: |d|
};

kernel void cvec_apply(
        constant CvecArgs & a [[buffer(0)]],
        device       float * h [[buffer(1)]],
        device const float * d [[buffer(2)]],
        uint   row  [[threadgroup_position_in_grid]],
        ushort tid  [[thread_position_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[32];
    device float * hr = h + row*a.e;
    if (a.mode == 0) {
        for (int i = tid; i < a.e; i += ntg) {
            hr[i] += d[i];
        }
        return;
    }
    float p = 0.f;
    for (int i = tid; i < a.e; i += ntg) {
        p += hr[i]*d[i];
    }
    p = simd_sum(p);
    if (ntg > 32) {
        if (lane == 0) {
            partial[sg] = p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p = lane < (ntg + 31)/32 ? partial[lane] : 0.f;
        p = simd_sum(p);
    }
    const float c = a.scale*p;
    for (int i = tid; i < a.e; i += ntg) {
        hr[i] -= c*d[i];
    }
}

// ---------------------------------------------------------------------------
// n-gram embeddings

struct PleArgs {
    int e;
    int hc;
    float eps;
    float inv_sqrt;  // 1/sqrt(e)
};

// per (token, stream): the key and the stream normed with their weights,
// the gate sigmoid(sign(s) sqrt(|s|)) of their scaled dot s, the gated
// value, and its norm (the conv's input)
kernel void ple_gate(
        constant PleArgs & a [[buffer(0)]],
        device const float * key    [[buffer(1)]],  // [rows][hc][e]
        device const float * value  [[buffer(2)]],  // [rows][e]
        device const float * res    [[buffer(3)]],  // [rows][hc][e]
        device const float * nkey   [[buffer(4)]],  // [hc][e]
        device const float * nquery [[buffer(5)]],
        device const float * nconv  [[buffer(6)]],
        device       float * gated  [[buffer(7)]],  // [rows][hc][e]
        device       float * normed [[buffer(8)]],  // [rows][hc][e]
        uint   row  [[threadgroup_position_in_grid]],
        ushort tid  [[thread_position_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float3 partial[32];
    threadgroup float total[2];
    const int s = row % a.hc, t = row / a.hc;
    device const float * k = key + row*a.e;
    device const float * q = res + row*a.e;
    device const float * wk = nkey + s*a.e;
    device const float * wq = nquery + s*a.e;
    // the sums of squares of the key and the stream, and of their weighted product
    float3 acc = 0.f;
    for (int i = tid; i < a.e; i += ntg) {
        acc += float3(k[i]*k[i], q[i]*q[i], k[i]*wk[i]*q[i]*wq[i]);
    }
    acc = float3(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z));
    if (lane == 0) {
        partial[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float3 v = lane < (ntg + 31)/32 ? partial[lane] : float3(0.f);
        v = float3(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z));
        if (lane == 0) {
            const float rk = rsqrt(v.x/a.e + a.eps), rq = rsqrt(v.y/a.e + a.eps);
            const float sc = v.z*rk*rq*a.inv_sqrt;
            const float mag = sqrt(max(fabs(sc), 1e-6f));
            total[0] = sigmoid(sc > 0.f ? mag : (sc < 0.f ? -mag : 0.f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = total[0];
    device const float * v = value + t*a.e;
    device float * g = gated + row*a.e;
    float ss = 0.f;
    for (int i = tid; i < a.e; i += ntg) {
        const float x = v[i]*gate;
        g[i] = x;
        ss += x*x;
    }
    ss = simd_sum(ss);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        partial[sg].x = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v2 = lane < (ntg + 31)/32 ? partial[lane].x : 0.f;
        v2 = simd_sum(v2);
        if (lane == 0) {
            total[1] = rsqrt(v2/a.e + a.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = total[1];
    device const float * wc = nconv + s*a.e;
    device float * nr = normed + row*a.e;
    for (int i = tid; i < a.e; i += ntg) {
        nr[i] = g[i]*r*wc[i];
    }
}

struct PleConvArgs {
    int channels;  // hc*e
    int n;         // tokens of the sequence in the pass
    int taps;
    int dil;       // the n-gram size
    int hist;      // (taps - 1)*dil rows of history, at most 16
    int slot;
    int slots;
    int save;
};

// the causal depthwise conv dilated by the n-gram size over the history
// (`[slots][hist][channels]`, the slot `slot`'s) and the pass's `normed`
// rows, silu; adds `gated` and it to the streams `res`. As `ssm_conv`'s
// state: with `save` (a verify pass) the history after token t goes to slot
// `slot + 1 + t`, else the last one back to `slot`.
kernel void ple_conv(
        constant PleConvArgs & a [[buffer(0)]],
        device const float * normed [[buffer(1)]],  // [n][channels]
        device const float * gated  [[buffer(2)]],
        device const float * w      [[buffer(3)]],  // [channels][taps]
        device       float * state  [[buffer(4)]],
        device       float * res    [[buffer(5)]],  // [n][channels]
        uint ch [[thread_position_in_grid]]) {
    if ((int) ch >= a.channels) {
        return;
    }
    const int C = a.channels, H = a.hist;
    // the last H inputs, oldest first
    float buf[16];
    device float * st = state + a.slot*H*C + ch;
    for (int r = 0; r < H; r++) {
        buf[r] = st[r*C];
    }
    device const float * wc = w + ch*a.taps;
    for (int t = 0; t < a.n; t++) {
        const float x = normed[t*C + ch];
        // tap k reads the input (taps - 1 - k)*dil back, the last tap x itself
        float acc = wc[a.taps - 1]*x;
        for (int k = 0; k < a.taps - 1; k++) {
            acc += wc[k]*buf[H - (a.taps - 1 - k)*a.dil];
        }
        res[t*C + ch] += gated[t*C + ch] + silu(acc);
        for (int r = 0; r + 1 < H; r++) {
            buf[r] = buf[r + 1];
        }
        buf[H - 1] = x;
        if (a.save) {
            device float * sv = state + ((a.slot + 1 + t) % a.slots)*H*C + ch;
            for (int r = 0; r < H; r++) {
                sv[r*C] = buf[r];
            }
        }
    }
    if (!a.save) {
        for (int r = 0; r < H; r++) {
            st[r*C] = buf[r];
        }
    }
}

// ---------------------------------------------------------------------------
// sparse attention (QSA)

struct QsaArgs {
    int d;        // indexer key / head size
    int heads;    // indexer query heads
    int kpool;    // positions per pooled key
    int n_rot;    // rotated dims
    int pos0;     // first position of the pass
    int n;        // tokens of the pass
    int pool0;    // first block to pool
    int pools;    // blocks to pool
    int n_top;    // blocks a token attends to
    float eps;
    float scale;  // 1/sqrt(d)
    int score_stride;  // floats of a token's row of scores
    int sel_stride;    // ints of a token's row of positions
};

// the pooled key of block `pool0 + tg`: the mean of its raw keys from the
// cache `idx` ([pos][d]), normed, rotated to its first position
kernel void qsa_pool(
        constant QsaArgs & a [[buffer(0)]],
        device const float * idx      [[buffer(1)]],
        device const float * k_norm   [[buffer(2)]],
        device const float * inv_freq [[buffer(3)]],
        device       float * pooled   [[buffer(4)]],
        uint   tg   [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int MAXE = 8;  // d up to 256
    const int j = a.pool0 + tg;
    const int E = a.d/32;
    float vals[MAXE];
    float ss = 0.f;
    for (int e = 0; e < E; e++) {
        float m = 0.f;
        for (int p = j*a.kpool; p < (j + 1)*a.kpool; p++) {
            m += idx[p*a.d + lane + 32*e];
        }
        vals[e] = m/a.kpool;
        ss += vals[e]*vals[e];
    }
    ss = simd_sum(ss);
    const float sc = rsqrt(ss/a.d + a.eps);
    for (int e = 0; e < E; e++) {
        vals[e] *= sc*k_norm[lane + 32*e];
    }
    const int m = a.n_rot/64;
    const int pos = j*a.kpool;
    for (int e = 0; e < m; e++) {
        const float theta = pos*inv_freq[lane + 32*e];
        const float c = precise::cos(theta), s = precise::sin(theta);
        const float x0 = vals[e], x1 = vals[e + m];
        vals[e] = x0*c - x1*s;
        vals[e + m] = x0*s + x1*c;
    }
    for (int e = 0; e < E; e++) {
        pooled[j*a.d + lane + 32*e] = vals[e];
    }
}

// the indexer query heads of token `tg.y`, head `tg.x`, normed and rotated,
// in place
kernel void qsa_query(
        constant QsaArgs & a [[buffer(0)]],
        device       float * q        [[buffer(1)]],  // [n][heads][d]
        device const float * q_norm   [[buffer(2)]],
        device const float * inv_freq [[buffer(3)]],
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int MAXE = 8;
    const int E = a.d/32;
    device float * r = q + (tg.y*a.heads + tg.x)*a.d;
    float vals[MAXE];
    float ss = 0.f;
    for (int e = 0; e < E; e++) {
        vals[e] = r[lane + 32*e];
        ss += vals[e]*vals[e];
    }
    ss = simd_sum(ss);
    const float sc = rsqrt(ss/a.d + a.eps);
    for (int e = 0; e < E; e++) {
        vals[e] *= sc*q_norm[lane + 32*e];
    }
    const int m = a.n_rot/64;
    const int pos = a.pos0 + tg.y;
    for (int e = 0; e < m; e++) {
        const float theta = pos*inv_freq[lane + 32*e];
        const float c = precise::cos(theta), s = precise::sin(theta);
        const float x0 = vals[e], x1 = vals[e + m];
        vals[e] = x0*c - x1*s;
        vals[e + m] = x0*s + x1*c;
    }
    for (int e = 0; e < E; e++) {
        r[lane + 32*e] = vals[e];
    }
}

// the score of block j for token t: the heads' rectified dots, summed,
// for the blocks the token sees; a simdgroup per (block, token)
kernel void qsa_score(
        constant QsaArgs & a [[buffer(0)]],
        device const float * q      [[buffer(1)]],  // [n][heads][d]
        device const float * pooled [[buffer(2)]],  // [blocks][d]
        device       float * score  [[buffer(3)]],  // [n][score_stride]
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort sg   [[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const int t = tg.y;
    const int j = tg.x*nsg + sg;
    const int visible = (a.pos0 + t + 1)/a.kpool;
    if (j >= visible) {
        return;
    }
    device const float * k = pooled + j*a.d;
    float total = 0.f;
    for (int h = 0; h < a.heads; h++) {
        device const float * qh = q + (t*a.heads + h)*a.d;
        float dot = 0.f;
        for (int i = lane; i < a.d; i += 32) {
            dot += qh[i]*k[i];
        }
        dot = simd_sum(dot);
        total += max(dot, 0.f)*a.scale;
    }
    if (lane == 0) {
        score[t*a.score_stride + j] = total;
    }
}

// Tiled FP32 MMA QSA block scorer for prefill (`n >= 8`, `d <= 128`, `d % 32 == 0`):
// computes a 32x32 tile of (tokens x pooled blocks), reading each pooled key block
// once across all `a.heads` query heads and using `simdgroup_float8x8` (pure FP32).
kernel void qsa_score_tiled(
        constant QsaArgs & a [[buffer(0)]],
        device const float * q      [[buffer(1)]],  // [n][heads][d]
        device const float * pooled [[buffer(2)]],  // [blocks][d]
        device       float * score  [[buffer(3)]],  // [n][score_stride]
        threadgroup  float * shm    [[threadgroup(0)]],
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr int BT = 32;
    constexpr int BJ = 32;
    constexpr int BK = 32;
    const int t0 = (int) tg.y * BT;
    const int j0 = (int) tg.x * BJ;
    const int t_max = min(t0 + BT - 1, a.n - 1);
    const int vis_max = (a.pos0 + t_max + 1) / a.kpool;
    if (j0 >= vis_max) {
        return;
    }

    const int d = a.d;
    const int d4 = d / 4;
    threadgroup float * sk = shm;            // [32][d]
    threadgroup float * sq = sk + BJ * d;    // [32][32]

    // Cooperatively load the 32 pooled key blocks once for all query heads
    for (int idx = tid; idx < BJ * d4; idx += 128) {
        const int r = idx / d4;
        const int c4 = idx % d4;
        float4 v = float4(0.f);
        if (j0 + r < vis_max) {
            v = ((device const float4 *) (pooled + (j0 + r) * d))[c4];
        }
        ((threadgroup float4 *) sk)[idx] = v;
    }

    const int sg_r = sg / 2; // 0..1 -> rows 16*sg_r + [0..15]
    const int sg_c = sg % 2; // 0..1 -> cols 16*sg_c + [0..15]

    simdgroup_float8x8 acc[2][2];
    FOR_UNROLL (int i = 0; i < 2; i++) {
        FOR_UNROLL (int j = 0; j < 2; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }

    for (int h = 0; h < a.heads; h++) {
        simdgroup_float8x8 ms[2][2];
        FOR_UNROLL (int i = 0; i < 2; i++) {
            FOR_UNROLL (int j = 0; j < 2; j++) {
                ms[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
            }
        }
        for (int k0 = 0; k0 < d; k0 += BK) {
            for (int idx = tid; idx < BT * (BK / 4); idx += 128) {
                const int r = idx / (BK / 4);
                const int c4 = idx % (BK / 4);
                float4 v = float4(0.f);
                if (t0 + r < a.n) {
                    v = ((device const float4 *) (q + ((t0 + r) * a.heads + h) * d + k0))[c4];
                }
                ((threadgroup float4 *) sq)[idx] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (int kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 mq[2];
                simdgroup_load(mq[0], sq + (16 * sg_r + 0) * BK + kk, BK);
                simdgroup_load(mq[1], sq + (16 * sg_r + 8) * BK + kk, BK);
                FOR_UNROLL (int j = 0; j < 2; j++) {
                    simdgroup_float8x8 mk;
                    simdgroup_load(mk, sk + (16 * sg_c + 8 * j) * d + k0 + kk, d, 0, true);
                    simdgroup_multiply_accumulate(ms[0][j], mq[0], mk, ms[0][j]);
                    simdgroup_multiply_accumulate(ms[1][j], mq[1], mk, ms[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        FOR_UNROLL (int i = 0; i < 2; i++) {
            FOR_UNROLL (int j = 0; j < 2; j++) {
                thread auto & me = ms[i][j].thread_elements();
                thread auto & ae = acc[i][j].thread_elements();
                ae[0] += max(me[0], 0.f) * a.scale;
                ae[1] += max(me[1], 0.f) * a.scale;
            }
        }
    }

    FOR_UNROLL (int i = 0; i < 2; i++) {
        FOR_UNROLL (int j = 0; j < 2; j++) {
            simdgroup_store(acc[i][j], sq + (16 * sg_r + 8 * i) * BJ + (16 * sg_c + 8 * j), BJ);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = tid; idx < BT * BJ; idx += 128) {
        const int r = idx / BJ;
        const int c = idx % BJ;
        const int t = t0 + r;
        const int j = j0 + c;
        if (t < a.n && j < (a.pos0 + t + 1) / a.kpool) {
            score[t * a.score_stride + j] = sq[idx];
        }
    }
}

// The positions token `tg` attends to, in increasing order, and their count:
// those of its `n_top` blocks of highest score (the lower index first among
// equal scores) and of its incomplete block. The scores are non-negative,
// so their bits order as unsigned integers: a radix select of 4 rounds of 8
// bits finds the `n_top`th largest. A token that sees `n_top` blocks or
// fewer attends to all its positions.
kernel void qsa_select(
        constant QsaArgs & a [[buffer(0)]],
        device const float * score [[buffer(1)]],  // [n][score_stride]
        device       int   * sel   [[buffer(2)]],  // [n][sel_stride]
        device       int   * count [[buffer(3)]],  // [n]
        uint   t    [[threadgroup_position_in_grid]],
        ushort tid  [[thread_position_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint shared_[4];
    threadgroup uint scan[32];
    const int p = a.pos0 + t;
    const int visible = (p + 1)/a.kpool;
    device const uint * sc = (device const uint *) (score + t*a.score_stride);
    device int * out = sel + t*a.sel_stride;
    if (visible <= a.n_top) {
        for (int i = tid; i <= p; i += ntg) {
            out[i] = i;
        }
        if (tid == 0) {
            count[t] = p + 1;
        }
        return;
    }
    // the threshold: the bits of the n_top-th largest score, a byte a round
    uint prefix = 0, mask = 0;
    int want = a.n_top;  // among those matching the prefix
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += ntg) {
            atomic_store_explicit(&hist[i], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = tid; j < visible; j += ntg) {
            const uint v = sc[j];
            if ((v & mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(v >> shift) & 255], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int above = 0;
            int b = 255;
            for (; b > 0; b--) {
                const int c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (above + c >= want) {
                    break;
                }
                above += c;
            }
            shared_[0] = b;
            shared_[1] = above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= shared_[0] << shift;
        mask |= 255u << shift;
        want -= shared_[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // `want` of the blocks equal to the threshold `prefix`, the first ones:
    // then every block above it. An ordered compaction, a chunk of `ntg`
    // blocks at a time.
    const uint thr = prefix;
    int equal_left = want;
    int written = 0;
    for (int base = 0; base < visible; base += ntg) {
        const int j = base + tid;
        const uint v = j < visible ? sc[j] : 0;
        const bool eq = j < visible && v == thr;
        // the rank of this block among the chunk's equal ones
        uint e_pre = simd_prefix_exclusive_sum((uint) eq);
        uint e_tot = simd_sum((uint) eq);
        if (lane == 0) {
            scan[sg] = e_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint e_off = 0, e_all = 0;
        for (int s = 0; s < (ntg + 31)/32; s++) {
            e_off += s < sg ? scan[s] : 0;
            e_all += scan[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool take = j < visible && (v > thr || (eq && (int) (e_off + e_pre) < equal_left));
        // its slot among the chunk's taken blocks
        uint t_pre = simd_prefix_exclusive_sum((uint) take);
        uint t_tot = simd_sum((uint) take);
        if (lane == 0) {
            scan[sg] = t_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint t_off = 0, t_all = 0;
        for (int s = 0; s < (ntg + 31)/32; s++) {
            t_off += s < sg ? scan[s] : 0;
            t_all += scan[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (take) {
            const int slot = (written + t_off + t_pre)*a.kpool;
            for (int k = 0; k < a.kpool; k++) {
                out[slot + k] = j*a.kpool + k;
            }
        }
        written += t_all;
        equal_left -= min((int) e_all, equal_left);
    }
    // the incomplete block, the token's own position the last
    const int tail0 = visible*a.kpool;
    for (int i = tid; tail0 + i <= p; i += ntg) {
        out[written*a.kpool + i] = tail0 + i;
    }
    if (tid == 0) {
        count[t] = written*a.kpool + (p + 1 - tail0);
    }
}

// Attention of query head `tg.x` of token `tg.y` to the positions of
// `sel`, online softmax over chunks of 32 positions a simdgroup; the
// simdgroups' partial results are merged in threadgroup memory. The output
// is gated by sigmoid of the gate half of the query projection.
struct SelArgs {
    int n_head;
    int n_kv;
    int hd;
    float scale;
    int sel_stride;
};

kernel void attn_sel(
        constant SelArgs & a [[buffer(0)]],
        device const float * q     [[buffer(1)]],  // [n][n_head][hd], normed and rotated
        device const half  * kc    [[buffer(2)]],  // [pos][n_kv][hd]
        device const half  * vc    [[buffer(3)]],
        device const int   * sel   [[buffer(4)]],
        device const int   * count [[buffer(5)]],
        device const float * qg    [[buffer(6)]],  // [n][n_head][2][hd]: the gate halves
        device       float * out   [[buffer(7)]],  // [n][n_head][hd]
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort sg   [[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int MAXE = 16;  // hd up to 512
    threadgroup float tm[32], tl[32];
    threadgroup float to[512];
    const int head = tg.x, t = tg.y;
    const int kvh = head / (a.n_head / a.n_kv);
    const int hd = a.hd, E = hd/32;
    const int kv_dim = a.n_kv*hd;
    device const float * qh = q + (t*a.n_head + head)*hd;
    float qv[MAXE], acc[MAXE];
    for (int e = 0; e < E; e++) {
        qv[e] = qh[lane + 32*e]*a.scale;
        acc[e] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    device const int * s = sel + t*a.sel_stride;
    const int n = count[t];
    for (int i = sg; i < n; i += nsg) {
        const int p = s[i];
        device const half * k = kc + p*kv_dim + kvh*hd;
        float dot = 0.f;
        for (int e = 0; e < E; e++) {
            dot += qv[e]*(float) k[lane + 32*e];
        }
        dot = simd_sum(dot);
        const float mn = max(m, dot);
        const float c = exp(m - mn), w = exp(dot - mn);
        device const half * v = vc + p*kv_dim + kvh*hd;
        for (int e = 0; e < E; e++) {
            acc[e] = acc[e]*c + w*(float) v[lane + 32*e];
        }
        l = l*c + w;
        m = mn;
    }
    if (lane == 0) {
        tm[sg] = m;
        tl[sg] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = -INFINITY;
    for (int g = 0; g < nsg; g++) {
        gm = max(gm, tm[g]);
    }
    float gl = 0.f;
    for (int g = 0; g < nsg; g++) {
        gl += tl[g]*(tm[g] == -INFINITY ? 0.f : exp(tm[g] - gm));
    }
    const float mine = m == -INFINITY ? 0.f : exp(m - gm);
    for (int i = lane + 32*sg; i < hd; i += 32*nsg) {
        to[i] = 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < nsg; g++) {
        if (g == sg) {
            for (int e = 0; e < E; e++) {
                to[lane + 32*e] += acc[e]*mine;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device const float * gate = qg + (t*a.n_head + head)*2*hd + hd;
    device float * o = out + (t*a.n_head + head)*hd;
    for (int i = lane + 32*sg; i < hd; i += 32*nsg) {
        o[i] = to[i]/gl*sigmoid(gate[i]);
    }
}

// Tiled, GQA-shared sparse FlashAttention for prefill (`n > ATTN_SEL_FEW`):
// One threadgroup takes 1 token `tg.x`, 1 kv head `tg.y`, and up to 16 query
// heads starting at `16*tg.z`, loading each selected K/V row ONCE across all
// query heads of the KV group and computing Q@K^T and P@V with simdgroup MMA.
template <int HD>
kernel void attn_sel_flash(
        constant SelArgs & a [[buffer(0)]],
        device const float * q     [[buffer(1)]],  // [n][n_head][hd], normed and rotated
        device const half  * kc    [[buffer(2)]],  // [pos][n_kv][hd]
        device const half  * vc    [[buffer(3)]],
        device const int   * sel   [[buffer(4)]],
        device const int   * count [[buffer(5)]],
        device const float * qg    [[buffer(6)]],  // [n][n_head][2][hd]: the gate halves
        device       float * out   [[buffer(7)]],  // [n][n_head][hd]
        threadgroup  half  * shm   [[threadgroup(0)]],
        uint3  tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr int R   = 16;
    constexpr int C   = 32;
    constexpr int NSG = 4;
    constexpr int RT  = R / 8;       // 2
    constexpr int DT  = HD / 8;      // 16 or 32
    constexpr int OD  = DT / NSG;    // 4 or 8
    constexpr int NQ  = R / NSG;     // 4

    threadgroup half  * sq  = shm;                                    // [16][HD]
    threadgroup half  * skv = sq + R * HD;                            // [32][HD]
    threadgroup float * ss  = (threadgroup float *) (skv + C * HD);   // [16][32]
    threadgroup float * sf  = ss + R * C;                             // [16]
    threadgroup int   * sp  = (threadgroup int *) (sf + R);           // [32]

    const int G      = a.n_head / a.n_kv;
    const int t      = (int) tg.x;
    const int kvh    = (int) tg.y;
    const int g0     = (int) tg.z * R;
    const int n_g    = min(R, G - g0);
    const int kv_dim = a.n_kv * HD;

    for (int i = tid; i < R * (HD / 4); i += NSG * 32) {
        const int g = i / (HD / 4);
        float4 v = float4(0.f);
        if (g < n_g) {
            const int head = kvh * G + g0 + g;
            v = ((device const float4 *) (q + (t * a.n_head + head) * HD))[i % (HD / 4)] * a.scale;
        }
        ((threadgroup half4 *) sq)[i] = (half4) v;
    }

    float M[NQ], L[NQ];
    FOR_UNROLL (int j = 0; j < NQ; j++) {
        M[j] = -FLT_MAX / 2;
        L[j] = 0.f;
    }

    const int lr = (lane & 16) / 4 + (lane & 6) / 2;
    const int lc = (lane & 8) / 2 + (lane & 1) * 2;

    simdgroup_float8x8 mo[RT][OD];
    FOR_UNROLL (int rt = 0; rt < RT; rt++) {
        FOR_UNROLL (int k = 0; k < OD; k++) {
            mo[rt][k] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }

    device const int * s_list = sel + t * a.sel_stride;
    const int n_sel = count[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i0 = 0; i0 < n_sel; i0 += C) {
        if (tid < C) {
            sp[tid] = (i0 + tid < n_sel) ? s_list[i0 + tid] : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = tid; idx < C * (HD / 4); idx += NSG * 32) {
            const int c = idx / (HD / 4);
            const int p = sp[c];
            half4 v = half4(0.h);
            if (p >= 0) {
                v = ((device const half4 *) (kc + p * kv_dim + kvh * HD))[idx % (HD / 4)];
            }
            ((threadgroup half4 *) skv)[idx] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            simdgroup_float8x8 ms[RT];
            ms[0] = make_filled_simdgroup_matrix<float, 8>(0.f);
            ms[1] = make_filled_simdgroup_matrix<float, 8>(0.f);
            _Pragma("clang loop unroll_count(4)") for (int d = 0; d < DT; d++) {
                simdgroup_half8x8 mq0, mq1, mk;
                simdgroup_load(mq0, sq + 0 * HD + 8 * d, HD);
                simdgroup_load(mq1, sq + 8 * HD + 8 * d, HD);
                simdgroup_load(mk, skv + 8 * sg * HD + 8 * d, HD, 0, true);
                simdgroup_multiply_accumulate(ms[0], mq0, mk, ms[0]);
                simdgroup_multiply_accumulate(ms[1], mq1, mk, ms[1]);
            }
            simdgroup_store(ms[0], ss + 0 * C + 8 * sg, C);
            simdgroup_store(ms[1], ss + 8 * C + 8 * sg, C);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (int j = 0; j < NQ; j++) {
            const int r = sg * NQ + j;
            const float sc = (i0 + lane < n_sel) ? ss[r * C + lane] : -INFINITY;
            const float m = max(M[j], simd_max(sc));
            const float f = exp(M[j] - m);
            const float pe = exp(sc - m);
            ss[r * C + lane] = pe;
            L[j] = L[j] * f + simd_sum(pe);
            M[j] = m;
            if (lane == 0) {
                sf[r] = f;
            }
        }

        for (int idx = tid; idx < C * (HD / 4); idx += NSG * 32) {
            const int c = idx / (HD / 4);
            const int p = sp[c];
            half4 v = half4(0.h);
            if (p >= 0) {
                v = ((device const half4 *) (vc + p * kv_dim + kvh * HD))[idx % (HD / 4)];
            }
            ((threadgroup half4 *) skv)[idx] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (int rt = 0; rt < RT; rt++) {
            const float f = sf[8 * rt + lr];
            FOR_UNROLL (int k = 0; k < OD; k++) {
                thread auto & e = mo[rt][k].thread_elements();
                e[0] *= f;
                e[1] *= f;
            }
        }
        FOR_UNROLL (int ct = 0; ct < C / 8; ct++) {
            simdgroup_half8x8 mv[OD];
            FOR_UNROLL (int k = 0; k < OD; k++) {
                simdgroup_load(mv[k], skv + 8 * ct * HD + 8 * (sg * OD + k), HD);
            }
            FOR_UNROLL (int rt = 0; rt < RT; rt++) {
                simdgroup_float8x8 mp;
                simdgroup_load(mp, ss + 8 * rt * C + 8 * ct, C);
                FOR_UNROLL (int k = 0; k < OD; k++) {
                    simdgroup_multiply_accumulate(mo[rt][k], mp, mv[k], mo[rt][k]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        FOR_UNROLL (int j = 0; j < NQ; j++) {
            sf[sg * NQ + j] = 1.f / L[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (int rt = 0; rt < RT; rt++) {
        const int g = 8 * rt + lr;
        if (g >= n_g) {
            continue;
        }
        const int head = kvh * G + g0 + g;
        const float inv = sf[g];
        device const float * gate = qg + (t * a.n_head + head) * 2 * HD + HD;
        device float * o = out + (t * a.n_head + head) * HD;
        FOR_UNROLL (int k = 0; k < OD; k++) {
            thread auto & e = mo[rt][k].thread_elements();
            const int i = 8 * (sg * OD + k) + lc;
            o[i]     = e[0] * inv * sigmoid(gate[i]);
            o[i + 1] = e[1] * inv * sigmoid(gate[i + 1]);
        }
    }
}

#define ATTN_SEL_FLASH(name, hd) \
template [[host_name(name)]] kernel void attn_sel_flash<hd>( \
    constant SelArgs &, device const float *, device const half *, device const half *, \
    device const int *, device const int *, device const float *, device float *, \
    threadgroup half *, uint3, ushort, ushort, ushort);
ATTN_SEL_FLASH("attn_sel_flash_128", 128)
ATTN_SEL_FLASH("attn_sel_flash_256", 256)

// rms_norm gated by sigmoid(gate) (the delta net output of qwen4exp), not
// silu: `rows` rows of `n`, in place or not
kernel void rms_norm_sig(
        constant NormArgs & a [[buffer(0)]],
        device const float * x [[buffer(1)]],
        device const float * w [[buffer(2)]],
        device       float * out [[buffer(3)]],
        device const float * gate [[buffer(4)]],
        uint   row  [[threadgroup_position_in_grid]],
        ushort tid  [[thread_position_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[32];
    device const float * xr = x + row*a.n;
    float ss = 0.f;
    for (int i = tid; i < a.n; i += ntg) {
        ss += xr[i]*xr[i];
    }
    ss = simd_sum(ss);
    if (ntg > 32) {
        if (lane == 0) {
            partial[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = lane < (ntg + 31)/32 ? partial[lane] : 0.f;
        ss = simd_sum(ss);
    }
    const float scale = rsqrt(ss/a.n + a.eps);
    device float * o = out + row*a.ostride;
    for (int i = tid; i < a.n; i += ntg) {
        o[i] = xr[i]*scale*w[i]*sigmoid(gate[row*a.n + i]);
    }
}

kernel void fill_zero(
        constant EltArgs & a [[buffer(0)]],
        device float * x [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
    if ((int) i < a.n) {
        x[i] = 0.f;
    }
}

// The mixer of the streams of a few tokens in two kernels (decode steps):
// `hc_down` norms each stream (scale `rsqrt(mean x^2 + eps)`, the norm's
// weights) on the fly and takes its products with the rows of `down`
// (`rank` rows) then of `inject` (`hc` rows, if any), a threadgroup a row,
// that of the first row writing the streams' scales to `sc`;
// `hc_up_mix` takes the products of `up` with `silu(lo/hc)`, `NJ` columns a
// simdgroup, and mixes the normed streams by the sigmoid of those gates.
// Rows of `down` / `inject` of `k = hc*e` bf16, of `up` of `rank` bf16.
struct HcFuseArgs {
    int e;
    int hc;
    int rank;
    int n_inject;  // rows of inject: hc, or 0 for the head mixer
    int has_prev;  // 1 if folding previous block's hc_combine(prev_y, prev_inj) into res
    int n_rows;    // tokens in this fused batch (1..=4)
    float eps;
    float inv;
};

constant constexpr short HC_MAX = 8;
constant constexpr short HC_NSG = 4;

kernel void hc_down(
        constant HcFuseArgs & a [[buffer(0)]],
        device const float  * res      [[buffer(1)]],
        device const float  * nw       [[buffer(2)]],
        device const ushort * down     [[buffer(3)]],
        device const ushort * inject   [[buffer(4)]],
        device       float  * lo       [[buffer(5)]],
        device       float  * inj      [[buffer(6)]],
        device       float  * sc       [[buffer(7)]],
        device const float  * prev_y   [[buffer(8)]],
        device const float  * prev_inj [[buffer(9)]],
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    // a row a threadgroup: per stream, the products with the unscaled
    // normed stream and the sum of squares, scaled at the end
    threadgroup float part[HC_NSG][2*HC_MAX];
    const int t = tg.y, r = tg.x;
    const int k = a.hc*a.e;
    device const float4 * x = (device const float4 *) (res + t*k);
    device const float4 * py = (device const float4 *) (prev_y + t*a.e);
    device const float4 * nw4 = (device const float4 *) nw;
    device const ushort4 * w = (device const ushort4 *) (r < a.rank
        ? down + (ulong) r*k
        : inject + (ulong) (r - a.rank)*k);
    for (int s = 0; s < a.hc; s++) {
        const float pw = a.has_prev ? 2.f*sigmoid(prev_inj[t*a.hc + s]*a.inv) : 0.f;
        float p = 0.f, ss = 0.f;
        for (int i = s*a.e/4 + tid; i < (s + 1)*a.e/4; i += 32*HC_NSG) {
            float4 v = x[i];
            if (a.has_prev) {
                v += py[i - s*a.e/4]*pw;
            }
            const ushort4 u = w[i];
            const float4 wv = float4(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
            p += dot(wv, v*nw4[i]);
            ss += dot(v, v);
        }
        p = simd_sum(p);
        ss = simd_sum(ss);
        if (lane == 0) {
            part[sg][2*s] = p;
            part[sg][2*s + 1] = ss;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float acc = 0.f;
        for (int s = 0; s < a.hc; s++) {
            float p = 0.f, ss = 0.f;
            for (short g = 0; g < HC_NSG; g++) {
                p += part[g][2*s];
                ss += part[g][2*s + 1];
            }
            const float scale = rsqrt(ss/a.e + a.eps);
            acc += p*scale;
            if (r == 0) {
                sc[t*a.hc + s] = scale;
            }
        }
        if (r < a.rank) {
            lo[t*a.rank + r] = acc;
        } else {
            inj[t*a.n_inject + r - a.rank] = acc;
        }
    }
}

// Fused residual combine (optional) + per-stream RMS norm into `xn`.
// Grid: [rows * hc, 1, 1], threads: [256, 1, 1].
kernel void hc_norm_combine(
        constant HcFuseArgs & a [[buffer(0)]],
        device       float  * res      [[buffer(1)]],
        device const float  * nw       [[buffer(2)]],
        device       float  * xn       [[buffer(3)]],
        device const float  * prev_y   [[buffer(4)]],
        device const float  * prev_inj [[buffer(5)]],
        uint   row  [[threadgroup_position_in_grid]],
        ushort tid  [[thread_position_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[32];
    const int s = row % a.hc;
    const int t = row / a.hc;
    device float * xr = res + row*a.e;
    device const float * wr = nw + s*a.e;
    device const float * py = prev_y + t*a.e;
    const float pw = a.has_prev ? 2.f*sigmoid(prev_inj[t*a.hc + s]*a.inv) : 0.f;
    float ss = 0.f;
    for (int i = tid; i < a.e/4; i += ntg) {
        float4 v = ((device float4 *) xr)[i];
        if (a.has_prev) {
            v += ((device const float4 *) py)[i]*pw;
            ((device float4 *) xr)[i] = v;
        }
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (ntg > 32) {
        if (lane == 0) {
            partial[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = lane < (ntg + 31)/32 ? partial[lane] : 0.f;
        ss = simd_sum(ss);
    }
    const float scale = rsqrt(ss/a.e + a.eps);
    device float4 * o4 = (device float4 *) (xn + row*a.e);
    device const float4 * xr4 = (device const float4 *) xr;
    device const float4 * wr4 = (device const float4 *) wr;
    for (int i = tid; i < a.e/4; i += ntg) {
        o4[i] = xr4[i]*scale*wr4[i];
    }
}

// Split-K (KS=4) Q8_0 hc_down + inject reading pre-normed `xn` (L2 hot).
// Templated on compile-time `N` (1..=4) so accumulators stay in registers.
template <short N>
kernel void hc_down_q8_0_t(
        constant HcFuseArgs     & a [[buffer(0)]],
        device const float      * xn       [[buffer(1)]],
        device const block_q8_0 * down     [[buffer(2)]],
        device const block_q8_0 * inject   [[buffer(3)]],
        device       float      * lo       [[buffer(4)]],
        device       float      * inj      [[buffer(5)]],
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr short DR = 2;
    constexpr short KS = 4;
    threadgroup float part[KS][DR][N];
    const int r0 = tg.x*DR;
    const int tot_r = a.rank + a.n_inject;
    if (r0 >= tot_r) {
        return;
    }
    const int k = a.hc*a.e;
    const int nb_k = k/32;
    device const block_q8_0 * ws[DR];
    FOR_UNROLL (short j = 0; j < DR; ++j) {
        const int r = min(r0 + j, tot_r - 1);
        ws[j] = r < a.rank
            ? down + (ulong) r*nb_k
            : inject + (ulong) (r - a.rank)*nb_k;
    }
    const int ib0 = sg*8 + lane/4;
    const int il  = (lane%4)*8;
    float p[DR][N];
    FOR_UNROLL (short j = 0; j < DR; ++j) {
        FOR_UNROLL (short t = 0; t < N; ++t) {
            p[j][t] = 0.f;
        }
    }
    for (int b = ib0; b < nb_k; b += KS*8) {
        const int elem = b*32 + il;
        float4 x0[N], x1[N];
        FOR_UNROLL (short t = 0; t < N; ++t) {
            device const float * xt = xn + t*k + elem;
            x0[t] = *(device const float4 *) (xt + 0);
            x1[t] = *(device const float4 *) (xt + 4);
        }
        FOR_UNROLL (short j = 0; j < DR; ++j) {
            device const block_q8_0 * blk = ws[j] + b;
            device const int8_t * qs = blk->qs + il;
            const char2 c0 = *(device const char2 *) (qs + 0);
            const char2 c1 = *(device const char2 *) (qs + 2);
            const char2 c2 = *(device const char2 *) (qs + 4);
            const char2 c3 = *(device const char2 *) (qs + 6);
            const float d = (float) blk->d;
            FOR_UNROLL (short t = 0; t < N; ++t) {
                const float sq = (float(c0.x)*x0[t].x + float(c0.y)*x0[t].y)
                               + (float(c1.x)*x0[t].z + float(c1.y)*x0[t].w)
                               + (float(c2.x)*x1[t].x + float(c2.y)*x1[t].y)
                               + (float(c3.x)*x1[t].z + float(c3.y)*x1[t].w);
                p[j][t] += sq*d;
            }
        }
    }
    FOR_UNROLL (short j = 0; j < DR; ++j) {
        FOR_UNROLL (short t = 0; t < N; ++t) {
            const float v = simd_sum(p[j][t]);
            if (lane == 0) {
                part[sg][j][t] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        FOR_UNROLL (short j = 0; j < DR; ++j) {
            const int r = r0 + j;
            FOR_UNROLL (short t = 0; t < N; ++t) {
                const float acc = part[0][j][t] + part[1][j][t] + part[2][j][t] + part[3][j][t];
                if (r < a.rank) {
                    lo[t*a.rank + r] = acc;
                } else if (r < tot_r) {
                    inj[t*a.n_inject + r - a.rank] = acc;
                }
            }
        }
    }
}

typedef void (hc_down_q8_0_fn)(constant HcFuseArgs &, device const float *, device const block_q8_0 *, device const block_q8_0 *, device float *, device float *, uint2, ushort, ushort);
template [[host_name("hc_down_q8_0")]]   kernel hc_down_q8_0_fn hc_down_q8_0_t<1>;
template [[host_name("hc_down_q8_0_2")]] kernel hc_down_q8_0_fn hc_down_q8_0_t<2>;
template [[host_name("hc_down_q8_0_3")]] kernel hc_down_q8_0_fn hc_down_q8_0_t<3>;
template [[host_name("hc_down_q8_0_4")]] kernel hc_down_q8_0_fn hc_down_q8_0_t<4>;

constant constexpr short HC_NJ = 2;
constant constexpr short HC_RANK_MAX = 1024;

kernel void hc_up_mix(
        constant HcFuseArgs & a [[buffer(0)]],
        device       float  * res      [[buffer(1)]],
        device const float  * nw       [[buffer(2)]],
        device const ushort * up       [[buffer(3)]],
        device const float  * lo       [[buffer(4)]],
        device const float  * sc       [[buffer(5)]],
        device       float  * out      [[buffer(6)]],
        device const float  * prev_y   [[buffer(7)]],
        device const float  * prev_inj [[buffer(8)]],
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float act[HC_RANK_MAX];
    const int t = tg.y;
    for (int i = tid; i < a.rank; i += 32*HC_NSG) {
        act[i] = silu(lo[t*a.rank + i]*a.inv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float * x = res + t*a.hc*a.e;
    for (short jj = 0; jj < HC_NJ; jj++) {
        const int j = (tg.x*HC_NSG + sg)*HC_NJ + jj;
        if (j >= a.e) {
            return;
        }
        float mix = 0.f;
        for (int s = 0; s < a.hc; s++) {
            device const ushort2 * w = (device const ushort2 *) (up + (ulong) (s*a.e + j)*a.rank);
            float g = 0.f;
            for (int i = lane; i < a.rank/2; i += 32) {
                const ushort2 u = w[i];
                g += bf16_to_f32(u.x)*act[2*i] + bf16_to_f32(u.y)*act[2*i + 1];
            }
            g = simd_sum(g);
            if (lane == 0) {
                const int at = s*a.e + j;
                float xv = x[at];
                if (a.has_prev) {
                    xv += prev_y[t*a.e + j]*(2.f*sigmoid(prev_inj[t*a.hc + s]*a.inv));
                    x[at] = xv;
                }
                mix += xv*sc[t*a.hc + s]*nw[at]*sigmoid(g);
            }
        }
        if (lane == 0) {
            out[t*a.e + j] = mix*a.inv;
        }
    }
}

template <short N>
kernel void hc_up_mix_q8_0_t(
        constant HcFuseArgs     & a [[buffer(0)]],
        device const float      * xn  [[buffer(1)]],
        device const block_q8_0 * up  [[buffer(2)]],
        device const float      * lo  [[buffer(3)]],
        device       float      * out [[buffer(4)]],
        threadgroup  float      * act [[threadgroup(0)]],
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    const int tot_act = N*a.rank;
    for (int i = tid; i < tot_act; i += 32*HC_NSG) {
        act[i] = silu(lo[i]*a.inv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int k = a.hc*a.e;
    const int nb = a.rank/32;
    const int ib0 = lane/4;
    const int il  = (lane%4)*8;
    for (short jj = 0; jj < HC_NJ; jj++) {
        const int j = (tg.x*HC_NSG + sg)*HC_NJ + jj;
        if (j >= a.e) {
            return;
        }
        float mix[N];
        FOR_UNROLL (short t = 0; t < N; ++t) {
            mix[t] = 0.f;
        }
        for (int s = 0; s < a.hc; s++) {
            device const block_q8_0 * w = up + (ulong) (s*a.e + j)*nb;
            float g[N];
            FOR_UNROLL (short t = 0; t < N; ++t) {
                g[t] = 0.f;
            }
            for (int b = ib0; b < nb; b += 8) {
                device const block_q8_0 * blk = w + b;
                device const int8_t * qs = blk->qs + il;
                const char2 c0 = *(device const char2 *) (qs + 0);
                const char2 c1 = *(device const char2 *) (qs + 2);
                const char2 c2 = *(device const char2 *) (qs + 4);
                const char2 c3 = *(device const char2 *) (qs + 6);
                const float d = (float) blk->d;
                FOR_UNROLL (short t = 0; t < N; ++t) {
                    threadgroup const float * ap = act + t*a.rank + b*32 + il;
                    const float sq = (float(c0.x)*ap[0] + float(c0.y)*ap[1])
                                   + (float(c1.x)*ap[2] + float(c1.y)*ap[3])
                                   + (float(c2.x)*ap[4] + float(c2.y)*ap[5])
                                   + (float(c3.x)*ap[6] + float(c3.y)*ap[7]);
                    g[t] += sq*d;
                }
            }
            FOR_UNROLL (short t = 0; t < N; ++t) {
                const float gt = simd_sum(g[t]);
                if (lane == 0) {
                    mix[t] += xn[t*k + s*a.e + j]*sigmoid(gt);
                }
            }
        }
        if (lane == 0) {
            FOR_UNROLL (short t = 0; t < N; ++t) {
                out[t*a.e + j] = mix[t]*a.inv;
            }
        }
    }
}

typedef void (hc_up_mix_q8_0_fn)(constant HcFuseArgs &, device const float *, device const block_q8_0 *, device const float *, device float *, threadgroup float *, uint2, ushort, ushort, ushort);
template [[host_name("hc_up_mix_q8_0")]]   kernel hc_up_mix_q8_0_fn hc_up_mix_q8_0_t<1>;
template [[host_name("hc_up_mix_q8_0_2")]] kernel hc_up_mix_q8_0_fn hc_up_mix_q8_0_t<2>;
template [[host_name("hc_up_mix_q8_0_3")]] kernel hc_up_mix_q8_0_fn hc_up_mix_q8_0_t<3>;
template [[host_name("hc_up_mix_q8_0_4")]] kernel hc_up_mix_q8_0_fn hc_up_mix_q8_0_t<4>;

// Split-K attention over each token's selected positions (`sel`, `count`
// per token), for passes of a few tokens: `attn_split` with the range
// `[split*chunk, +chunk)` of the token's list in place of its positions, so
// the G query heads of a kv head read each K / V row once. Ranges past the
// list hold no position (M -inf, L 0); attn_reduce merges them.
struct SelSplitArgs {
    int n_head;
    int n_kv;
    float scale;
    int splits;
    int chunk;
    int sel_stride;
};

template <int HD, int G, int HPS, int NSG>
kernel void attn_sel_split(
        constant SelSplitArgs & a [[buffer(0)]],
        device const float * q       [[buffer(1)]],
        device const half  * k_cache [[buffer(2)]],
        device const half  * v_cache [[buffer(3)]],
        device       float * part_o  [[buffer(4)]],
        device       float * part_ml [[buffer(5)]],
        device const int   * sel     [[buffer(6)]],
        device const int   * count   [[buffer(7)]],
        threadgroup  float * shm     [[threadgroup(0)]],
        uint3  tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr int E  = HD/32;
    constexpr int HG = G/HPS;
    constexpr int PS = NSG/HG;
    static_assert(G % HPS == 0 && NSG % HG == 0, "attn_sel_split geometry");
    const int hg = sg % HG;
    const int ps = sg / HG;
    const int kvh   = tg.x;
    const int split = tg.y;
    const int t     = tg.z;
    const int kv_dim = a.n_kv*HD;
    const int p0 = split*a.chunk;
    const int p1 = min(p0 + a.chunk, count[t]);
    device const int * list = sel + t*a.sel_stride;

    float qv[HPS][E];
    float acc[HPS][E];
    float m[HPS];
    float l[HPS];
    for (int h = 0; h < HPS; h++) {
        const int head = kvh*G + hg*HPS + h;
        device const float4 * qh = (device const float4 *) (q + (t*a.n_head + head)*HD + lane*E);
        for (int j = 0; j < E/4; j++) {
            const float4 v = qh[j] * a.scale;
            for (int i = 0; i < 4; i++) {
                qv[h][4*j + i]  = v[i];
                acc[h][4*j + i] = 0.f;
            }
        }
        m[h] = -INFINITY;
        l[h] = 0.f;
    }

    for (int i = p0 + ps; i < p1; i += PS) {
        const int p = list[i];
        device const half4 * kp = (device const half4 *) (k_cache + p*kv_dim + kvh*HD + lane*E);
        device const half4 * vp = (device const half4 *) (v_cache + p*kv_dim + kvh*HD + lane*E);
        float kf[E];
        float vf[E];
        for (int j = 0; j < E/4; j++) {
            const float4 kj = (float4) kp[j];
            const float4 vj = (float4) vp[j];
            for (int i2 = 0; i2 < 4; i2++) {
                kf[4*j + i2] = kj[i2];
                vf[4*j + i2] = vj[i2];
            }
        }
        for (int h = 0; h < HPS; h++) {
            float s = 0.f;
            for (int j = 0; j < E; j++) {
                s += qv[h][j] * kf[j];
            }
            s = simd_sum(s);
            const float m_new = max(m[h], s);
            const float c  = exp(m[h] - m_new);
            const float pe = exp(s - m_new);
            l[h] = l[h]*c + pe;
            for (int j = 0; j < E; j++) {
                acc[h][j] = acc[h][j]*c + pe*vf[j];
            }
            m[h] = m_new;
        }
    }

    threadgroup float * sm = shm;
    threadgroup float * sl = sm + PS*G;
    threadgroup float * so = sl + PS*G;
    if (lane == 0) {
        for (int h = 0; h < HPS; h++) {
            sm[ps*G + hg*HPS + h] = m[h];
            sl[ps*G + hg*HPS + h] = l[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float f[HPS];
    for (int h = 0; h < HPS; h++) {
        float M = -INFINITY;
        for (int r = 0; r < PS; r++) {
            M = max(M, sm[r*G + hg*HPS + h]);
        }
        f[h] = m[h] == -INFINITY ? 0.f : exp(m[h] - M);
    }
    for (int r = 0; r < PS; r++) {
        if (ps == r) {
            for (int h = 0; h < HPS; h++) {
                for (int j = 0; j < E; j++) {
                    threadgroup float * o = so + (hg*HPS + h)*HD + lane*E + j;
                    *o = (r == 0 ? 0.f : *o) + f[h]*acc[h][j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int part = (t*a.n_head + kvh*G)*a.splits + split;
    for (int i = tid; i < G*HD; i += NSG*32) {
        const int g = i / HD;
        part_o[(part + g*a.splits)*HD + i % HD] = so[i];
    }
    if (tid < G) {
        const int g = tid;
        float M = -INFINITY;
        for (int r = 0; r < PS; r++) {
            M = max(M, sm[r*G + g]);
        }
        float L = 0.f;
        for (int r = 0; r < PS; r++) {
            L += sm[r*G + g] == -INFINITY ? 0.f : sl[r*G + g]*exp(sm[r*G + g] - M);
        }
        part_ml[2*(part + g*a.splits)]     = M;
        part_ml[2*(part + g*a.splits) + 1] = L;
    }
}

#define ATTN_SEL_SPLIT(hd, g, hps, nsg) \
template [[host_name("attn_sel_split_" #hd "_" #g)]] kernel void attn_sel_split<hd, g, hps, nsg>( \
    constant SelSplitArgs &, device const float *, device const half *, device const half *, \
    device float *, device float *, device const int *, device const int *, threadgroup float *, \
    uint3, ushort, ushort, ushort);
ATTN_SEL_SPLIT(128, 1, 1, 2) ATTN_SEL_SPLIT(128, 2, 2, 2) ATTN_SEL_SPLIT(128, 4, 2, 2) ATTN_SEL_SPLIT(128, 6, 2, 3) ATTN_SEL_SPLIT(128, 8, 2, 4)
ATTN_SEL_SPLIT(256, 1, 1, 2) ATTN_SEL_SPLIT(256, 2, 2, 2) ATTN_SEL_SPLIT(256, 4, 2, 2) ATTN_SEL_SPLIT(256, 6, 2, 3) ATTN_SEL_SPLIT(256, 8, 2, 4)
ATTN_SEL_SPLIT(128, 12, 2, 6) ATTN_SEL_SPLIT(256, 12, 2, 6)

// ---------------------------------------------------------------------------
// qwen4exp MTP input: [enorm(emb) || hnorm(streams)_s] per stream

struct Q4MtpInputArgs {
    int e;
    int hc;
    int has_prev;
    float eps;
};

kernel void q4_mtp_input(
        constant Q4MtpInputArgs & a [[buffer(0)]],
        device const float * embs  [[buffer(1)]],
        device const float * enorm [[buffer(2)]],
        device const float * prev  [[buffer(3)]],
        device const float * rest  [[buffer(4)]],
        device const float * hnorm [[buffer(5)]],
        device       float * out   [[buffer(6)]],
        uint   row  [[threadgroup_position_in_grid]],
        ushort tid  [[thread_position_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 partial[32];
    const int t = (int) row;
    const int e = a.e, hc = a.hc, hcd = hc * e;
    device const float * er = embs + t * e;
    device const float * hr = (a.has_prev && t == 0) ? prev : rest + (t - a.has_prev) * hcd;
    float ss_e = 0.f;
    for (int i = tid; i < e; i += ntg) {
        ss_e += er[i] * er[i];
    }
    float ss_h = 0.f;
    for (int j = tid; j < hcd; j += ntg) {
        ss_h += hr[j] * hr[j];
    }
    float2 ss = float2(simd_sum(ss_e), simd_sum(ss_h));
    if (ntg > 32) {
        if (lane == 0) {
            partial[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = lane < (ntg + 31) / 32 ? partial[lane] : float2(0.f);
        ss = float2(simd_sum(ss.x), simd_sum(ss.y));
    }
    const float se = rsqrt(ss.x / e + a.eps);
    const float sh = rsqrt(ss.y / hcd + a.eps);
    device float * o = out + t * hc * 2 * e;
    for (int i = tid; i < e; i += ntg) {
        const float ev = er[i] * se * enorm[i];
        for (int s = 0; s < hc; s++) {
            o[s * 2 * e + i] = ev;
        }
    }
    for (int j = tid; j < hcd; j += ntg) {
        const int s = j / e, i = j % e;
        o[s * 2 * e + e + i] = hr[j] * sh * hnorm[j];
    }
}
