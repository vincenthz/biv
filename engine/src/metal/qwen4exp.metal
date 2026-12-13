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
    float eps;
    float inv;
};

constant constexpr short HC_MAX = 8;
constant constexpr short HC_NSG = 4;

kernel void hc_down(
        constant HcFuseArgs & a [[buffer(0)]],
        device const float  * res    [[buffer(1)]],
        device const float  * nw     [[buffer(2)]],
        device const ushort * down   [[buffer(3)]],
        device const ushort * inject [[buffer(4)]],
        device       float  * lo     [[buffer(5)]],
        device       float  * inj    [[buffer(6)]],
        device       float  * sc     [[buffer(7)]],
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
    device const float4 * nw4 = (device const float4 *) nw;
    device const ushort4 * w = (device const ushort4 *) (r < a.rank
        ? down + (ulong) r*k
        : inject + (ulong) (r - a.rank)*k);
    for (int s = 0; s < a.hc; s++) {
        float p = 0.f, ss = 0.f;
        for (int i = s*a.e/4 + tid; i < (s + 1)*a.e/4; i += 32*HC_NSG) {
            const float4 v = x[i];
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

constant constexpr short HC_NJ = 2;
constant constexpr short HC_RANK_MAX = 1024;

kernel void hc_up_mix(
        constant HcFuseArgs & a [[buffer(0)]],
        device const float  * res [[buffer(1)]],
        device const float  * nw  [[buffer(2)]],
        device const ushort * up  [[buffer(3)]],
        device const float  * lo  [[buffer(4)]],
        device const float  * sc  [[buffer(5)]],
        device       float  * out [[buffer(6)]],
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
    device const float * x = res + t*a.hc*a.e;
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
            const int at = s*a.e + j;
            mix += x[at]*sc[t*a.hc + s]*nw[at]*sigmoid(g);
        }
        if (lane == 0) {
            out[t*a.e + j] = mix*a.inv;
        }
    }
}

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
