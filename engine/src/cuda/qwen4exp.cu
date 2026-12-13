// ---------------------------------------------------------------------------
// qwen4exp (Qwen3.8 Flash Next, Qwen4-35B-A3B): hyper-connections, n-gram
// embeddings (PLE), sparse attention (QSA), and MTP input. Included by
// kernels.cu.

struct HcArgs {
    u64 a;
    u64 b;
    u64 c;
    int e;
    int hc;
    int rows;
    float eps;
    float inv;
    int pad;
};

// RMSNorm of every stream (`rows * hc` rows of `e`), each with its stream's
// weights `w[(row % hc) * e ..]`
extern "C" __global__ void hc_norm(const HcArgs p) {
    const int row = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const float *x = (const float *) p.a + (size_t) row * p.e;
    const float *w = (const float *) p.b + (size_t) (row % p.hc) * p.e;
    float *out = (float *) p.c + (size_t) row * p.e;
    float ss = 0.f;
    for (int i = tid; i < p.e; i += nt) ss += x[i] * x[i];
    ss = block_sum(ss);
    const float scale = 1.f / sqrtf(ss / (float) p.e + p.eps);
    for (int i = tid; i < p.e; i += nt) out[i] = x[i] * (scale * w[i]);
}

// silu(x / hc) in place: `rows` rows of `e` (hc_rank)
extern "C" __global__ void hc_silu(const HcArgs p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.rows * p.e) {
        float *x = (float *) p.a;
        x[i] = silu(x[i] * p.inv);
    }
}

// block input: mean of normed streams `xn` gated by sigmoid(gate)
extern "C" __global__ void hc_mix(const HcArgs p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= p.e) return;
    const float *xn = (const float *) p.a;
    const float *gate = (const float *) p.b;
    float *out = (float *) p.c;
    float acc = 0.f;
    for (int s = 0; s < p.hc; s++) {
        const size_t at = ((size_t) t * p.hc + s) * p.e + i;
        acc += xn[at] * sigmoid(gate[at]);
    }
    out[(size_t) t * p.e + i] = acc * p.inv;
}

// add block output `y` (`rows` rows of `e`) to each stream of `res` with
// weight `2 * sigmoid(inject / hc)`
extern "C" __global__ void hc_combine(const HcArgs p) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    const int hcd = p.hc * p.e;
    if (j >= hcd) return;
    float *res = (float *) p.a;
    const float *y = (const float *) p.b;
    const float *inject = (const float *) p.c;
    const int s = j / p.e, i = j % p.e;
    const float w = 2.f * sigmoid(inject[(size_t) t * p.hc + s] * p.inv);
    res[(size_t) t * hcd + j] += y[(size_t) t * p.e + i] * w;
}

// ---------------------------------------------------------------------------
// n-gram embeddings (PLE)

struct PleGateArgs {
    u64 key;
    u64 value;
    u64 res;
    u64 nkey;
    u64 nquery;
    u64 nconv;
    u64 gated;
    u64 normed;
    int e;
    int hc;
    float eps;
    float inv_sqrt;
};

extern "C" __global__ void ple_gate(const PleGateArgs a) {
    const int row = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int s = row % a.hc, t = row / a.hc;
    const float *k = (const float *) a.key + (size_t) row * a.e;
    const float *q = (const float *) a.res + (size_t) row * a.e;
    const float *wk = (const float *) a.nkey + (size_t) s * a.e;
    const float *wq = (const float *) a.nquery + (size_t) s * a.e;
    float sk = 0.f, sq = 0.f, dot = 0.f;
    for (int i = tid; i < a.e; i += nt) {
        const float ki = k[i], qi = q[i];
        sk += ki * ki;
        sq += qi * qi;
        dot += ki * wk[i] * qi * wq[i];
    }
    sk = block_sum(sk);
    sq = block_sum(sq);
    dot = block_sum(dot);
    const float rk = 1.f / sqrtf(sk / (float) a.e + a.eps);
    const float rq = 1.f / sqrtf(sq / (float) a.e + a.eps);
    const float sc = dot * rk * rq * a.inv_sqrt;
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float gate = sigmoid(sc > 0.f ? mag : (sc < 0.f ? -mag : 0.f));

    const float *v = (const float *) a.value + (size_t) t * a.e;
    float *g = (float *) a.gated + (size_t) row * a.e;
    float ss = 0.f;
    for (int i = tid; i < a.e; i += nt) {
        const float x = v[i] * gate;
        g[i] = x;
        ss += x * x;
    }
    ss = block_sum(ss);
    const float r = 1.f / sqrtf(ss / (float) a.e + a.eps);
    const float *wc = (const float *) a.nconv + (size_t) s * a.e;
    float *nr = (float *) a.normed + (size_t) row * a.e;
    for (int i = tid; i < a.e; i += nt) {
        nr[i] = g[i] * (r * wc[i]);
    }
}

struct PleConvArgs {
    u64 normed;
    u64 gated;
    u64 w;
    u64 state;
    u64 res;
    u64 params; // PassParams
    int channels;
    int n;
    int taps;
    int dil;
    int hist;
    int slots;
    int save;
    int pad;
};

#define Q4_MAX_HIST 16

extern "C" __global__ void ple_conv(const PleConvArgs a) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= a.channels) return;
    const int slot = ((const PassParams *) a.params)->slot;
    const float *normed = (const float *) a.normed;
    const float *gated = (const float *) a.gated;
    const float *w = (const float *) a.w + (size_t) ch * a.taps;
    float *state = (float *) a.state;
    float *res = (float *) a.res;

    float h[Q4_MAX_HIST];
    const size_t slot_stride = (size_t) a.hist * a.channels;
    const size_t base = (size_t) slot * slot_stride;
    for (int i = 0; i < a.hist; i++) {
        h[i] = state[base + (size_t) i * a.channels + ch];
    }
    for (int t = 0; t < a.n; t++) {
        const float cur = normed[(size_t) t * a.channels + ch];
        float acc = w[a.taps - 1] * cur;
        for (int k = 0; k < a.taps - 1; k++) {
            const int back = (a.taps - 1 - k) * a.dil;
            acc += w[k] * h[a.hist - back];
        }
        res[(size_t) t * a.channels + ch] += gated[(size_t) t * a.channels + ch] + silu(acc);
        for (int i = 0; i < a.hist - 1; i++) h[i] = h[i + 1];
        h[a.hist - 1] = cur;
        if (a.save) {
            const int dst = (slot + 1 + t) % a.slots;
            for (int i = 0; i < a.hist; i++) {
                state[(size_t) dst * slot_stride + (size_t) i * a.channels + ch] = h[i];
            }
        }
    }
    if (!a.save) {
        for (int i = 0; i < a.hist; i++) {
            state[base + (size_t) i * a.channels + ch] = h[i];
        }
    }
}

// ---------------------------------------------------------------------------
// QSA (sparse attention indexer)

struct QsaArgs {
    u64 ik;
    u64 idx;
    u64 k_norm;
    u64 inv_freq;
    u64 pooled;
    u64 iq;
    u64 q_norm;
    u64 score;
    u64 sel;
    u64 count;
    u64 params; // PassParams
    int d;
    int heads;
    int kpool;
    int n_rot;
    int pos0; // used when params == 0
    int n;
    int n_top;
    float eps;
    float scale;
    int score_stride;
    int sel_stride;
    int pad;
};

// Copy pass's raw indexer keys `ik[0..n]` to `idx[pos0..pos0+n]`
extern "C" __global__ void qsa_k_store(const QsaArgs a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n * a.d) return;
    const int pos0 = a.params ? ((const PassParams *) a.params)->pos0 : a.pos0;
    ((float *) a.idx)[(size_t) pos0 * a.d + i] = ((const float *) a.ik)[i];
}

// Pool blocks completed by positions `pos0 .. pos0 + n`: one warp per block
extern "C" __global__ void qsa_pool(const QsaArgs a) {
    constexpr int MAXE = 8; // d up to 256
    const int pos0 = a.params ? ((const PassParams *) a.params)->pos0 : a.pos0;
    const int pool0 = pos0 / a.kpool;
    const int pools = (pos0 + a.n) / a.kpool - pool0;
    if ((int) blockIdx.x >= pools) return;
    const int j = pool0 + (int) blockIdx.x;
    const int lane = threadIdx.x;
    const int E = a.d / 32;
    const float *idx = (const float *) a.idx;
    const float *k_norm = (const float *) a.k_norm;
    const float *inv_freq = (const float *) a.inv_freq;
    float vals[MAXE];
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < MAXE; e++) {
        if (e < E) {
            float m = 0.f;
            for (int p = j * a.kpool; p < (j + 1) * a.kpool; p++) {
                m += idx[(size_t) p * a.d + lane + 32 * e];
            }
            vals[e] = m / (float) a.kpool;
            ss += vals[e] * vals[e];
        }
    }
    ss = warp_sum(ss);
    const float sc = 1.f / sqrtf(ss / (float) a.d + a.eps);
#pragma unroll
    for (int e = 0; e < MAXE; e++) {
        if (e < E) vals[e] *= sc * k_norm[lane + 32 * e];
    }
    const int m = a.n_rot / 64;
    const int pos = j * a.kpool;
#pragma unroll
    for (int e = 0; e < MAXE / 2; e++) {
        if (e < m) {
            float s, c;
            sincosf((float) pos * inv_freq[lane + 32 * e], &s, &c);
            const float x0 = vals[e], x1 = vals[e + m];
            vals[e] = x0 * c - x1 * s;
            vals[e + m] = x0 * s + x1 * c;
        }
    }
    float *pooled = (float *) a.pooled;
#pragma unroll
    for (int e = 0; e < MAXE; e++) {
        if (e < E) pooled[(size_t) j * a.d + lane + 32 * e] = vals[e];
    }
}

// Indexer query heads normed and rotated in place: one warp per (head, token)
extern "C" __global__ void qsa_query(const QsaArgs a) {
    constexpr int MAXE = 8;
    const int head = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const int E = a.d / 32;
    const int pos0 = a.params ? ((const PassParams *) a.params)->pos0 : a.pos0;
    float *r = (float *) a.iq + ((size_t) t * a.heads + head) * a.d;
    const float *q_norm = (const float *) a.q_norm;
    const float *inv_freq = (const float *) a.inv_freq;
    float vals[MAXE];
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < MAXE; e++) {
        if (e < E) {
            vals[e] = r[lane + 32 * e];
            ss += vals[e] * vals[e];
        }
    }
    ss = warp_sum(ss);
    const float sc = 1.f / sqrtf(ss / (float) a.d + a.eps);
#pragma unroll
    for (int e = 0; e < MAXE; e++) {
        if (e < E) vals[e] *= sc * q_norm[lane + 32 * e];
    }
    const int m = a.n_rot / 64;
    const int pos = pos0 + t;
#pragma unroll
    for (int e = 0; e < MAXE / 2; e++) {
        if (e < m) {
            float s, c;
            sincosf((float) pos * inv_freq[lane + 32 * e], &s, &c);
            const float x0 = vals[e], x1 = vals[e + m];
            vals[e] = x0 * c - x1 * s;
            vals[e + m] = x0 * s + x1 * c;
        }
    }
#pragma unroll
    for (int e = 0; e < MAXE; e++) {
        if (e < E) r[lane + 32 * e] = vals[e];
    }
}

// Score of block `j` for token `t`: 8 warps per block, 1 warp per block `j`
extern "C" __global__ void qsa_score(const QsaArgs a) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int t = blockIdx.y;
    const int j = blockIdx.x * nw + w;
    const int pos0 = a.params ? ((const PassParams *) a.params)->pos0 : a.pos0;
    const int visible = (pos0 + t + 1) / a.kpool;
    if (j >= visible) return;
    const float *k = (const float *) a.pooled + (size_t) j * a.d;
    const float *q = (const float *) a.iq + (size_t) t * a.heads * a.d;
    float total = 0.f;
    for (int h = 0; h < a.heads; h++) {
        const float *qh = q + (size_t) h * a.d;
        float dot = 0.f;
        for (int i = lane; i < a.d; i += 32) dot += qh[i] * k[i];
        dot = warp_sum(dot);
        total += fmaxf(dot, 0.f) * a.scale;
    }
    if (lane == 0) {
        ((float *) a.score)[(size_t) t * a.score_stride + j] = total;
    }
}

// Radix select top `n_top` blocks (lower index first on ties), then append
// incomplete block; 256 threads per token
extern "C" __global__ void qsa_select(const QsaArgs a) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int shared_[4];
    __shared__ unsigned int scan[32];
    const int t = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int lane = tid & 31, w = tid >> 5, nw = nt >> 5;
    const int pos0 = a.params ? ((const PassParams *) a.params)->pos0 : a.pos0;
    const int p = pos0 + t;
    const int visible = (p + 1) / a.kpool;
    const unsigned int *sc = (const unsigned int *) ((const float *) a.score + (size_t) t * a.score_stride);
    int *out = (int *) a.sel + (size_t) t * a.sel_stride;
    int *count = (int *) a.count;
    if (visible <= a.n_top) {
        for (int i = tid; i <= p; i += nt) out[i] = i;
        if (tid == 0) count[t] = p + 1;
        return;
    }
    unsigned int prefix = 0, mask = 0;
    int want = a.n_top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += nt) hist[i] = 0;
        __syncthreads();
        for (int j = tid; j < visible; j += nt) {
            const unsigned int v = sc[j];
            if ((v & mask) == prefix) atomicAdd(&hist[(v >> shift) & 255], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int above = 0, b = 255;
            for (; b > 0; b--) {
                const int c = (int) hist[b];
                if (above + c >= want) break;
                above += c;
            }
            shared_[0] = (unsigned int) b;
            shared_[1] = (unsigned int) above;
        }
        __syncthreads();
        prefix |= shared_[0] << shift;
        mask |= 255u << shift;
        want -= (int) shared_[1];
        __syncthreads();
    }
    const unsigned int thr = prefix;
    int equal_left = want;
    int written = 0;
    const unsigned int lane_mask = (1u << lane) - 1u;
    for (int base = 0; base < visible; base += nt) {
        const int j = base + tid;
        const unsigned int v = j < visible ? sc[j] : 0u;
        const bool eq = j < visible && v == thr;
        const unsigned int em = __ballot_sync(0xffffffffu, eq);
        const unsigned int e_pre = __popc(em & lane_mask);
        const unsigned int e_tot = __popc(em);
        if (lane == 0) scan[w] = e_tot;
        __syncthreads();
        unsigned int e_off = 0, e_all = 0;
        for (int s = 0; s < nw; s++) {
            if (s < w) e_off += scan[s];
            e_all += scan[s];
        }
        __syncthreads();
        const bool take = j < visible && (v > thr || (eq && (int) (e_off + e_pre) < equal_left));
        const unsigned int tm = __ballot_sync(0xffffffffu, take);
        const unsigned int t_pre = __popc(tm & lane_mask);
        const unsigned int t_tot = __popc(tm);
        if (lane == 0) scan[w] = t_tot;
        __syncthreads();
        unsigned int t_off = 0, t_all = 0;
        for (int s = 0; s < nw; s++) {
            if (s < w) t_off += scan[s];
            t_all += scan[s];
        }
        __syncthreads();
        if (take) {
            const int slot = (written + (int) (t_off + t_pre)) * a.kpool;
            for (int k = 0; k < a.kpool; k++) out[slot + k] = j * a.kpool + k;
        }
        written += (int) t_all;
        equal_left -= min((int) e_all, equal_left);
    }
    const int tail0 = visible * a.kpool;
    for (int i = tid; tail0 + i <= p; i += nt) {
        out[written * a.kpool + i] = tail0 + i;
    }
    if (tid == 0) {
        count[t] = written * a.kpool + (p + 1 - tail0);
    }
}

struct SelAttnArgs {
    u64 qg;
    u64 q;
    u64 k_cache;
    u64 v_cache;
    u64 sel;
    u64 count;
    u64 o;
    int n_head;
    int n_kv;
    int hd;
    int sel_stride;
    float scale;
    int pad;
};

// Sparse gated attention over selected positions `sel[t][0..count[t]]`
extern "C" __global__ void __launch_bounds__(WARP * ATTN_WARPS) attn_sel(const SelAttnArgs a) {
    constexpr int MAXE = 16;
    __shared__ float sm[ATTN_WARPS], sl[ATTN_WARPS];
    extern __shared__ float sacc[];
    const int head = blockIdx.x, t = blockIdx.y;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int hd = a.hd, E = hd / 32, kv_dim = a.n_kv * hd;
    const int kvh = head / (a.n_head / a.n_kv);

    const float *qh = (const float *) a.q + (size_t) (t * a.n_head + head) * hd;
    float q[MAXE], acc[MAXE];
#pragma unroll
    for (int j = 0; j < MAXE; j++) {
        q[j] = j < E ? qh[lane + 32 * j] : 0.f;
        acc[j] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    const __half *kc = (const __half *) a.k_cache + kvh * hd + lane;
    const __half *vc = (const __half *) a.v_cache + kvh * hd + lane;
    const int *sel = (const int *) a.sel + (size_t) t * a.sel_stride;
    const int cnt = ((const int *) a.count)[t];
    for (int idx = w; idx < cnt; idx += ATTN_WARPS) {
        const size_t row = (size_t) sel[idx] * kv_dim;
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < MAXE; j++) {
            if (j < E) s += q[j] * __half2float(kc[row + 32 * j]);
        }
        s = warp_sum(s) * a.scale;
        const float mn = fmaxf(m, s);
        const float corr = expf(m - mn), e = expf(s - mn);
        l = l * corr + e;
#pragma unroll
        for (int j = 0; j < MAXE; j++) {
            if (j < E) acc[j] = acc[j] * corr + e * __half2float(vc[row + 32 * j]);
        }
        m = mn;
    }
    if (lane == 0) {
        sm[w] = m;
        sl[w] = l;
    }
#pragma unroll
    for (int j = 0; j < MAXE; j++) {
        if (j < E) sacc[w * hd + lane + 32 * j] = acc[j];
    }
    __syncthreads();

    float M = -INFINITY;
    for (int i = 0; i < ATTN_WARPS; i++) M = fmaxf(M, sm[i]);
    float L = 0.f;
    for (int i = 0; i < ATTN_WARPS; i++) L += sl[i] * expf(sm[i] - M);
    const float inv = 1.f / L;
    const float *gate = (const float *) a.qg + (size_t) (t * a.n_head + head) * 2 * hd + hd;
    float *o = (float *) a.o + (size_t) (t * a.n_head + head) * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float v = 0.f;
        for (int i = 0; i < ATTN_WARPS; i++) v += sacc[i * hd + d] * expf(sm[i] - M);
        o[d] = v * inv * sigmoid(gate[d]);
    }
}

// ---------------------------------------------------------------------------
// qwen4exp MTP input: [enorm(emb) || hnorm(streams)_s] per stream

struct Q4MtpInputArgs {
    u64 embs;
    u64 enorm;
    u64 prev;
    u64 rest;
    u64 hnorm;
    u64 out;
    int e;
    int hc;
    int has_prev;
    float eps;
};

extern "C" __global__ void q4_mtp_input(const Q4MtpInputArgs a) {
    const int t = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int e = a.e, hc = a.hc, hcd = hc * e;
    const float *er = (const float *) a.embs + (size_t) t * e;
    const float *hr = (a.has_prev && t == 0)
        ? (const float *) a.prev
        : (const float *) a.rest + (size_t) (t - a.has_prev) * hcd;
    float ss_e = 0.f;
    for (int i = tid; i < e; i += nt) ss_e += er[i] * er[i];
    ss_e = block_sum(ss_e);
    float ss_h = 0.f;
    for (int j = tid; j < hcd; j += nt) ss_h += hr[j] * hr[j];
    ss_h = block_sum(ss_h);
    const float se = 1.f / sqrtf(ss_e / (float) e + a.eps);
    const float sh = 1.f / sqrtf(ss_h / (float) hcd + a.eps);
    const float *enorm = (const float *) a.enorm;
    const float *hnorm = (const float *) a.hnorm;
    float *o = (float *) a.out + (size_t) t * hc * 2 * e;
    for (int i = tid; i < e; i += nt) {
        const float ev = er[i] * (se * enorm[i]);
        for (int s = 0; s < hc; s++) o[(size_t) s * 2 * e + i] = ev;
    }
    for (int j = tid; j < hcd; j += nt) {
        const int s = j / e, i = j % e;
        o[(size_t) s * 2 * e + e + i] = hr[j] * (sh * hnorm[j]);
    }
}
