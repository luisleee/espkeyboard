/*
 * SPDX-License-Identifier: GPL-3.0-only
 */
#include "tf_infer.h"

#include <math.h>
#include <string.h>

static inline size_t align4(size_t n)
{
    return (n + 3U) & ~3U;
}

/* Shared scratch buffers in .bss (keeps FreeRTOS task stack usage minimal). */
static float s_x[TF_MAX_DIM];
static float s_xb[TF_MAX_DIM];
static float s_q[TF_MAX_DIM];
static float s_k[TF_MAX_KV_DIM];
static float s_v[TF_MAX_KV_DIM];
static float s_hb[TF_MAX_FF_DIM];
static float s_hb2[TF_MAX_FF_DIM];
static float s_att[TF_MAX_SEQ_LEN];
static int8_t s_xq[TF_MAX_FF_DIM];

static float quantize_vec_int8(const float *x, int8_t *xq, int n)
{
    float max_abs = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    if (max_abs < 1e-8f) {
        memset(xq, 0, (size_t)n);
        return 0.0f;
    }
    float scale = max_abs / 127.0f;
    float inv = 127.0f / max_abs;
    for (int i = 0; i < n; i++) {
        float v = x[i] * inv;
        int q = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
        if (q > 127) {
            q = 127;
        } else if (q < -127) {
            q = -127;
        }
        xq[i] = (int8_t)q;
    }
    return scale;
}

/*
 * Fast INT8 x INT8 -> INT32 matrix-vector multiply:
 * Quantizes input activation x once, then runs a pure integer 4x-unrolled
 * dot product per row (no int8->float cast inside the inner loop).
 */
static void gemv_int8_qact(const int8_t *w_q, const float *w_s,
                           const float *x, float *y, int rows, int cols)
{
    float x_scale = quantize_vec_int8(x, s_xq, cols);
    if (x_scale == 0.0f) {
        memset(y, 0, (size_t)rows * sizeof(float));
        return;
    }

    for (int r = 0; r < rows; r++) {
        const int8_t *w_row = w_q + (size_t)r * (size_t)cols;
        int32_t acc = 0;
        int c = 0;
        for (; c + 3 < cols; c += 4) {
            acc += (int32_t)w_row[c]     * (int32_t)s_xq[c]
                 + (int32_t)w_row[c + 1] * (int32_t)s_xq[c + 1]
                 + (int32_t)w_row[c + 2] * (int32_t)s_xq[c + 2]
                 + (int32_t)w_row[c + 3] * (int32_t)s_xq[c + 3];
        }
        for (; c < cols; c++) {
            acc += (int32_t)w_row[c] * (int32_t)s_xq[c];
        }
        y[r] = (float)acc * (w_s[r] * x_scale);
    }
}

static void rmsnorm(float *out, const float *x, const float *w, int dim)
{
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) {
        ss += x[i] * x[i];
    }
    float inv = 1.0f / sqrtf(ss / (float)dim + 1e-5f);
    for (int i = 0; i < dim; i++) {
        out[i] = x[i] * inv * w[i];
    }
}

static void apply_rope_vec(float *vec, int n_heads, int head_dim, int pos, const float *inv_freq)
{
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float *v = vec + h * head_dim;
        for (int i = 0; i < half; i++) {
            float ang = (float)pos * inv_freq[i];
            float c = cosf(ang);
            float s = sinf(ang);
            float v0 = v[2 * i];
            float v1 = v[2 * i + 1];
            v[2 * i]     = v0 * c - v1 * s;
            v[2 * i + 1] = v0 * s + v1 * c;
        }
    }
}

static bool read_f32_ptr(const uint8_t *base, size_t blob_size, size_t *pos,
                         size_t count, const float **out)
{
    size_t bytes = count * sizeof(float);
    if (*pos + bytes > blob_size) {
        return false;
    }
    *out = (const float *)(base + *pos);
    *pos += bytes;
    return true;
}

static bool read_qmat_ptrs(const uint8_t *base, size_t blob_size, size_t *pos,
                           size_t rows, size_t cols, const int8_t **out_q, const float **out_s)
{
    size_t q_bytes = align4(rows * cols);
    size_t s_bytes = rows * sizeof(float);
    if (*pos + q_bytes + s_bytes > blob_size) {
        return false;
    }
    *out_q = (const int8_t *)(base + *pos);
    *pos += q_bytes;
    *out_s = (const float *)(base + *pos);
    *pos += s_bytes;
    return true;
}

bool tf_model_load(tf_model_t *model, const void *blob, size_t blob_size)
{
    if (!model || !blob || blob_size < sizeof(tf_model_header_t)) {
        return false;
    }
    memset(model, 0, sizeof(*model));

    const uint8_t *base = (const uint8_t *)blob;
    tf_model_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));

    if (hdr.magic != TF_MODEL_MAGIC || hdr.version != TF_MODEL_VERSION) {
        return false;
    }
    if (hdr.vocab_size == 0 || hdr.vocab_size > TF_MAX_VOCAB ||
            hdr.dim == 0 || hdr.dim > TF_MAX_DIM ||
            hdr.ff_dim == 0 || hdr.ff_dim > TF_MAX_FF_DIM ||
            hdr.num_layers == 0 || hdr.num_layers > TF_MAX_LAYERS ||
            hdr.n_heads == 0 || hdr.n_kv_heads == 0 ||
            (hdr.dim % hdr.n_heads) != 0 || (hdr.n_heads % hdr.n_kv_heads) != 0 ||
            hdr.max_seq_len == 0 || hdr.max_seq_len > TF_MAX_SEQ_LEN) {
        return false;
    }

    uint16_t head_dim = hdr.dim / hdr.n_heads;
    uint16_t kv_dim = hdr.n_kv_heads * head_dim;
    if (head_dim > TF_MAX_HEAD_DIM || kv_dim > TF_MAX_KV_DIM || (head_dim % 2) != 0) {
        return false;
    }

    size_t pos = sizeof(tf_model_header_t);
    if (!read_f32_ptr(base, blob_size, &pos, (size_t)hdr.vocab_size * hdr.dim, &model->embed)) {
        return false;
    }

    for (uint16_t l = 0; l < hdr.num_layers; l++) {
        tf_layer_view_t *lv = &model->layers[l];
        if (!read_f32_ptr(base, blob_size, &pos, hdr.dim, &lv->norm_att) ||
                !read_qmat_ptrs(base, blob_size, &pos, hdr.dim, hdr.dim, &lv->wq_q, &lv->wq_s) ||
                !read_qmat_ptrs(base, blob_size, &pos, kv_dim, hdr.dim, &lv->wk_q, &lv->wk_s) ||
                !read_qmat_ptrs(base, blob_size, &pos, kv_dim, hdr.dim, &lv->wv_q, &lv->wv_s) ||
                !read_qmat_ptrs(base, blob_size, &pos, hdr.dim, hdr.dim, &lv->wo_q, &lv->wo_s) ||
                !read_f32_ptr(base, blob_size, &pos, hdr.dim, &lv->norm_ffn) ||
                !read_qmat_ptrs(base, blob_size, &pos, hdr.ff_dim, hdr.dim, &lv->w_gate_q, &lv->w_gate_s) ||
                !read_qmat_ptrs(base, blob_size, &pos, hdr.ff_dim, hdr.dim, &lv->w_up_q, &lv->w_up_s) ||
                !read_qmat_ptrs(base, blob_size, &pos, hdr.dim, hdr.ff_dim, &lv->w_down_q, &lv->w_down_s)) {
            return false;
        }
    }

    if (!read_f32_ptr(base, blob_size, &pos, hdr.dim, &model->norm_final) ||
            !read_qmat_ptrs(base, blob_size, &pos, hdr.vocab_size, hdr.dim, &model->w_head_q, &model->w_head_s)) {
        return false;
    }

    model->vocab_size = hdr.vocab_size;
    model->dim = hdr.dim;
    model->ff_dim = hdr.ff_dim;
    model->num_layers = hdr.num_layers;
    model->n_heads = hdr.n_heads;
    model->n_kv_heads = hdr.n_kv_heads;
    model->head_dim = head_dim;
    model->kv_dim = kv_dim;
    model->max_seq_len = hdr.max_seq_len;

    for (int i = 0; i < head_dim / 2; i++) {
        model->rope_inv_freq[i] = 1.0f / powf(10000.0f, (float)(2 * i) / (float)head_dim);
    }

    model->loaded = true;
    return true;
}

void tf_state_reset(tf_state_t *state)
{
    if (state) {
        state->pos = 0;
    }
}

void tf_state_truncate(tf_state_t *state, int new_pos)
{
    if (!state) {
        return;
    }
    if (new_pos < 0) {
        new_pos = 0;
    }
    if (new_pos < state->pos) {
        state->pos = new_pos;
    }
}

void tf_forward_step(const tf_model_t *model, tf_state_t *state,
                     uint8_t token_id, bool compute_probs, float *probs_out)
{
    if (!model || !model->loaded || !state || token_id >= model->vocab_size) {
        return;
    }
    if (state->pos >= model->max_seq_len) {
        return;
    }

    const int pos = state->pos;
    const int D = model->dim;
    const int FF = model->ff_dim;
    const int H = model->n_heads;
    const int KVH = model->n_kv_heads;
    const int HD = model->head_dim;
    const int KVD = model->kv_dim;
    const int n_rep = H / KVH;
    const float inv_sqrt_hd = 1.0f / sqrtf((float)HD);

    /* Token embedding */
    memcpy(s_x, model->embed + (size_t)token_id * (size_t)D, (size_t)D * sizeof(float));

    for (int l = 0; l < model->num_layers; l++) {
        const tf_layer_view_t *lv = &model->layers[l];

        /* 1. Pre-attention RMSNorm + QKV projections */
        rmsnorm(s_xb, s_x, lv->norm_att, D);
        gemv_int8_qact(lv->wq_q, lv->wq_s, s_xb, s_q, D, D);
        gemv_int8_qact(lv->wk_q, lv->wk_s, s_xb, s_k, KVD, D);
        gemv_int8_qact(lv->wv_q, lv->wv_s, s_xb, s_v, KVD, D);

        /* 2. Apply RoPE to Q and K */
        apply_rope_vec(s_q, H, HD, pos, model->rope_inv_freq);
        apply_rope_vec(s_k, KVH, HD, pos, model->rope_inv_freq);

        /* 3. Quantize & append K, V into INT8 KV-Cache */
        state->k_scale[l][pos] = quantize_vec_int8(s_k, state->k_cache[l][pos], KVD);
        state->v_scale[l][pos] = quantize_vec_int8(s_v, state->v_cache[l][pos], KVD);

        /* 4. Multi-Head Grouped-Query Causal Self-Attention */
        for (int h = 0; h < H; h++) {
            const float *qh = s_q + h * HD;
            int kv_off = (h / n_rep) * HD;

            float max_sc = -1e9f;
            for (int t = 0; t <= pos; t++) {
                const int8_t *kh = state->k_cache[l][t] + kv_off;
                float dot = 0.0f;
                for (int j = 0; j < HD; j++) {
                    dot += qh[j] * (float)kh[j];
                }
                float sc = dot * state->k_scale[l][t] * inv_sqrt_hd;
                s_att[t] = sc;
                if (sc > max_sc) {
                    max_sc = sc;
                }
            }

            float sum_exp = 0.0f;
            for (int t = 0; t <= pos; t++) {
                float e = expf(s_att[t] - max_sc);
                s_att[t] = e;
                sum_exp += e;
            }
            float inv_sum = (sum_exp > 1e-12f) ? (1.0f / sum_exp) : 0.0f;

            float *out_h = s_xb + h * HD;
            memset(out_h, 0, (size_t)HD * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float w = s_att[t] * inv_sum * state->v_scale[l][t];
                const int8_t *vh = state->v_cache[l][t] + kv_off;
                for (int j = 0; j < HD; j++) {
                    out_h[j] += w * (float)vh[j];
                }
            }
        }

        /* 5. Output projection + residual */
        gemv_int8_qact(lv->wo_q, lv->wo_s, s_xb, s_q, D, D);
        for (int i = 0; i < D; i++) {
            s_x[i] += s_q[i];
        }

        /* 6. Pre-FFN RMSNorm + SwiGLU FFN + residual */
        rmsnorm(s_xb, s_x, lv->norm_ffn, D);
        gemv_int8_qact(lv->w_gate_q, lv->w_gate_s, s_xb, s_hb, FF, D);
        gemv_int8_qact(lv->w_up_q, lv->w_up_s, s_xb, s_hb2, FF, D);
        for (int i = 0; i < FF; i++) {
            float g = s_hb[i];
            float silu = g / (1.0f + expf(-g));
            s_hb[i] = silu * s_hb2[i];
        }
        gemv_int8_qact(lv->w_down_q, lv->w_down_s, s_hb, s_xb, D, FF);
        for (int i = 0; i < D; i++) {
            s_x[i] += s_xb[i];
        }
    }

    state->pos = pos + 1;

    if (compute_probs && probs_out) {
        const int V = model->vocab_size;
        rmsnorm(s_xb, s_x, model->norm_final, D);
        gemv_int8_qact(model->w_head_q, model->w_head_s, s_xb, probs_out, V, D);

        /* Mask <BOS> (id 0) and softmax */
        probs_out[0] = -1e9f;
        float max_v = probs_out[1];
        for (int i = 2; i < V; i++) {
            if (probs_out[i] > max_v) {
                max_v = probs_out[i];
            }
        }
        float sum = 0.0f;
        probs_out[0] = 0.0f;
        for (int i = 1; i < V; i++) {
            float e = expf(probs_out[i] - max_v);
            probs_out[i] = e;
            sum += e;
        }
        if (sum > 1e-12f) {
            float inv = 1.0f / sum;
            for (int i = 1; i < V; i++) {
                probs_out[i] *= inv;
            }
        }
    }
}
