/*
 * SPDX-License-Identifier: GPL-3.0-only
 */
#include "gru_infer.h"

#include <math.h>
#include <string.h>

static inline size_t align4(size_t n)
{
    return (n + 3U) & ~3U;
}

static inline float fast_sigmoid(float x)
{
    if (x > 16.0f) {
        return 1.0f;
    }
    if (x < -16.0f) {
        return 0.0f;
    }
    return 1.0f / (1.0f + expf(-x));
}

static void gemv_int8_f32(const int8_t *w_q, const float *scale, const float *bias,
                          const float *x, float *y, int rows, int cols)
{
    for (int r = 0; r < rows; r++) {
        const int8_t *w_row = w_q + (size_t)r * (size_t)cols;
        float acc = 0.0f;
        int c = 0;
        for (; c + 3 < cols; c += 4) {
            acc += (float)w_row[c]     * x[c]
                 + (float)w_row[c + 1] * x[c + 1]
                 + (float)w_row[c + 2] * x[c + 2]
                 + (float)w_row[c + 3] * x[c + 3];
        }
        for (; c < cols; c++) {
            acc += (float)w_row[c] * x[c];
        }
        y[r] = acc * scale[r] + bias[r];
    }
}

/* Shared scratch buffers for gate pre-activations (avoids large stack frames on FreeRTOS tasks). */
static float s_gi[3 * GRU_MAX_HIDDEN];
static float s_gh[3 * GRU_MAX_HIDDEN];

uint8_t gru_char_to_id(char ch)
{
    if (ch >= 'a' && ch <= 'z') {
        return (uint8_t)(ch - 'a' + 1);
    }
    if (ch >= 'A' && ch <= 'Z') {
        return (uint8_t)(ch - 'A' + 1);
    }
    if (ch == ' ' || (ch >= '0' && ch <= '9')) {
        return 27;
    }
    return 0;
}

char gru_id_to_char(uint8_t id)
{
    if (id >= 1 && id <= 26) {
        return (char)('a' + id - 1);
    }
    if (id == 27) {
        return ' ';
    }
    return 0;
}

bool gru_model_load(gru_model_t *model, const void *blob, size_t blob_size)
{
    if (!model || !blob || blob_size < sizeof(gru_model_header_t)) {
        return false;
    }
    memset(model, 0, sizeof(*model));

    const uint8_t *base = (const uint8_t *)blob;
    gru_model_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));

    if (hdr.magic != GRU_MODEL_MAGIC || hdr.version != GRU_MODEL_VERSION) {
        return false;
    }
    if (hdr.vocab_size == 0 || hdr.vocab_size > GRU_MAX_VOCAB ||
            hdr.hidden_dim == 0 || hdr.hidden_dim > GRU_MAX_HIDDEN ||
            hdr.num_layers == 0 || hdr.num_layers > GRU_MAX_LAYERS ||
            hdr.embed_dim == 0 || hdr.embed_dim > GRU_MAX_HIDDEN) {
        return false;
    }

    size_t pos = sizeof(gru_model_header_t);

    /* Embedding float32[vocab_size * embed_dim] */
    size_t emb_bytes = (size_t)hdr.vocab_size * hdr.embed_dim * sizeof(float);
    if (pos + emb_bytes > blob_size) {
        return false;
    }
    model->embed = (const float *)(base + pos);
    pos += emb_bytes;

    /* GRU layers */
    size_t gates = (size_t)3U * hdr.hidden_dim;
    for (uint16_t l = 0; l < hdr.num_layers; l++) {
        size_t in_dim = (l == 0) ? hdr.embed_dim : hdr.hidden_dim;

        size_t w_ih_bytes = align4(gates * in_dim);
        size_t vec_bytes = gates * sizeof(float);
        if (pos + w_ih_bytes + 2 * vec_bytes > blob_size) {
            return false;
        }
        model->layers[l].w_ih_q = (const int8_t *)(base + pos);
        pos += w_ih_bytes;
        model->layers[l].w_ih_scale = (const float *)(base + pos);
        pos += vec_bytes;
        model->layers[l].b_ih = (const float *)(base + pos);
        pos += vec_bytes;

        size_t w_hh_bytes = align4(gates * hdr.hidden_dim);
        if (pos + w_hh_bytes + 2 * vec_bytes > blob_size) {
            return false;
        }
        model->layers[l].w_hh_q = (const int8_t *)(base + pos);
        pos += w_hh_bytes;
        model->layers[l].w_hh_scale = (const float *)(base + pos);
        pos += vec_bytes;
        model->layers[l].b_hh = (const float *)(base + pos);
        pos += vec_bytes;
    }

    /* Output linear head */
    size_t w_out_bytes = align4((size_t)hdr.vocab_size * hdr.hidden_dim);
    size_t out_vec_bytes = (size_t)hdr.vocab_size * sizeof(float);
    if (pos + w_out_bytes + 2 * out_vec_bytes > blob_size) {
        return false;
    }
    model->w_out_q = (const int8_t *)(base + pos);
    pos += w_out_bytes;
    model->w_out_scale = (const float *)(base + pos);
    pos += out_vec_bytes;
    model->b_out = (const float *)(base + pos);

    model->vocab_size = hdr.vocab_size;
    model->embed_dim = hdr.embed_dim;
    model->hidden_dim = hdr.hidden_dim;
    model->num_layers = hdr.num_layers;
    model->loaded = true;
    return true;
}

void gru_state_reset(gru_state_t *state)
{
    if (state) {
        memset(state, 0, sizeof(*state));
    }
}

void gru_step(const gru_model_t *model, gru_state_t *state, uint8_t token_id)
{
    if (!model || !model->loaded || !state || token_id >= model->vocab_size) {
        return;
    }

    const int H = model->hidden_dim;
    const int G = 3 * H;

    const float *x = model->embed + (size_t)token_id * model->embed_dim;
    int in_dim = model->embed_dim;

    for (int l = 0; l < model->num_layers; l++) {
        const gru_layer_view_t *lv = &model->layers[l];
        float *h_prev = state->h[l];

        gemv_int8_f32(lv->w_ih_q, lv->w_ih_scale, lv->b_ih, x, s_gi, G, in_dim);
        gemv_int8_f32(lv->w_hh_q, lv->w_hh_scale, lv->b_hh, h_prev, s_gh, G, H);

        /* PyTorch nn.GRU gate order: [r (0..H-1), z (H..2H-1), n (2H..3H-1)] */
        for (int i = 0; i < H; i++) {
            float r = fast_sigmoid(s_gi[i] + s_gh[i]);
            float z = fast_sigmoid(s_gi[H + i] + s_gh[H + i]);
            float n = tanhf(s_gi[2 * H + i] + r * s_gh[2 * H + i]);
            h_prev[i] = (1.0f - z) * n + z * h_prev[i];
        }

        x = h_prev;
        in_dim = H;
    }
}

void gru_predict_probs(const gru_model_t *model, const gru_state_t *state, float *probs_out)
{
    if (!model || !model->loaded || !state || !probs_out) {
        return;
    }

    const int V = model->vocab_size;
    const int H = model->hidden_dim;
    const float *h_top = state->h[model->num_layers - 1];

    gemv_int8_f32(model->w_out_q, model->w_out_scale, model->b_out, h_top, probs_out, V, H);

    /* Mask <BOS> (id 0) and apply numerically stable softmax */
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
