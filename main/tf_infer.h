/*
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Portable pure-C INT8 Tiny Transformer inference engine for ESP32-S3:
 *   - RMSNorm + RoPE + Grouped-Query Attention (GQA) + SwiGLU FFN
 *   - Zero-copy weight views directly over esp_partition_mmap (Flash DROM)
 *   - Per-channel INT8 weights + dynamic per-token INT8 activation GEMV (int32 MAC)
 *   - Per-token INT8 KV-Cache with O(1) rollback on Backspace
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TF_MODEL_MAGIC   0x4D524654U /* "TFRM" */
#define TF_MODEL_VERSION 1U

#define TF_MAX_VOCAB     32
#define TF_MAX_LAYERS    6
#define TF_MAX_DIM       160
#define TF_MAX_FF_DIM    320
#define TF_MAX_KV_DIM    80
#define TF_MAX_HEAD_DIM  40
#define TF_MAX_SEQ_LEN   96

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint16_t version;
    uint16_t vocab_size;
    uint16_t dim;
    uint16_t ff_dim;
    uint16_t num_layers;
    uint16_t n_heads;
    uint16_t n_kv_heads;
    uint16_t max_seq_len;
    uint32_t reserved[3];
} tf_model_header_t;

typedef struct {
    const float *norm_att;
    const int8_t *wq_q;
    const float *wq_s;
    const int8_t *wk_q;
    const float *wk_s;
    const int8_t *wv_q;
    const float *wv_s;
    const int8_t *wo_q;
    const float *wo_s;
    const float *norm_ffn;
    const int8_t *w_gate_q;
    const float *w_gate_s;
    const int8_t *w_up_q;
    const float *w_up_s;
    const int8_t *w_down_q;
    const float *w_down_s;
} tf_layer_view_t;

typedef struct {
    uint16_t vocab_size;
    uint16_t dim;
    uint16_t ff_dim;
    uint16_t num_layers;
    uint16_t n_heads;
    uint16_t n_kv_heads;
    uint16_t head_dim;
    uint16_t kv_dim;
    uint16_t max_seq_len;
    float rope_inv_freq[TF_MAX_HEAD_DIM / 2];

    const float *embed;
    tf_layer_view_t layers[TF_MAX_LAYERS];
    const float *norm_final;
    const int8_t *w_head_q;
    const float *w_head_s;
    bool loaded;
} tf_model_t;

typedef struct {
    int8_t k_cache[TF_MAX_LAYERS][TF_MAX_SEQ_LEN][TF_MAX_KV_DIM];
    int8_t v_cache[TF_MAX_LAYERS][TF_MAX_SEQ_LEN][TF_MAX_KV_DIM];
    float k_scale[TF_MAX_LAYERS][TF_MAX_SEQ_LEN];
    float v_scale[TF_MAX_LAYERS][TF_MAX_SEQ_LEN];
    int pos; /* Number of tokens currently stored in KV-Cache (0..max_seq_len) */
} tf_state_t;

/** Parse a TFRM v1 binary blob into zero-copy pointers. */
bool tf_model_load(tf_model_t *model, const void *blob, size_t blob_size);

/** Reset KV-Cache length to 0. */
void tf_state_reset(tf_state_t *state);

/** Roll back KV-Cache to a shorter prefix length (O(1) lossless Backspace undo). */
void tf_state_truncate(tf_state_t *state, int new_pos);

/**
 * @brief Run one causal step at position `state->pos`, appending K/V to cache
 *        and incrementing `state->pos`.
 *
 * @param compute_probs If true, computes softmax probabilities into `probs_out`
 *                      (size >= vocab_size, with <BOS> masked to 0).
 */
void tf_forward_step(const tf_model_t *model, tf_state_t *state,
                     uint8_t token_id, bool compute_probs, float *probs_out);

#ifdef __cplusplus
}
#endif
