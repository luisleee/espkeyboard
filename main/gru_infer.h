/*
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Portable pure-C per-channel INT8 character-level GRU inference engine.
 * Compiles identically on ESP32-S3 (zero-copy over esp_partition_mmap) and
 * on host GCC for bit-exact verification against PyTorch.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GRU_MODEL_MAGIC   0x4D555247U /* "GRUM" */
#define GRU_MODEL_VERSION 1U

#define GRU_MAX_VOCAB     32
#define GRU_MAX_LAYERS    2
#define GRU_MAX_HIDDEN    192

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint16_t version;
    uint16_t vocab_size;
    uint16_t embed_dim;
    uint16_t hidden_dim;
    uint16_t num_layers;
    uint16_t reserved;
} gru_model_header_t;

typedef struct {
    const int8_t *w_ih_q;
    const float *w_ih_scale;
    const float *b_ih;
    const int8_t *w_hh_q;
    const float *w_hh_scale;
    const float *b_hh;
} gru_layer_view_t;

typedef struct {
    uint16_t vocab_size;
    uint16_t embed_dim;
    uint16_t hidden_dim;
    uint16_t num_layers;
    const float *embed;
    gru_layer_view_t layers[GRU_MAX_LAYERS];
    const int8_t *w_out_q;
    const float *w_out_scale;
    const float *b_out;
    bool loaded;
} gru_model_t;

typedef struct {
    float h[GRU_MAX_LAYERS][GRU_MAX_HIDDEN];
} gru_state_t;

/** Map an ASCII character ('a'..'z', ' ') to model vocab ID (0 if ignored). */
uint8_t gru_char_to_id(char ch);

/** Map a model vocab ID back to ASCII character (0 if <BOS>/invalid). */
char gru_id_to_char(uint8_t id);

/** Parse a serialized GRUM binary blob into zero-copy layer views. */
bool gru_model_load(gru_model_t *model, const void *blob, size_t blob_size);

/** Reset hidden state to zeros. */
void gru_state_reset(gru_state_t *state);

/** Advance GRU hidden state by one character token ID. */
void gru_step(const gru_model_t *model, gru_state_t *state, uint8_t token_id);

/** Compute next-token probabilities (softmax over vocab, with <BOS> masked out). */
void gru_predict_probs(const gru_model_t *model, const gru_state_t *state, float *probs_out);

#ifdef __cplusplus
}
#endif
