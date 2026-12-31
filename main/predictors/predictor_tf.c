/*
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * On-device INT8 Tiny Transformer strategies sharing a single 96.8KB INT8 KV-Cache:
 *   - g_predictor_pinyin_tf      (F3): Chinese T-Small  (4L d=128 ~598K)
 *   - g_predictor_pinyin_tf_med  (F4): Chinese T-Medium (6L d=160 ~1.39M)
 *   - g_predictor_english_tf_med (F5): English T-Medium (6L d=160 ~1.39M)
 *
 * All three include O(1) Backspace KV-Cache rollback, confidence/entropy gating,
 * 256-char local suffix Cache LM, and automatic rule-based fallback.
 */
#include "predictor_strategy.h"
#include "gru_infer.h"
#include "tf_infer.h"
#include "model_store.h"

#include <ctype.h>
#include <math.h>
#include <string.h>
#include "esp_log.h"
#include "esp_timer.h"
#ifdef ESP_PLATFORM
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#endif

static const char *TAG = "predictor_tf";

extern const predictor_strategy_t g_predictor_english;
extern const predictor_strategy_t g_predictor_pinyin;

#define TF_CACHE_RING_SIZE 256
#define TF_MAX_HIGHLIGHTS  4

typedef struct {
    const char *model_name;
    const predictor_strategy_t *fallback;
    tf_model_t model;
    char cache_ring[TF_CACHE_RING_SIZE];
    size_t cache_len;
} tf_ctx_t;

/*
 * Single shared KV-Cache across all Transformer slots (F3/F4/F5):
 * Only one predictor is active at a time, saving ~190KB of internal SRAM.
 */
static tf_state_t s_shared_state;
static const tf_ctx_t *s_kv_owner = NULL;
static char s_synced_hist[TF_MAX_SEQ_LEN + 1];
static int s_synced_len = 0;
static float s_last_probs[TF_MAX_VOCAB];
static bool s_last_probs_valid = false;

static tf_ctx_t s_zh_small_ctx = {
    .model_name = "pinyin_tf",
    .fallback = &g_predictor_pinyin,
};

static tf_ctx_t s_zh_med_ctx = {
    .model_name = "pinyin_tf_med",
    .fallback = &g_predictor_pinyin,
};

static tf_ctx_t s_en_med_ctx = {
    .model_name = "english_tf_med",
    .fallback = &g_predictor_english,
};

static void reset_shared_kv(const tf_ctx_t *new_owner)
{
    tf_state_reset(&s_shared_state);
    s_kv_owner = new_owner;
    s_synced_len = 0;
    s_synced_hist[0] = '\0';
    s_last_probs_valid = false;
}

static void ctx_init(tf_ctx_t *ctx)
{
    ctx->cache_len = 0;
    if (s_kv_owner == ctx) {
        reset_shared_kv(NULL);
    }

    size_t blob_size = 0;
    const void *blob = model_store_find(ctx->model_name, &blob_size);
    if (blob && tf_model_load(&ctx->model, blob, blob_size)) {
        ESP_LOGI(TAG, "Loaded INT8 Transformer '%s': L=%u D=%u H=%u/%u FF=%u CTX=%u (%u bytes)",
                 ctx->model_name, ctx->model.num_layers, ctx->model.dim, ctx->model.n_heads,
                 ctx->model.n_kv_heads, ctx->model.ff_dim, ctx->model.max_seq_len,
                 (unsigned)blob_size);
    } else {
        ctx->model.loaded = false;
        ESP_LOGW(TAG, "Model '%s' not mapped; using fallback '%s'",
                 ctx->model_name, ctx->fallback ? ctx->fallback->name : "none");
    }
}

static void ctx_reset(tf_ctx_t *ctx)
{
    ctx->cache_len = 0;
    if (s_kv_owner == ctx) {
        reset_shared_kv(ctx);
    }
}

static void ctx_on_char(tf_ctx_t *ctx, char ch)
{
    char c = (char)tolower((unsigned char)ch);
    if (!((c >= 'a' && c <= 'z') || c == ' ')) {
        return;
    }
    if (ctx->cache_len >= TF_CACHE_RING_SIZE) {
        memmove(ctx->cache_ring, ctx->cache_ring + 1, TF_CACHE_RING_SIZE - 1);
        ctx->cache_len = TF_CACHE_RING_SIZE - 1;
    }
    ctx->cache_ring[ctx->cache_len++] = c;
}

static void compute_local_cache(const tf_ctx_t *ctx, const char *history, size_t len, float *bonus)
{
    memset(bonus, 0, sizeof(float) * TF_MAX_VOCAB);
    if (len < 2 || ctx->cache_len < 4) {
        return;
    }

    size_t max_k = (len < 6) ? len : 6;
    float total_w = 0.0f;
    for (size_t k = max_k; k >= 2; k--) {
        const char *suf = history + (len - k);
        size_t search_limit = (ctx->cache_len > len) ? (ctx->cache_len - len) : 0;
        if (search_limit <= k) {
            continue;
        }
        for (size_t i = 0; i + k < search_limit; i++) {
            if (memcmp(ctx->cache_ring + i, suf, k) == 0) {
                uint8_t next_id = gru_char_to_id(ctx->cache_ring[i + k]);
                if (next_id != 0) {
                    float w = (float)(k * k);
                    bonus[next_id] += w;
                    total_w += w;
                }
            }
        }
        if (total_w > 0.0f) {
            break;
        }
    }

    if (total_w > 0.0f) {
        float inv = 1.0f / total_w;
        for (int i = 1; i < TF_MAX_VOCAB; i++) {
            bonus[i] *= inv;
        }
    }
}

static void ctx_predict(tf_ctx_t *ctx, const char *history, size_t len, predict_result_t *out)
{
    if (!history || len == 0 || !out) {
        return;
    }

    if (!ctx->model.loaded) {
        if (ctx->fallback && ctx->fallback->predict) {
            ctx->fallback->predict(history, len, out);
        }
        return;
    }

    /* Hand over shared KV-Cache cleanly if switching between F3/F4/F5 */
    if (s_kv_owner != ctx) {
        reset_shared_kv(ctx);
    }

    const int max_ctx = (int)ctx->model.max_seq_len;
    char norm[TF_MAX_SEQ_LEN + 1];
    int nlen = 0;
    size_t start = (len > (size_t)max_ctx) ? (len - (size_t)max_ctx) : 0;
    for (size_t i = start; i < len && nlen < max_ctx; i++) {
        uint8_t id = gru_char_to_id(history[i]);
        if (id != 0) {
            char c = gru_id_to_char(id);
            if (c == ' ' && (nlen == 0 || norm[nlen - 1] == ' ')) {
                continue;
            }
            norm[nlen++] = c;
        }
    }
    norm[nlen] = '\0';
    if (nlen == 0) {
        return;
    }

    int lcp = 0;
    int min_len = (nlen < s_synced_len) ? nlen : s_synced_len;
    while (lcp < min_len && norm[lcp] == s_synced_hist[lcp]) {
        lcp++;
    }

    int64_t t0 = esp_timer_get_time();
    int steps_run = 0;

    if (lcp == nlen && nlen == s_synced_len && s_last_probs_valid) {
        /* Exact cache hit */
    } else {
        int start_step = (lcp == nlen) ? (nlen - 1) : lcp;
        tf_state_truncate(&s_shared_state, start_step);

        for (int i = start_step; i < nlen; i++) {
            bool is_last = (i == nlen - 1);
            tf_forward_step(&ctx->model, &s_shared_state,
                            gru_char_to_id(norm[i]),
                            is_last, is_last ? s_last_probs : NULL);
            steps_run++;
#ifdef ESP_PLATFORM
            if ((steps_run & 3) == 0 && !is_last) {
                /* Yield briefly on multi-token replays so Core 1 IDLE TWDT stays fed */
                vTaskDelay(1);
            }
#endif
        }

        memcpy(s_synced_hist, norm, (size_t)nlen + 1);
        s_synced_len = nlen;
        s_last_probs_valid = true;
    }

    int64_t dt_us = esp_timer_get_time() - t0;

    /* Blend with local 256-char suffix Cache LM */
    float cache_bonus[TF_MAX_VOCAB] = {0};
    compute_local_cache(ctx, history, len, cache_bonus);
    bool has_cache = false;
    for (int i = 1; i < ctx->model.vocab_size; i++) {
        if (cache_bonus[i] > 0.0f) {
            has_cache = true;
            break;
        }
    }

    float merged[TF_MAX_VOCAB] = {0};
    const float lambda = 0.25f;
    float top1 = 0.0f;
    float entropy = 0.0f;
    for (int i = 1; i < ctx->model.vocab_size; i++) {
        float p = has_cache ? ((1.0f - lambda) * s_last_probs[i] + lambda * cache_bonus[i])
                            : s_last_probs[i];
        merged[i] = p;
        if (p > top1) {
            top1 = p;
        }
        if (p > 1e-6f) {
            entropy -= p * log2f(p);
        }
    }

    /* Confidence / Top-p nucleus gating */
    if (top1 < 0.14f || entropy > 3.6f) {
        ESP_LOGD(TAG, "[%s] gated (steps=%d, %.1fms, top1=%.0f%%, H=%.2f)",
                 ctx->model_name, steps_run, (float)dt_us / 1000.0f, top1 * 100.0f, entropy);
        return;
    }

    float cum_p = 0.0f;
    bool used[TF_MAX_VOCAB] = {false};
    for (int k = 0; k < TF_MAX_HIGHLIGHTS; k++) {
        int best = -1;
        float best_p = 0.0f;
        for (int i = 1; i < ctx->model.vocab_size; i++) {
            if (!used[i] && merged[i] > best_p) {
                best_p = merged[i];
                best = i;
            }
        }
        if (best < 0) {
            break;
        }
        if (k > 0 && (best_p < 0.08f || cum_p >= 0.80f)) {
            break;
        }
        used[best] = true;
        cum_p += best_p;

        int score = (int)(best_p * 255.0f + 0.5f);
        if (score < 1) {
            score = 1;
        } else if (score > 255) {
            score = 255;
        }
        char ch = gru_id_to_char((uint8_t)best);
        if (ch != 0) {
            predict_result_add(out, ch, (uint8_t)score);
        }
    }

    ESP_LOGD(TAG, "[%s] steps=%d, %.1fms, top1=%.0f%%, H=%.2f, kept=%u",
             ctx->model_name, steps_run, (float)dt_us / 1000.0f, top1 * 100.0f, entropy, (unsigned)out->count);
}

/* --- Strategy wrappers --- */
static void zh_s_init(void)  { ctx_init(&s_zh_small_ctx); }
static void zh_s_reset(void) { ctx_reset(&s_zh_small_ctx); }
static void zh_s_char(char c) { ctx_on_char(&s_zh_small_ctx, c); }
static void zh_s_pred(const char *h, size_t l, predict_result_t *o) { ctx_predict(&s_zh_small_ctx, h, l, o); }

static void zh_m_init(void)  { ctx_init(&s_zh_med_ctx); }
static void zh_m_reset(void) { ctx_reset(&s_zh_med_ctx); }
static void zh_m_char(char c) { ctx_on_char(&s_zh_med_ctx, c); }
static void zh_m_pred(const char *h, size_t l, predict_result_t *o) { ctx_predict(&s_zh_med_ctx, h, l, o); }

static void en_m_init(void)  { ctx_init(&s_en_med_ctx); }
static void en_m_reset(void) { ctx_reset(&s_en_med_ctx); }
static void en_m_char(char c) { ctx_on_char(&s_en_med_ctx, c); }
static void en_m_pred(const char *h, size_t l, predict_result_t *o) { ctx_predict(&s_en_med_ctx, h, l, o); }

const predictor_strategy_t g_predictor_pinyin_tf = {
    .name = "pinyin_tf",
    .init = zh_s_init,
    .reset = zh_s_reset,
    .on_char = zh_s_char,
    .predict = zh_s_pred,
};

const predictor_strategy_t g_predictor_pinyin_tf_med = {
    .name = "pinyin_tf_med",
    .init = zh_m_init,
    .reset = zh_m_reset,
    .on_char = zh_m_char,
    .predict = zh_m_pred,
};

const predictor_strategy_t g_predictor_english_tf_med = {
    .name = "english_tf_med",
    .init = en_m_init,
    .reset = en_m_reset,
    .on_char = en_m_char,
    .predict = en_m_pred,
};
