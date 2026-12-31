/*
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * On-device INT8 GRU prediction strategies with delta-synced hidden state
 * and a lightweight local suffix Cache LM overlay:
 *   - g_predictor_english_gru (F1): English INT8 GRU + rule fallback
 *   - g_predictor_pinyin_gru  (F2): Lu Xun + mixed/full/abbrev Pinyin INT8 GRU + rule fallback
 */
#include "predictor_strategy.h"
#include "gru_infer.h"
#include "model_store.h"

#include <ctype.h>
#include <string.h>
#include "esp_log.h"
#ifdef ESP_PLATFORM
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#endif

static const char *TAG = "predictor_gru";

extern const predictor_strategy_t g_predictor_english;
extern const predictor_strategy_t g_predictor_pinyin;

#define GRU_SYNC_MAX_LEN  64
#define GRU_REPLAY_WINDOW 48
#define CACHE_RING_SIZE   256

typedef struct {
    const char *model_name;
    const predictor_strategy_t *fallback;
    gru_model_t model;
    gru_state_t state;
    char synced_hist[GRU_SYNC_MAX_LEN + 1];
    size_t synced_len;
    char cache_ring[CACHE_RING_SIZE];
    size_t cache_len;
} gru_ctx_t;

static gru_ctx_t s_en_ctx = {
    .model_name = "english_gru",
    .fallback = &g_predictor_english,
};

static gru_ctx_t s_zh_ctx = {
    .model_name = "pinyin_gru",
    .fallback = &g_predictor_pinyin,
};

static void ctx_init(gru_ctx_t *ctx)
{
    gru_state_reset(&ctx->state);
    ctx->synced_len = 0;
    ctx->synced_hist[0] = '\0';
    ctx->cache_len = 0;

    size_t blob_size = 0;
    const void *blob = model_store_find(ctx->model_name, &blob_size);
    if (blob && gru_model_load(&ctx->model, blob, blob_size)) {
        ESP_LOGI(TAG, "Loaded INT8 GRU '%s': V=%u E=%u H=%u L=%u (%u bytes)",
                 ctx->model_name, ctx->model.vocab_size, ctx->model.embed_dim,
                 ctx->model.hidden_dim, ctx->model.num_layers, (unsigned)blob_size);
    } else {
        ctx->model.loaded = false;
        ESP_LOGW(TAG, "Model '%s' not mapped; using rule fallback '%s'",
                 ctx->model_name, ctx->fallback ? ctx->fallback->name : "none");
    }
}

static void ctx_reset(gru_ctx_t *ctx)
{
    gru_state_reset(&ctx->state);
    ctx->synced_len = 0;
    ctx->synced_hist[0] = '\0';
    ctx->cache_len = 0;
}

static void ctx_on_char(gru_ctx_t *ctx, char ch)
{
    /* Lightweight O(1) cache append on kbd_task; zero neural math in key ISR/task. */
    char c = (char)tolower((unsigned char)ch);
    if (!((c >= 'a' && c <= 'z') || c == ' ')) {
        return;
    }
    if (ctx->cache_len >= CACHE_RING_SIZE) {
        memmove(ctx->cache_ring, ctx->cache_ring + 1, CACHE_RING_SIZE - 1);
        ctx->cache_len = CACHE_RING_SIZE - 1;
    }
    ctx->cache_ring[ctx->cache_len++] = c;
}

/*
 * Sync hidden state to `history[0..len]` using longest matching prefix so
 * continuous typing only evaluates the delta chars, while Backspace/shift
 * cleanly replays from a bounded window.
 */
static void ctx_sync_state(gru_ctx_t *ctx, const char *history, size_t len)
{
    /* Normalize into compact token-filtered slice of last GRU_SYNC_MAX_LEN chars */
    char norm[GRU_SYNC_MAX_LEN + 1];
    size_t nlen = 0;
    size_t start = (len > GRU_SYNC_MAX_LEN) ? (len - GRU_SYNC_MAX_LEN) : 0;
    for (size_t i = start; i < len; i++) {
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
        gru_state_reset(&ctx->state);
        ctx->synced_len = 0;
        ctx->synced_hist[0] = '\0';
        return;
    }

    /* Check if `norm` strictly extends `ctx->synced_hist` */
    if (ctx->synced_len > 0 && nlen >= ctx->synced_len &&
            memcmp(norm, ctx->synced_hist, ctx->synced_len) == 0) {
        for (size_t i = ctx->synced_len; i < nlen; i++) {
            gru_step(&ctx->model, &ctx->state, gru_char_to_id(norm[i]));
        }
    } else {
        /* Replay bounded recent window */
        gru_state_reset(&ctx->state);
        size_t replay_start = (nlen > GRU_REPLAY_WINDOW) ? (nlen - GRU_REPLAY_WINDOW) : 0;
        for (size_t i = replay_start; i < nlen; i++) {
            gru_step(&ctx->model, &ctx->state, gru_char_to_id(norm[i]));
#ifdef ESP_PLATFORM
            if (((i - replay_start + 1) & 15) == 0 && i + 1 < nlen) {
                vTaskDelay(1);
            }
#endif
        }
    }

    memcpy(ctx->synced_hist, norm, nlen + 1);
    ctx->synced_len = nlen;
}

/*
 * Lightweight local suffix Cache LM: if the current trailing 2..6 character
 * suffix appeared earlier in the recent session, boost the characters that
 * followed it. Helps immediately recall freshly typed identifiers or names.
 */
static void compute_cache_bonus(const gru_ctx_t *ctx, const char *history, size_t len, float *bonus)
{
    memset(bonus, 0, sizeof(float) * GRU_MAX_VOCAB);
    if (len < 2 || ctx->cache_len < 4) {
        return;
    }

    /* Find longest suffix match (length 6 down to 2) in cache excluding current tail */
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
        for (int i = 1; i < GRU_MAX_VOCAB; i++) {
            bonus[i] *= inv;
        }
    }
}

static void ctx_predict(gru_ctx_t *ctx, const char *history, size_t len, predict_result_t *out)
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

    ctx_sync_state(ctx, history, len);
    if (ctx->synced_len == 0) {
        return;
    }

    float probs[GRU_MAX_VOCAB] = {0};
    float cache_bonus[GRU_MAX_VOCAB] = {0};
    gru_predict_probs(&ctx->model, &ctx->state, probs);
    compute_cache_bonus(ctx, history, len, cache_bonus);

    const float lambda = 0.25f;
    bool has_cache = false;
    for (int i = 1; i < ctx->model.vocab_size; i++) {
        if (cache_bonus[i] > 0.0f) {
            has_cache = true;
            break;
        }
    }

    for (int i = 1; i < ctx->model.vocab_size; i++) {
        float p = has_cache ? ((1.0f - lambda) * probs[i] + lambda * cache_bonus[i]) : probs[i];
        if (p < 0.03f) {
            continue;
        }
        int score = (int)(p * 255.0f + 0.5f);
        if (score < 1) {
            score = 1;
        } else if (score > 255) {
            score = 255;
        }
        char ch = gru_id_to_char((uint8_t)i);
        if (ch != 0) {
            predict_result_add(out, ch, (uint8_t)score);
        }
    }
}

/* --- Strategy wrappers --- */
static void en_gru_init(void)  { ctx_init(&s_en_ctx); }
static void en_gru_reset(void) { ctx_reset(&s_en_ctx); }
static void en_gru_on_char(char ch) { ctx_on_char(&s_en_ctx, ch); }
static void en_gru_predict(const char *h, size_t l, predict_result_t *o) { ctx_predict(&s_en_ctx, h, l, o); }

static void zh_gru_init(void)  { ctx_init(&s_zh_ctx); }
static void zh_gru_reset(void) { ctx_reset(&s_zh_ctx); }
static void zh_gru_on_char(char ch) { ctx_on_char(&s_zh_ctx, ch); }
static void zh_gru_predict(const char *h, size_t l, predict_result_t *o) { ctx_predict(&s_zh_ctx, h, l, o); }

const predictor_strategy_t g_predictor_english_gru = {
    .name = "english_gru",
    .init = en_gru_init,
    .reset = en_gru_reset,
    .on_char = en_gru_on_char,
    .predict = en_gru_predict,
};

const predictor_strategy_t g_predictor_pinyin_gru = {
    .name = "pinyin_gru",
    .init = zh_gru_init,
    .reset = zh_gru_reset,
    .on_char = zh_gru_on_char,
    .predict = zh_gru_predict,
};
