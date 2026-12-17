/*
 * SPDX-License-Identifier: GPL-3.0-only
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Maximum number of predicted next-key candidates returned per query. */
#define PREDICT_MAX_CANDIDATES 6

typedef struct {
    char ch;        /**< Predicted ASCII key ('a'..'z', ' ', etc.) */
    uint8_t score;  /**< Relative confidence / priority (1..255, higher is more likely) */
} predict_candidate_t;

typedef struct {
    predict_candidate_t items[PREDICT_MAX_CANDIDATES];
    size_t count;
} predict_result_t;

/**
 * @brief Pluggable prediction strategy interface.
 *
 * Implement this struct in a separate strategy module and register a pointer
 * to it in predict_engine.c to add or swap prediction algorithms without
 * touching keyboard scanning, buffering, timing, or LED rendering code.
 */
typedef struct {
    const char *name;
    void (*init)(void);
    void (*reset)(void);
    void (*on_char)(char ch);
    void (*predict)(const char *history, size_t len, predict_result_t *out);
} predictor_strategy_t;

/**
 * @brief Helper to insert or update a candidate in descending score order.
 */
static inline void predict_result_add(predict_result_t *out, char ch, uint8_t score)
{
    if (!out || score == 0) {
        return;
    }

    /* Update existing entry if character already present. */
    for (size_t i = 0; i < out->count; i++) {
        if (out->items[i].ch == ch) {
            if (score > out->items[i].score) {
                out->items[i].score = score;
                while (i > 0 && out->items[i].score > out->items[i - 1].score) {
                    predict_candidate_t tmp = out->items[i - 1];
                    out->items[i - 1] = out->items[i];
                    out->items[i] = tmp;
                    i--;
                }
            }
            return;
        }
    }

    /* Insert into sorted list if room available or score beats the lowest entry. */
    if (out->count < PREDICT_MAX_CANDIDATES) {
        size_t pos = out->count++;
        out->items[pos].ch = ch;
        out->items[pos].score = score;
        while (pos > 0 && out->items[pos].score > out->items[pos - 1].score) {
            predict_candidate_t tmp = out->items[pos - 1];
            out->items[pos - 1] = out->items[pos];
            out->items[pos] = tmp;
            pos--;
        }
    } else if (score > out->items[PREDICT_MAX_CANDIDATES - 1].score) {
        size_t pos = PREDICT_MAX_CANDIDATES - 1;
        out->items[pos].ch = ch;
        out->items[pos].score = score;
        while (pos > 0 && out->items[pos].score > out->items[pos - 1].score) {
            predict_candidate_t tmp = out->items[pos - 1];
            out->items[pos - 1] = out->items[pos];
            out->items[pos] = tmp;
            pos--;
        }
    }
}

#ifdef __cplusplus
}
#endif
