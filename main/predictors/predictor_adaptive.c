/*
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Strategy 3 (F3): Adaptive online bigram predictor (and minimal template).
 * Learns character transition frequencies from your recent input; falls back
 * to basic vowel/consonant alternation when a letter has not been seen yet.
 */
#include "predictor_strategy.h"

#include <ctype.h>
#include <stdbool.h>
#include <string.h>

static uint8_t s_bigram[26][26];
static char s_prev_char = 0;

static bool is_vowel(char ch)
{
    return ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o' || ch == 'u';
}

static void adaptive_reset(void)
{
    memset(s_bigram, 0, sizeof(s_bigram));
    s_prev_char = 0;
}

static void adaptive_on_char(char ch)
{
    char cur = (char)tolower((unsigned char)ch);
    if (cur >= 'a' && cur <= 'z') {
        if (s_prev_char >= 'a' && s_prev_char <= 'z') {
            uint8_t *cell = &s_bigram[s_prev_char - 'a'][cur - 'a'];
            if (*cell < 250) {
                (*cell)++;
            }
        }
        s_prev_char = cur;
    } else {
        s_prev_char = 0;
    }
}

static void adaptive_predict(const char *history, size_t len, predict_result_t *out)
{
    if (!history || len == 0 || !out) {
        return;
    }

    char last = (char)tolower((unsigned char)history[len - 1]);
    if (last < 'a' || last > 'z') {
        return;
    }

    const uint8_t *row = s_bigram[last - 'a'];
    uint8_t max_cnt = 0;
    for (int i = 0; i < 26; i++) {
        if (row[i] > max_cnt) {
            max_cnt = row[i];
        }
    }

    if (max_cnt > 0) {
        for (int i = 0; i < 26; i++) {
            if (row[i] > 0) {
                uint8_t score = (uint8_t)(120 + ((uint32_t)row[i] * 130U) / max_cnt);
                predict_result_add(out, (char)('a' + i), score);
            }
        }
        return;
    }

    /* Cold-start fallback: simple consonant/vowel alternation rule */
    const char *fallback = is_vowel(last) ? "ntsrld" : "eaoiu";
    for (size_t k = 0; fallback[k] != '\0'; k++) {
        predict_result_add(out, fallback[k], (uint8_t)(110 - k * 10));
    }
}

const predictor_strategy_t g_predictor_adaptive = {
    .name = "adaptive",
    .init = adaptive_reset,
    .reset = adaptive_reset,
    .on_char = adaptive_on_char,
    .predict = adaptive_predict,
};
