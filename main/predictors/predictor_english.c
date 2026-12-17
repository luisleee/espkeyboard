/*
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Strategy 1 (F1): English next-character predictor.
 * Combines a compact high-frequency English/code prefix dictionary with
 * an English letter bigram fallback table.
 */
#include "predictor_strategy.h"

#include <ctype.h>
#include <string.h>

/* High-frequency English words & common coding tokens (roughly ordered by frequency). */
static const char *const s_english_words[] = {
    "the", "and", "for", "that", "with", "this", "from", "have", "not", "but",
    "what", "all", "were", "when", "your", "can", "said", "there", "use", "which",
    "their", "will", "other", "about", "out", "many", "then", "them", "these", "some",
    "would", "make", "like", "time", "just", "know", "take", "into", "year", "good",
    "could", "people", "think", "also", "back", "after", "work", "first", "well", "even",
    "want", "because", "give", "most", "only", "over", "such", "through", "where", "much",
    "before", "right", "still", "should", "world", "hello", "here", "help", "high", "home",
    "how", "now", "new", "next", "need", "number", "name", "never", "note", "null",
    "come", "code", "const", "class", "char", "check", "clear", "color", "config", "continue",
    "same", "see", "set", "show", "start", "state", "static", "string", "struct", "switch",
    "system", "size", "sleep", "space", "speed", "send", "save", "select", "shift", "short",
    "return", "read", "run", "reset", "result", "report", "really", "render", "ready", "range",
    "more", "main", "mode", "matrix", "memory", "model", "mouse", "move", "must", "might",
    "keyboard", "key", "keep", "kind", "light", "line", "list", "long", "look", "load",
    "local", "lock", "loop", "level", "left", "last", "later", "learn", "letter", "layer",
    "include", "input", "int", "import", "index", "init", "info", "idle", "item", "image",
    "open", "order", "output", "option", "offset", "object", "often", "once", "under", "update",
    "used", "user", "using", "uint", "until", "unit", "print", "printf", "public", "private",
    "predict", "press", "point", "power", "port", "place", "play", "please", "program", "project",
    "void", "value", "very", "version", "view", "valid", "vector", "video", "voice", "volume",
    "been", "being", "between", "both", "break", "buffer", "build", "button", "bright", "board",
    "define", "default", "data", "does", "done", "down", "double", "debug", "delay", "device",
    "driver", "draw", "drop", "each", "else", "enable", "end", "enum", "error", "every",
    "example", "exit", "event", "effect", "engine", "enter", "equal", "false", "file", "find",
    "flash", "float", "flush", "focus", "font", "format", "found", "frame", "free", "full",
    "function", "get", "great", "group", "green", "global", "gpio", "graph", "guide", "test",
    "than", "thank", "thing", "those", "three", "timer", "title", "today", "toggle", "token",
    "total", "touch", "track", "true", "type", "typing", "table", "task", "text", "turn",
    "while", "white", "whole", "width", "window", "word", "write", "wrong", "wait", "watch",
    "water", "way", "week", "welcome", "you", "young", "zero", "zone"
};

#define ENGLISH_WORD_COUNT (sizeof(s_english_words) / sizeof(s_english_words[0]))

/* Top-5 most frequent following letters in English for each letter 'a'..'z'. */
static const char *const s_english_bigrams[26] = {
    /* a */ "ntsrld",
    /* b */ "eulora",
    /* c */ "hoaeru",
    /* d */ "eioars",
    /* e */ "rndstx",
    /* f */ "orieau",
    /* g */ "ehroai",
    /* h */ "eaiot ",
    /* i */ "ntscol",
    /* j */ "uoeai",
    /* k */ "einas ",
    /* l */ "eialoy",
    /* m */ "eaoipu",
    /* n */ "dgtceo",
    /* o */ "nrtuwm",
    /* p */ "reoali",
    /* q */ "u",
    /* r */ "eoaiyt",
    /* s */ "tehiac",
    /* t */ "heiora",
    /* u */ "rnstlp",
    /* v */ "eioa",
    /* w */ "hiaoe",
    /* x */ "ptcie",
    /* y */ " oesia",
    /* z */ "eoai",
};

static void english_predict(const char *history, size_t len, predict_result_t *out)
{
    if (!history || len == 0 || !out) {
        return;
    }

    /* Extract trailing lowercase English word after the last space/non-alpha. */
    size_t start = len;
    while (start > 0 && isalpha((unsigned char)history[start - 1])) {
        start--;
    }
    size_t prefix_len = len - start;
    if (prefix_len == 0) {
        return;
    }

    const char *prefix = history + start;
    uint16_t letter_votes[26] = {0};
    bool exact_word_match = false;

    /* 1. Dictionary prefix matching */
    for (size_t i = 0; i < ENGLISH_WORD_COUNT; i++) {
        const char *w = s_english_words[i];
        size_t wlen = strlen(w);
        if (wlen < prefix_len) {
            continue;
        }
        if (strncmp(w, prefix, prefix_len) != 0) {
            continue;
        }
        if (wlen == prefix_len) {
            exact_word_match = true;
            continue;
        }
        char next = w[prefix_len];
        if (next >= 'a' && next <= 'z') {
            /* Higher weight for earlier (more frequent) words and longer prefix matches. */
            uint16_t freq_bonus = (uint16_t)(32 + (ENGLISH_WORD_COUNT - i) / 4);
            uint16_t len_bonus = (uint16_t)(prefix_len * 18);
            uint16_t add = (uint16_t)(freq_bonus + len_bonus);
            if (letter_votes[next - 'a'] + add > 60000) {
                letter_votes[next - 'a'] = 60000;
            } else {
                letter_votes[next - 'a'] += add;
            }
        }
    }

    /* Normalize dictionary votes into 150..250 score range */
    uint16_t max_vote = 0;
    for (int i = 0; i < 26; i++) {
        if (letter_votes[i] > max_vote) {
            max_vote = letter_votes[i];
        }
    }
    if (max_vote > 0) {
        for (int i = 0; i < 26; i++) {
            if (letter_votes[i] > 0) {
                uint8_t score = (uint8_t)(150 + ((uint32_t)letter_votes[i] * 100U) / max_vote);
                predict_result_add(out, (char)('a' + i), score);
            }
        }
    }

    if (exact_word_match) {
        predict_result_add(out, ' ', 165);
    }

    /* 2. English bigram fallback (scores 70..120 so prefix matches always win) */
    char last = (char)tolower((unsigned char)prefix[prefix_len - 1]);
    if (last >= 'a' && last <= 'z') {
        const char *nexts = s_english_bigrams[last - 'a'];
        for (size_t k = 0; nexts[k] != '\0'; k++) {
            uint8_t score = (uint8_t)(120 - k * 10);
            predict_result_add(out, nexts[k], score);
        }
    }
}

const predictor_strategy_t g_predictor_english = {
    .name = "english",
    .init = NULL,
    .reset = NULL,
    .on_char = NULL,
    .predict = english_predict,
};
