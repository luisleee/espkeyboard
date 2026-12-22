/*
 * SPDX-License-Identifier: GPL-3.0-only
 */
#include "predict_engine.h"

#include <string.h>
#include "sdkconfig.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "bsp/keycodes.h"
#include "bsp/keymap.h"
#include "rgb_matrix.h"

static const char *TAG = "predict_engine";

#ifndef CONFIG_KEYBOARD_PREDICT_IDLE_MS
#define CONFIG_KEYBOARD_PREDICT_IDLE_MS 700
#endif

#ifndef CONFIG_KEYBOARD_PREDICT_BUFFER_SIZE
#define CONFIG_KEYBOARD_PREDICT_BUFFER_SIZE 64
#endif

/* Registered strategies: F1..F5 white LEDs */
extern const predictor_strategy_t g_predictor_english_gru;
extern const predictor_strategy_t g_predictor_pinyin_gru;
extern const predictor_strategy_t g_predictor_pinyin_tf;
extern const predictor_strategy_t g_predictor_pinyin_tf_med;
extern const predictor_strategy_t g_predictor_english_tf_med;

static const predictor_strategy_t *const s_strategies[] = {
    &g_predictor_english_gru,
    &g_predictor_pinyin_gru,
    &g_predictor_pinyin_tf,
    &g_predictor_pinyin_tf_med,
    &g_predictor_english_tf_med,
};

#define STRATEGY_COUNT (sizeof(s_strategies) / sizeof(s_strategies[0]))

static const uint16_t s_indicator_keycodes[5] = {
    KC_F1,
    KC_F2,
    KC_F3,
    KC_F4,
    KC_F5,
};

/* HID modifier bits (Ctrl/Shift/Alt/GUI, L/R) */
#define MOD_BIT_LCTRL   (1U << 0)
#define MOD_BIT_LSHIFT  (1U << 1)
#define MOD_BIT_LALT    (1U << 2)
#define MOD_BIT_LGUI    (1U << 3)
#define MOD_BIT_RCTRL   (1U << 4)
#define MOD_BIT_RSHIFT  (1U << 5)
#define MOD_BIT_RALT    (1U << 6)
#define MOD_BIT_RGUI    (1U << 7)
#define MOD_NON_SHIFT   (MOD_BIT_LCTRL | MOD_BIT_LALT | MOD_BIT_LGUI | MOD_BIT_RCTRL | MOD_BIT_RALT | MOD_BIT_RGUI)

static SemaphoreHandle_t s_lock = NULL;
static uint8_t s_kc_to_led[256];

static char s_history[CONFIG_KEYBOARD_PREDICT_BUFFER_SIZE + 1];
static size_t s_history_len = 0;
static uint8_t s_active_idx = 0;
static uint32_t s_idle_ms = CONFIG_KEYBOARD_PREDICT_IDLE_MS;

static uint64_t s_last_input_us = 0;
static uint64_t s_clear_flash_until_us = 0;
static bool s_has_activity = false;
static bool s_prediction_ready = false;
static predict_result_t s_result = {0};

static void build_keycode_led_lut(void)
{
    memset(s_kc_to_led, NO_LED, sizeof(s_kc_to_led));
    for (int r = 0; r < KBD_ROW_NUM; r++) {
        for (int c = 0; c < KBD_COL_NUM; c++) {
            uint16_t kc = keymaps[0][r][c];
            uint8_t led = g_led_config.matrix_co[r][c];
            if (kc < 256 && led != NO_LED) {
                s_kc_to_led[kc] = led;
            }
        }
    }
}

static uint8_t ascii_to_led(char ch)
{
    if (ch >= 'a' && ch <= 'z') {
        return s_kc_to_led[KC_A + (ch - 'a')];
    }
    if (ch >= 'A' && ch <= 'Z') {
        return s_kc_to_led[KC_A + (ch - 'A')];
    }
    if (ch >= '1' && ch <= '9') {
        return s_kc_to_led[KC_1 + (ch - '1')];
    }
    switch (ch) {
    case '0':  return s_kc_to_led[KC_0];
    case ' ':  return s_kc_to_led[KC_SPC];
    case '-':  return s_kc_to_led[KC_MINS];
    case '=':  return s_kc_to_led[KC_EQL];
    case '[':  return s_kc_to_led[KC_LBRC];
    case ']':  return s_kc_to_led[KC_RBRC];
    case '\\': return s_kc_to_led[KC_BSLS];
    case ';':  return s_kc_to_led[KC_SCLN];
    case '\'': return s_kc_to_led[KC_QUOT];
    case ',':  return s_kc_to_led[KC_COMMA];
    case '.':  return s_kc_to_led[KC_DOT];
    case '/':  return s_kc_to_led[KC_SLSH];
    case '`':  return s_kc_to_led[KC_GRV];
    default:   return NO_LED;
    }
}

static char keycode_to_char(uint16_t kc)
{
    if (kc >= KC_A && kc <= KC_Z) {
        return (char)('a' + (kc - KC_A));
    }
    if (kc >= KC_1 && kc <= KC_9) {
        return (char)('1' + (kc - KC_1));
    }
    switch (kc) {
    case KC_0:
        return '0';
    case KC_SPC:
    case KC_ENT:
    case KC_TAB:
    case KC_COMMA:
    case KC_DOT:
    case KC_SCLN:
    case KC_QUOT:
    case KC_SLSH:
    case KC_MINS:
    case KC_EQL:
    case KC_LBRC:
    case KC_RBRC:
    case KC_BSLS:
        return ' ';
    default:
        return 0;
    }
}

static void history_push_locked(char ch)
{
    if (ch == ' ' && (s_history_len == 0 || s_history[s_history_len - 1] == ' ')) {
        return;
    }
    if (s_history_len >= CONFIG_KEYBOARD_PREDICT_BUFFER_SIZE) {
        memmove(s_history, s_history + 1, CONFIG_KEYBOARD_PREDICT_BUFFER_SIZE - 1);
        s_history_len = CONFIG_KEYBOARD_PREDICT_BUFFER_SIZE - 1;
    }
    s_history[s_history_len++] = ch;
    s_history[s_history_len] = '\0';
}

static void recompute_predictions_locked(void)
{
    memset(&s_result, 0, sizeof(s_result));
    const predictor_strategy_t *strat = s_strategies[s_active_idx];
    if (strat && strat->predict) {
        strat->predict(s_history, s_history_len, &s_result);
    }
    s_prediction_ready = true;

    if (s_result.count > 0) {
        char cand_str[PREDICT_MAX_CANDIDATES * 3 + 1] = {0};
        size_t pos = 0;
        for (size_t i = 0; i < s_result.count && pos + 3 < sizeof(cand_str); i++) {
            if (i > 0) {
                cand_str[pos++] = ',';
            }
            cand_str[pos++] = (s_result.items[i].ch == ' ') ? '_' : s_result.items[i].ch;
        }
        ESP_LOGI(TAG, "[%s] buf=\"%s\" -> [%s]", strat->name, s_history, cand_str);
    }
}

void predict_engine_init(uint8_t initial_predictor)
{
    if (!s_lock) {
        s_lock = xSemaphoreCreateMutex();
    }
    build_keycode_led_lut();

    s_active_idx = (initial_predictor < STRATEGY_COUNT) ? initial_predictor : 0;
    s_history_len = 0;
    s_history[0] = '\0';
    s_last_input_us = esp_timer_get_time();
    s_has_activity = false;
    s_prediction_ready = false;
    memset(&s_result, 0, sizeof(s_result));

    for (size_t i = 0; i < STRATEGY_COUNT; i++) {
        if (s_strategies[i] && s_strategies[i]->init) {
            s_strategies[i]->init();
        }
    }

    ESP_LOGI(TAG, "init ok: active=%u (%s), idle=%lums, buf=%d",
             s_active_idx, s_strategies[s_active_idx]->name,
             (unsigned long)s_idle_ms, CONFIG_KEYBOARD_PREDICT_BUFFER_SIZE);
}

void predict_engine_on_enter_mode(void)
{
    if (s_lock) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }
    s_last_input_us = esp_timer_get_time();
    s_prediction_ready = false;
    memset(&s_result, 0, sizeof(s_result));
    s_has_activity = (s_history_len > 0);
    if (s_lock) {
        xSemaphoreGive(s_lock);
    }
}

void predict_engine_on_key_press(uint16_t kc, uint8_t modifier)
{
    /* Ignore host shortcuts like Ctrl+C / Alt+Tab / Win+R. */
    if (modifier & MOD_NON_SHIFT) {
        return;
    }

    if (s_lock) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }

    bool updated = false;
    if (kc == KC_BSPC) {
        if (s_history_len > 0) {
            s_history[--s_history_len] = '\0';
        }
        updated = true;
    } else {
        char ch = keycode_to_char(kc);
        if (ch != 0) {
            history_push_locked(ch);
            for (size_t i = 0; i < STRATEGY_COUNT; i++) {
                if (s_strategies[i] && s_strategies[i]->on_char) {
                    s_strategies[i]->on_char(ch);
                }
            }
            updated = true;
        }
    }

    if (updated) {
        s_last_input_us = esp_timer_get_time();
        s_has_activity = (s_history_len > 0);
        s_prediction_ready = false;
        memset(&s_result, 0, sizeof(s_result));
    }

    if (s_lock) {
        xSemaphoreGive(s_lock);
    }
}

void predict_engine_clear_history(void)
{
    if (s_lock) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }
    s_history_len = 0;
    s_history[0] = '\0';
    s_has_activity = false;
    s_prediction_ready = false;
    memset(&s_result, 0, sizeof(s_result));
    s_last_input_us = esp_timer_get_time();
    s_clear_flash_until_us = s_last_input_us + 250000ULL;

    if (s_strategies[s_active_idx] && s_strategies[s_active_idx]->reset) {
        s_strategies[s_active_idx]->reset();
    }
    ESP_LOGI(TAG, "history cleared");
    if (s_lock) {
        xSemaphoreGive(s_lock);
    }
}

uint8_t predict_engine_select_strategy(uint8_t index)
{
    if (s_lock) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }
    if (index < STRATEGY_COUNT) {
        s_active_idx = index;
        ESP_LOGI(TAG, "strategy -> %u (%s)", s_active_idx, s_strategies[s_active_idx]->name);
        if (s_prediction_ready && s_has_activity) {
            recompute_predictions_locked();
        }
    }
    uint8_t current = s_active_idx;
    if (s_lock) {
        xSemaphoreGive(s_lock);
    }
    return current;
}

uint8_t predict_engine_next_strategy(void)
{
    uint8_t next = (uint8_t)((predict_engine_get_strategy_index() + 1) % STRATEGY_COUNT);
    return predict_engine_select_strategy(next);
}

uint8_t predict_engine_get_strategy_index(void)
{
    return s_active_idx;
}

size_t predict_engine_get_strategy_count(void)
{
    return STRATEGY_COUNT;
}

const char *predict_engine_get_strategy_name(void)
{
    return s_strategies[s_active_idx]->name;
}

void predict_engine_set_idle_ms(uint32_t idle_ms)
{
    if (s_lock) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }
    s_idle_ms = idle_ms;
    if (s_lock) {
        xSemaphoreGive(s_lock);
    }
}

uint32_t predict_engine_get_idle_ms(void)
{
    return s_idle_ms;
}

void predict_engine_render(void)
{
    uint64_t now_us = esp_timer_get_time();

    uint8_t active_idx = 0;
    bool show_predictions = false;
    bool show_clear_flash = false;
    predict_result_t result_copy = {0};

    if (s_lock) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }
    if (s_has_activity && !s_prediction_ready &&
            (now_us - s_last_input_us >= (uint64_t)s_idle_ms * 1000ULL)) {
        recompute_predictions_locked();
    }
    active_idx = s_active_idx;
    show_predictions = s_prediction_ready && (s_result.count > 0);
    show_clear_flash = (now_us < s_clear_flash_until_us);
    if (show_predictions) {
        result_copy = s_result;
    }
    if (s_lock) {
        xSemaphoreGive(s_lock);
    }

    uint8_t base_val = rgb_matrix_get_val();
    if (base_val < 24) {
        base_val = 24;
    }

    /* Clear canvas first */
    rgb_matrix_set_color_all(0, 0, 0);

    /* 1. Highlight predicted keys (ranked by confidence) */
    if (show_predictions) {
        for (size_t i = 0; i < result_copy.count; i++) {
            uint8_t led = ascii_to_led(result_copy.items[i].ch);
            if (led == NO_LED) {
                continue;
            }
            HSV hsv;
            if (i == 0) {
                /* Top-1: bright emerald/green */
                hsv = (HSV) { 95, 255, base_val };
            } else if (i == 1) {
                /* Top-2: bright cyan */
                hsv = (HSV) { 135, 255, (uint8_t)((base_val * 3) / 4) };
            } else if (i == 2) {
                /* Top-3: sky blue */
                hsv = (HSV) { 160, 255, (uint8_t)((base_val * 3) / 5) };
            } else {
                /* Lower rank: soft blue/indigo */
                hsv = (HSV) { 180, 255, (uint8_t)(base_val / 2) };
            }
            RGB rgb = hsv_to_rgb(hsv);
            rgb_matrix_set_color(led, rgb.r, rgb.g, rgb.b);
        }
    }

    /* 2. Brief confirmation flash on Backspace when history is cleared */
    if (show_clear_flash && s_kc_to_led[KC_BSPC] != NO_LED) {
        rgb_matrix_set_color(s_kc_to_led[KC_BSPC], base_val, (uint8_t)(base_val / 4), 0);
    }

    /* 3. Mode indicator: Esc key rendered as flowing rainbow */
    if (s_kc_to_led[KC_ESC] != NO_LED) {
        HSV esc_hsv = { (uint8_t)((now_us / 15000ULL) & 0xFF), 255, base_val };
        RGB esc_rgb = hsv_to_rgb(esc_hsv);
        rgb_matrix_set_color(s_kc_to_led[KC_ESC], esc_rgb.r, esc_rgb.g, esc_rgb.b);
    }

    /* 4. Predictor indicator: F1..F5 white LED */
    if (active_idx < (sizeof(s_indicator_keycodes) / sizeof(s_indicator_keycodes[0]))) {
        uint8_t ind_led = s_kc_to_led[s_indicator_keycodes[active_idx]];
        if (ind_led != NO_LED) {
            rgb_matrix_set_color(ind_led, base_val, base_val, base_val);
        }
    }

    rgb_matrix_driver.flush();
}
