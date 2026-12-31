/*
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Dual-core Input Prediction Engine:
 *   - Core 0 (kbd_task / light_progress_task): key buffering, mode/timer state,
 *     and 100Hz non-blocking LED rendering. Never runs ML inference or holds
 *     s_lock for more than a few microseconds.
 *   - Core 1 (predict_worker): sole owner of all mutable strategy state
 *     (KV-Cache, GRU hidden state, local suffix Cache LM). Runs speculative
 *     background inference while in Prediction Mode so candidates light up
 *     with ~0ms extra delay once the user pauses.
 */
#include "predict_engine.h"

#include <string.h>
#include "sdkconfig.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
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

#define PREDICT_WORKER_STACK_SIZE 6144
#define PREDICT_WORKER_PRIORITY   3
#define EVT_RING_SIZE             256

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

enum {
    EVT_CHAR = 1,
    EVT_RESET_ALL = 2,
};

typedef struct {
    uint8_t type;
    char ch;
} pending_evt_t;

static SemaphoreHandle_t s_lock = NULL;
static TaskHandle_t s_worker_task = NULL;
static uint8_t s_kc_to_led[256];

/* Shared metadata protected by short s_lock (< 2us) */
static char s_history[CONFIG_KEYBOARD_PREDICT_BUFFER_SIZE + 1];
static size_t s_history_len = 0;
static uint8_t s_active_idx = 0;
static uint32_t s_idle_ms = CONFIG_KEYBOARD_PREDICT_IDLE_MS;

static uint64_t s_last_input_us = 0;
static uint64_t s_clear_flash_until_us = 0;
static bool s_has_activity = false;
static bool s_mode_active = false;

static uint32_t s_gen = 1;
static uint32_t s_worker_done_gen = 0;

static bool s_result_ready = false;
static bool s_result_logged = false;
static uint32_t s_result_gen = 0;
static uint8_t s_result_idx = 0;
static int64_t s_result_infer_us = 0;
static int8_t s_result_core = -1;
static predict_result_t s_result = {0};

static pending_evt_t s_evt_ring[EVT_RING_SIZE];
static size_t s_evt_head = 0;
static size_t s_evt_count = 0;

static void evt_ring_push_locked(uint8_t type, char ch)
{
    if (s_evt_count >= EVT_RING_SIZE) {
        s_evt_head = (s_evt_head + 1) % EVT_RING_SIZE;
        s_evt_count--;
    }
    size_t tail = (s_evt_head + s_evt_count) % EVT_RING_SIZE;
    s_evt_ring[tail].type = type;
    s_evt_ring[tail].ch = ch;
    s_evt_count++;
}

static size_t evt_ring_drain_locked(pending_evt_t *dst, size_t max_items)
{
    size_t n = (s_evt_count < max_items) ? s_evt_count : max_items;
    for (size_t i = 0; i < n; i++) {
        dst[i] = s_evt_ring[(s_evt_head + i) % EVT_RING_SIZE];
    }
    s_evt_head = (s_evt_head + n) % EVT_RING_SIZE;
    s_evt_count -= n;
    return n;
}

static inline void wake_worker(void)
{
    if (s_worker_task) {
        xTaskNotifyGive(s_worker_task);
    }
}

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

/* Dedicated Core 1 worker: sole mutator of strategy state & neural inference */
static void predict_worker_task(void *arg)
{
    (void)arg;
    const BaseType_t core_id = xPortGetCoreID();
    ESP_LOGI(TAG, "predict_worker started on core %d", (int)core_id);

    static pending_evt_t local_evts[EVT_RING_SIZE];
    char job_hist[CONFIG_KEYBOARD_PREDICT_BUFFER_SIZE + 1];

    while (1) {
        size_t evt_count = 0;
        bool run_job = false;
        uint8_t job_idx = 0;
        uint32_t job_gen = 0;
        size_t job_len = 0;

        xSemaphoreTake(s_lock, portMAX_DELAY);
        evt_count = evt_ring_drain_locked(local_evts, EVT_RING_SIZE);
        if (s_mode_active && s_has_activity && s_worker_done_gen != s_gen) {
            run_job = true;
            job_idx = s_active_idx;
            job_gen = s_gen;
            job_len = s_history_len;
            memcpy(job_hist, s_history, job_len + 1);
        }
        xSemaphoreGive(s_lock);

        if (evt_count == 0 && !run_job) {
            ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
            continue;
        }

        /* 1. Apply deferred resets and char updates in exact order on Core 1 */
        for (size_t i = 0; i < evt_count; i++) {
            if (local_evts[i].type == EVT_RESET_ALL) {
                for (size_t s = 0; s < STRATEGY_COUNT; s++) {
                    if (s_strategies[s] && s_strategies[s]->reset) {
                        s_strategies[s]->reset();
                    }
                }
            } else if (local_evts[i].type == EVT_CHAR) {
                for (size_t s = 0; s < STRATEGY_COUNT; s++) {
                    if (s_strategies[s] && s_strategies[s]->on_char) {
                        s_strategies[s]->on_char(local_evts[i].ch);
                    }
                }
            }
        }

        /* 2. Run neural/rule inference lock-free on Core 1 */
        if (run_job) {
            predict_result_t local_result = {0};
            const predictor_strategy_t *strat = s_strategies[job_idx];
            int64_t t0 = esp_timer_get_time();
            if (strat && strat->predict) {
                strat->predict(job_hist, job_len, &local_result);
            }
            int64_t dt_us = esp_timer_get_time() - t0;

            xSemaphoreTake(s_lock, portMAX_DELAY);
            s_worker_done_gen = job_gen;
            if (job_gen == s_gen && job_idx == s_active_idx) {
                s_result = local_result;
                s_result_gen = job_gen;
                s_result_idx = job_idx;
                s_result_infer_us = dt_us;
                s_result_core = (int8_t)core_id;
                s_result_ready = true;
                s_result_logged = false;
            }
            xSemaphoreGive(s_lock);
        }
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
    s_mode_active = false;
    s_gen = 1;
    s_worker_done_gen = 0;
    s_result_ready = false;
    s_result_logged = false;
    s_evt_head = 0;
    s_evt_count = 0;
    memset(&s_result, 0, sizeof(s_result));

    for (size_t i = 0; i < STRATEGY_COUNT; i++) {
        if (s_strategies[i] && s_strategies[i]->init) {
            s_strategies[i]->init();
        }
    }

    if (!s_worker_task) {
        BaseType_t worker_core = (portNUM_PROCESSORS > 1) ? 1 : 0;
        BaseType_t ok = xTaskCreatePinnedToCore(
            predict_worker_task,
            "predict_worker",
            PREDICT_WORKER_STACK_SIZE,
            NULL,
            PREDICT_WORKER_PRIORITY,
            &s_worker_task,
            worker_core);
        if (ok != pdPASS) {
            ESP_LOGE(TAG, "Failed to create predict_worker on core %d", (int)worker_core);
        }
    }

    ESP_LOGI(TAG, "init ok: active=%u (%s), idle=%lums, buf=%d, worker_core=%d",
             s_active_idx, s_strategies[s_active_idx]->name,
             (unsigned long)s_idle_ms, CONFIG_KEYBOARD_PREDICT_BUFFER_SIZE,
             (portNUM_PROCESSORS > 1) ? 1 : 0);
}

void predict_engine_on_enter_mode(void)
{
    bool need_wake = false;
    if (s_lock) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }
    s_mode_active = true;
    s_last_input_us = esp_timer_get_time();
    s_has_activity = (s_history_len > 0);
    s_gen++;
    s_result_ready = false;
    s_result_logged = false;
    memset(&s_result, 0, sizeof(s_result));
    need_wake = (s_has_activity || s_evt_count > 0);
    if (s_lock) {
        xSemaphoreGive(s_lock);
    }
    if (need_wake) {
        wake_worker();
    }
}

void predict_engine_on_exit_mode(void)
{
    if (s_lock) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }
    s_mode_active = false;
    s_result_ready = false;
    s_result_logged = false;
    memset(&s_result, 0, sizeof(s_result));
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

    bool need_wake = false;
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
            evt_ring_push_locked(EVT_CHAR, ch);
            updated = true;
        }
    }

    if (updated) {
        s_last_input_us = esp_timer_get_time();
        s_has_activity = (s_history_len > 0);
        s_gen++;
        s_result_ready = false;
        s_result_logged = false;
        memset(&s_result, 0, sizeof(s_result));
        need_wake = (s_mode_active && s_has_activity);
    }

    if (s_lock) {
        xSemaphoreGive(s_lock);
    }
    if (need_wake) {
        wake_worker();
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
    s_gen++;
    s_result_ready = false;
    s_result_logged = false;
    memset(&s_result, 0, sizeof(s_result));
    s_last_input_us = esp_timer_get_time();
    s_clear_flash_until_us = s_last_input_us + 250000ULL;
    evt_ring_push_locked(EVT_RESET_ALL, 0);
    if (s_lock) {
        xSemaphoreGive(s_lock);
    }

    wake_worker();
    ESP_LOGI(TAG, "history cleared");
}

uint8_t predict_engine_select_strategy(uint8_t index)
{
    bool need_wake = false;
    uint8_t current = 0;
    const char *name = NULL;

    if (s_lock) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }
    if (index < STRATEGY_COUNT) {
        s_active_idx = index;
        s_gen++;
        s_result_ready = false;
        s_result_logged = false;
        memset(&s_result, 0, sizeof(s_result));
        need_wake = (s_mode_active && s_has_activity);
        name = s_strategies[s_active_idx]->name;
    }
    current = s_active_idx;
    if (s_lock) {
        xSemaphoreGive(s_lock);
    }

    if (name) {
        ESP_LOGI(TAG, "strategy -> %u (%s)", current, name);
    }
    if (need_wake) {
        wake_worker();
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
    bool need_wake = false;
    bool do_log = false;
    int64_t log_infer_us = 0;
    int8_t log_core = -1;
    const char *log_name = NULL;
    char log_buf[CONFIG_KEYBOARD_PREDICT_BUFFER_SIZE + 1] = {0};
    predict_result_t result_copy = {0};

    if (s_lock) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }
    active_idx = s_active_idx;
    show_clear_flash = (now_us < s_clear_flash_until_us);

    if (s_has_activity &&
            (now_us - s_last_input_us >= (uint64_t)s_idle_ms * 1000ULL)) {
        if (s_result_ready && s_result_gen == s_gen && s_result_idx == s_active_idx) {
            result_copy = s_result;
            show_predictions = (result_copy.count > 0);
            if (!s_result_logged) {
                s_result_logged = true;
                do_log = true;
                log_infer_us = s_result_infer_us;
                log_core = s_result_core;
                log_name = s_strategies[s_active_idx]->name;
                memcpy(log_buf, s_history, s_history_len + 1);
            }
        } else if (s_worker_done_gen != s_gen) {
            need_wake = true;
        }
    }
    if (s_lock) {
        xSemaphoreGive(s_lock);
    }

    if (need_wake) {
        wake_worker();
    }

    if (do_log && log_name) {
        if (result_copy.count > 0) {
            char cand_str[PREDICT_MAX_CANDIDATES * 3 + 1] = {0};
            size_t pos = 0;
            for (size_t i = 0; i < result_copy.count && pos + 3 < sizeof(cand_str); i++) {
                if (i > 0) {
                    cand_str[pos++] = ',';
                }
                cand_str[pos++] = (result_copy.items[i].ch == ' ') ? '_' : result_copy.items[i].ch;
            }
            ESP_LOGI(TAG, "[%s] core=%d buf=\"%s\" -> [%s] (%.1fms)",
                     log_name, (int)log_core, log_buf, cand_str,
                     (float)log_infer_us / 1000.0f);
        } else {
            ESP_LOGI(TAG, "[%s] core=%d buf=\"%s\" -> [gated] (%.1fms)",
                     log_name, (int)log_core, log_buf,
                     (float)log_infer_us / 1000.0f);
        }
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
