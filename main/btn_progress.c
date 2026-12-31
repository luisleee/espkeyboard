/*
 * SPDX-FileCopyrightText: 2024-2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdbool.h>
#include <string.h>
#include "sdkconfig.h"
#include "btn_progress.h"
#include "tinyusb_hid.h"
#include "bsp/keycodes.h"
#include "bsp/keymap.h"
#include "usb_descriptors.h"
#include "rgb_matrix.h"
#include "pixel.h"
#include "predict_engine.h"
#include "settings.h"
#include "esp_log.h"
#include "bsp/esp-bsp.h"

static const char *TAG = "btn_progress";

static light_type_t light_type = RGB_MATRIX;
static backlight_mode_t s_backlight_mode = BACKLIGHT_MODE_NORMAL;
static bool s_prev_pressed[KBD_ROW_NUM][KBD_COL_NUM] = {{false}};

#define HSV_MAX 18
static uint8_t hsv_index = 0;
static uint8_t hsv_color[HSV_MAX][3] = {
    {132, 102, 255}, // HSV_AZURE
    {170, 255, 255}, // HSV_BLUE
    {64,  255, 255}, // HSV_CHARTREUSE
    {11,  176, 255}, // HSV_CORAL
    {128, 255, 255}, // HSV_CYAN
    {36,  255, 255}, // HSV_GOLD
    {30,  218, 218}, // HSV_GOLDENROD
    {85,  255, 255}, // HSV_GREEN
    {213, 255, 255}, // HSV_MAGENTA
    {21,  255, 255}, // HSV_ORANGE
    {234, 128, 255}, // HSV_PINK
    {191, 255, 255}, // HSV_PURPLE
    {0,   255, 255}, // HSV_RED
    {106, 255, 255}, // HSV_SPRINGGREEN
    {128, 255, 128}, // HSV_TEAL
    {123, 90,  112}, // HSV_TURQUOISE
    {0,   0,   255}, // HSV_WHITE
    {43,  255, 255}, // HSV_YELLOW
};

static void apply_backlight_mode(backlight_mode_t mode)
{
    backlight_mode_t prev_mode = s_backlight_mode;
    s_backlight_mode = mode;
    if (prev_mode == BACKLIGHT_MODE_PREDICT && mode != BACKLIGHT_MODE_PREDICT) {
        predict_engine_on_exit_mode();
    }
    switch (mode) {
    case BACKLIGHT_MODE_NORMAL:
        ESP_LOGI(TAG, "backlight mode -> NORMAL");
        rgb_matrix_enable();
        bsp_ws2812_enable(true);
        break;
    case BACKLIGHT_MODE_PREDICT:
        ESP_LOGI(TAG, "backlight mode -> PREDICT (%s)", predict_engine_get_strategy_name());
        rgb_matrix_enable_noeeprom();
        bsp_ws2812_enable(true);
        predict_engine_on_enter_mode();
        break;
    case BACKLIGHT_MODE_OFF:
    default:
        ESP_LOGI(TAG, "backlight mode -> OFF");
        rgb_matrix_disable();
        bsp_ws2812_clear();
        bsp_ws2812_enable(false);
        break;
    }
}

void btn_progress(keyboard_btn_report_t kbd_report)
{
    static uint8_t layer = 0;
    uint8_t mo_action_layer = layer;
    uint8_t keycode[120] = {0};
    uint8_t keynum = 0;
    uint8_t modify = 0;
    hid_report_t kbd_hid_report = {0};
    hid_report_t consumer_report = {0};
    bool if_consumer_report = false;
    bool release_consumer_report = false;
    bool curr_pressed[KBD_ROW_NUM][KBD_COL_NUM] = {{false}};
    sys_param_t *sys_param = settings_get_parameter();

    /* First pass: collect current matrix state, momentary layer, and modifiers */
    for (int i = 0; i < kbd_report.key_pressed_num; i++) {
        uint8_t row = kbd_report.key_data[i].output_index;
        uint8_t col = kbd_report.key_data[i].input_index;
        if (row < KBD_ROW_NUM && col < KBD_COL_NUM) {
            curr_pressed[row][col] = true;
            uint16_t kc0 = keymaps[layer][row][col];
            if (kc0 >= QK_MOMENTARY && kc0 <= QK_MOMENTARY_MAX) {
                mo_action_layer = QK_MOMENTARY_GET_LAYER(kc0);
            } else if (kc0 >= HID_KEY_CONTROL_LEFT && kc0 <= HID_KEY_GUI_RIGHT) {
                modify |= 1U << (kc0 - HID_KEY_CONTROL_LEFT);
            }
        }
    }

    /* Second pass: dispatch keys */
    for (int i = 0; i < kbd_report.key_pressed_num; i++) {
        uint8_t row = kbd_report.key_data[i].output_index;
        uint8_t col = kbd_report.key_data[i].input_index;
        if (row >= KBD_ROW_NUM || col >= KBD_COL_NUM) {
            continue;
        }
        bool is_new_press = !s_prev_pressed[row][col];
        uint16_t kc = keymaps[mo_action_layer][row][col];

        switch (kc) {
        case QK_MOMENTARY ... QK_MOMENTARY_MAX:
        case HID_KEY_CONTROL_LEFT ... HID_KEY_GUI_RIGHT:
            continue;

        /*!< Change to win11 light or local light */
        case KC_NUM_LOCK:
            if (is_new_press) {
                light_type = (light_type == RGB_MATRIX) ? LAMP_ARRAY_MATRIX : RGB_MATRIX;
                sys_param->light_type = light_type;
                settings_write_parameter_to_nvs();
            }
            break;

        case KC_KB_MUTE:
            consumer_report.consumer_report.keycode = HID_USAGE_CONSUMER_MUTE;
            if_consumer_report = true;
            break;
        case KC_KB_VOLUME_UP:
            consumer_report.consumer_report.keycode = HID_USAGE_CONSUMER_VOLUME_INCREMENT;
            if_consumer_report = true;
            break;
        case KC_KB_VOLUME_DOWN:
            consumer_report.consumer_report.keycode = HID_USAGE_CONSUMER_VOLUME_DECREMENT;
            if_consumer_report = true;
            break;

        case QK_BACKLIGHT_UP:
            if (is_new_press) {
                rgb_matrix_increase_val();
            }
            break;

        case QK_BACKLIGHT_DOWN:
            if (is_new_press) {
                rgb_matrix_decrease_val();
            }
            break;

        case RGB_SPD:
            if (is_new_press) {
                rgb_matrix_decrease_speed();
            }
            break;

        case RGB_SPI:
            if (is_new_press) {
                rgb_matrix_increase_speed();
            }
            break;

        case QK_BACKLIGHT_TOGGLE:
            if (is_new_press) {
                backlight_mode_t next_mode = (backlight_mode_t)((s_backlight_mode + 1) % BACKLIGHT_MODE_MAX);
                apply_backlight_mode(next_mode);
                sys_param->backlight_mode = next_mode;
                settings_write_parameter_to_nvs();
            }
            break;

        case RGB_MODE_FORWARD:
            if (is_new_press && s_backlight_mode == BACKLIGHT_MODE_NORMAL) {
                uint16_t index = (rgb_matrix_get_mode() + 1) % RGB_MATRIX_EFFECT_MAX;
                rgb_matrix_mode(index);
            }
            break;

        case RGB_MODE_REVERSE:
            if (is_new_press && s_backlight_mode == BACKLIGHT_MODE_NORMAL) {
                uint16_t index = rgb_matrix_get_mode() - 1;
                if (index < 1) {
                    index = RGB_MATRIX_EFFECT_MAX - 1;
                }
                rgb_matrix_mode(index);
            }
            break;

        case RGB_TOG:
            if (is_new_press && s_backlight_mode == BACKLIGHT_MODE_NORMAL) {
                uint8_t val = rgb_matrix_get_val();
                if (val == 0) {
                    val = 100;
                }
                rgb_matrix_sethsv(hsv_color[hsv_index][0], hsv_color[hsv_index][1], val);
                hsv_index = (hsv_index + 1) % HSV_MAX;
            }
            break;

        case KBD_KC_PREDICT_CLEAR:
            if (is_new_press) {
                predict_engine_clear_history();
            }
            break;

        case KBD_KC_PREDICT_NEXT:
            if (is_new_press) {
                uint8_t idx = predict_engine_next_strategy();
                sys_param->predictor_index = idx;
                settings_write_parameter_to_nvs();
            }
            break;

        case KBD_KC_PREDICT_SELECT_0:
        case KBD_KC_PREDICT_SELECT_1:
        case KBD_KC_PREDICT_SELECT_2:
        case KBD_KC_PREDICT_SELECT_3:
        case KBD_KC_PREDICT_SELECT_4:
            if (is_new_press) {
                uint8_t target = (uint8_t)(kc - KBD_KC_PREDICT_SELECT_0);
                uint8_t idx = predict_engine_select_strategy(target);
                sys_param->predictor_index = idx;
                settings_write_parameter_to_nvs();
            }
            break;

        default:
            if (kc != HID_KEY_NONE) {
                keycode[keynum++] = (uint8_t)kc;
                if (is_new_press) {
                    predict_engine_on_key_press(kc, modify);
                }
            }
            break;
        }
    }

    /*!< Find if consumer key release */
    for (int i = 0; i < kbd_report.key_release_num; i++) {
        uint8_t row = kbd_report.key_release_data[i].output_index;
        uint8_t col = kbd_report.key_release_data[i].input_index;
        uint16_t kc = keymaps[mo_action_layer][row][col];
        switch (kc) {
        case KC_KB_MUTE:
        case KC_KB_VOLUME_UP:
        case KC_KB_VOLUME_DOWN:
            release_consumer_report = true;
            break;
        default:
            break;
        }
    }

    memcpy(s_prev_pressed, curr_pressed, sizeof(s_prev_pressed));

    if (keynum <= 6) {
        kbd_hid_report.report_id = REPORT_ID_KEYBOARD;
        kbd_hid_report.keyboard_report.modifier = modify;
        for (int i = 0; i < keynum; i++) {
            kbd_hid_report.keyboard_report.keycode[i] = keycode[i];
        }
    } else {
        kbd_hid_report.report_id = REPORT_ID_FULL_KEY_KEYBOARD;
        kbd_hid_report.keyboard_full_key_report.modifier = modify;
        for (int i = 0; i < keynum; i++) {
            // USAGE ID for keyboard starts from 4
            uint8_t key = keycode[i] - 3;
            uint8_t byteIndex = (key - 1) / 8;
            uint8_t bitIndex = (key - 1) % 8;
            kbd_hid_report.keyboard_full_key_report.keycode[byteIndex] |= (1 << bitIndex);
        }
    }

    tinyusb_hid_keyboard_report(kbd_hid_report);

    if (if_consumer_report && !release_consumer_report) {
        consumer_report.report_id = REPORT_ID_CONSUMER;
        tinyusb_hid_keyboard_report(consumer_report);
    } else if (release_consumer_report) {
        consumer_report.report_id = REPORT_ID_CONSUMER;
        consumer_report.consumer_report.keycode = 0;
        tinyusb_hid_keyboard_report(consumer_report);
    }
}

void light_progress(void)
{
    if (s_backlight_mode == BACKLIGHT_MODE_PREDICT) {
        predict_engine_render();
    } else if (s_backlight_mode == BACKLIGHT_MODE_NORMAL) {
        if (light_type == LAMP_ARRAY_MATRIX) {
            NeopixelUpdateEffect();
        } else {
            rgb_matrix_task();
        }
    }
}

void btn_progress_set_light_type(light_type_t type)
{
    light_type = type;
}

void btn_progress_set_backlight_mode(backlight_mode_t mode)
{
    if (mode < BACKLIGHT_MODE_MAX) {
        s_backlight_mode = mode;
    }
}

backlight_mode_t btn_progress_get_backlight_mode(void)
{
    return s_backlight_mode;
}
