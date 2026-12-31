/*
 * SPDX-FileCopyrightText: 2024-2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 * Modified for the standalone ESP32-S3 USB keyboard project, 2026.
 */
#include <stdio.h>
#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "bsp/esp-bsp.h"
#include "bsp/keycodes.h"
#include "btn_progress.h"
#include "esp_log.h"
#include "keyboard_button.h"
#include "nvs_flash.h"
#include "model_store.h"
#include "predict_engine.h"
#include "settings.h"
#include "tinyusb_hid.h"
#include "led_strip.h"
#include "rgb_matrix.h"

static keyboard_btn_handle_t kbd_handle = NULL;
static TaskHandle_t light_progress_task_handle = NULL;

static void keyboard_cb(keyboard_btn_handle_t kbd_handle, keyboard_btn_report_t kbd_report, void *user_data)
{
    btn_progress(kbd_report);

    /*!< Lighting with key pressed (normal RGB Matrix reactive/heatmap modes) */
    if (btn_progress_get_backlight_mode() == BACKLIGHT_MODE_NORMAL && kbd_report.key_change_num > 0) {
        for (int i = 1; i <= kbd_report.key_change_num; i++) {
            process_rgb_matrix(kbd_report.key_data[kbd_report.key_pressed_num - i].output_index,
                               kbd_report.key_data[kbd_report.key_pressed_num - i].input_index, true);
        }
    }
}

static void light_progress_task(void *pvParameters)
{
    while (1) {
        if (bsp_ws2812_is_enable()) {
            light_progress();
        }
        vTaskDelay(10 / portTICK_PERIOD_MS);
    }
}

void app_main(void)
{
    esp_err_t ret;
    ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    /*!< Init LED and clear WS2812's status */
    led_strip_handle_t led_strip = NULL;
    bsp_ws2812_init(&led_strip);
    if (led_strip) {
        led_strip_clear(led_strip);
    }

    bsp_lamp_array_init(KC_NUM_LOCK);
    bsp_rgb_matrix_init();

    settings_read_parameter_from_nvs();
    sys_param_t *sys_param = settings_get_parameter();

    if (!settings_is_rgb_default_initialized()) {
        rgb_matrix_enable_noeeprom();
        rgb_matrix_mode_noeeprom(RGB_MATRIX_DEFAULT_MODE);
        rgb_matrix_set_speed_noeeprom(80);
        rgb_matrix_sethsv(0, 255, 100);
        sys_param->light_type = RGB_MATRIX;
        sys_param->backlight_mode = BACKLIGHT_MODE_NORMAL;
        settings_write_parameter_to_nvs();
        settings_mark_rgb_default_initialized();
    } else if (rgb_matrix_get_mode() == RGB_MATRIX_NONE || rgb_matrix_get_mode() >= RGB_MATRIX_EFFECT_MAX) {
        uint8_t was_enabled = rgb_matrix_is_enabled();
        rgb_matrix_enable_noeeprom();
        rgb_matrix_mode(RGB_MATRIX_DEFAULT_MODE);
        if (!was_enabled) {
            rgb_matrix_disable();
        }
    }

    model_store_init();
    predict_engine_init(sys_param->predictor_index);
    btn_progress_set_light_type(sys_param->light_type);
    btn_progress_set_backlight_mode(sys_param->backlight_mode);

    if (sys_param->backlight_mode == BACKLIGHT_MODE_OFF) {
        rgb_matrix_disable_noeeprom();
        bsp_ws2812_enable(false);
    } else {
        rgb_matrix_enable_noeeprom();
        bsp_ws2812_enable(true);
        if (sys_param->backlight_mode == BACKLIGHT_MODE_PREDICT) {
            predict_engine_on_enter_mode();
        }
    }

    /*!< Init USB HID transport before keyboard scan */
    ESP_ERROR_CHECK(tinyusb_hid_init());

    bsp_keyboard_init(&kbd_handle, NULL);

    keyboard_btn_cb_config_t cb_cfg = {
        .event = KBD_EVENT_PRESSED,
        .callback = keyboard_cb,
    };
    keyboard_button_register_cb(kbd_handle, cb_cfg, NULL);

    xTaskCreatePinnedToCore(light_progress_task, "light_progress_task", 4096, NULL, 5, &light_progress_task_handle, 0);
}
