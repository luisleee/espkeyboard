/*
 * SPDX-FileCopyrightText: 2024-2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "esp_err.h"
#include "hid_report_types.h"
#include "keyboard_button.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    RGB_MATRIX = 0,
    LAMP_ARRAY_MATRIX,
} light_type_t;

typedef enum {
    BACKLIGHT_MODE_NORMAL = 0,
    BACKLIGHT_MODE_PREDICT,
    BACKLIGHT_MODE_OFF,
    BACKLIGHT_MODE_MAX,
} backlight_mode_t;

/**
 * @brief Button progress function.
 *
 * @param kbd_report Keyboard button report.
 */
void btn_progress(keyboard_btn_report_t kbd_report);

/**
 * @brief Set the light type for button progress.
 *
 * @param type Light type.
 */
void btn_progress_set_light_type(light_type_t type);

/**
 * @brief Set the active backlight mode (Normal RGB / Prediction / Off).
 */
void btn_progress_set_backlight_mode(backlight_mode_t mode);

/**
 * @brief Get the active backlight mode.
 */
backlight_mode_t btn_progress_get_backlight_mode(void);

/**
 * @brief Function to handle light progress.
 */
void light_progress(void);

#ifdef __cplusplus
}
#endif
