/*
 * SPDX-FileCopyrightText: 2015-2024 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Unlicense OR CC0-1.0
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "btn_progress.h"

/**
 * @brief Persistent system parameters stored in NVS.
 */
typedef struct {
    light_type_t light_type;
    backlight_mode_t backlight_mode;
    uint8_t predictor_index;
} sys_param_t;

esp_err_t settings_read_parameter_from_nvs(void);
esp_err_t settings_write_parameter_to_nvs(void);
sys_param_t *settings_get_parameter(void);

bool settings_is_rgb_default_initialized(void);
esp_err_t settings_mark_rgb_default_initialized(void);
