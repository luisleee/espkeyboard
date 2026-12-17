/*
 * SPDX-FileCopyrightText: 2015-2024 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Unlicense OR CC0-1.0
 */

#include <string.h>
#include "esp_log.h"
#include "esp_check.h"
#include "nvs_flash.h"
#include "nvs.h"
#include "settings.h"

static const char *TAG = "settings";

#define NAME_SPACE "sys_param"
#define KEY "param_v2"
#define RGB_INIT_KEY "rgb_def_init"

static sys_param_t g_sys_param = {0};

static const sys_param_t g_default_sys_param = {
    .light_type = RGB_MATRIX,
    .backlight_mode = BACKLIGHT_MODE_NORMAL,
    .predictor_index = 0,
};

static esp_err_t settings_check(sys_param_t *param)
{
    esp_err_t ret = ESP_OK;
    ESP_GOTO_ON_FALSE(param->light_type <= LAMP_ARRAY_MATRIX, ESP_ERR_INVALID_ARG, reset, TAG, "light_type incorrect");
    ESP_GOTO_ON_FALSE(param->backlight_mode < BACKLIGHT_MODE_MAX, ESP_ERR_INVALID_ARG, reset, TAG, "backlight_mode incorrect");
    return ret;
reset:
    ESP_LOGW(TAG, "Set to default");
    memcpy(&g_sys_param, &g_default_sys_param, sizeof(sys_param_t));
    return ret;
}

esp_err_t settings_read_parameter_from_nvs(void)
{
    nvs_handle_t my_handle = 0;
    esp_err_t ret = nvs_open(NAME_SPACE, NVS_READONLY, &my_handle);
    if (ESP_ERR_NVS_NOT_FOUND == ret) {
        ESP_LOGW(TAG, "Not found, Set to default");
        memcpy(&g_sys_param, &g_default_sys_param, sizeof(sys_param_t));
        settings_write_parameter_to_nvs();
        return ESP_OK;
    }

    ESP_GOTO_ON_FALSE(ESP_OK == ret, ret, err, TAG, "nvs open failed (0x%x)", ret);

    size_t len = sizeof(sys_param_t);
    ret = nvs_get_blob(my_handle, KEY, &g_sys_param, &len);
    nvs_close(my_handle);
    my_handle = 0;

    if (ret != ESP_OK || len != sizeof(sys_param_t)) {
        ESP_LOGW(TAG, "Param missing or size changed, Set to default");
        memcpy(&g_sys_param, &g_default_sys_param, sizeof(sys_param_t));
        settings_write_parameter_to_nvs();
        return ESP_OK;
    }

    settings_check(&g_sys_param);
    return ESP_OK;
err:
    if (my_handle) {
        nvs_close(my_handle);
    }
    memcpy(&g_sys_param, &g_default_sys_param, sizeof(sys_param_t));
    return ret;
}

esp_err_t settings_write_parameter_to_nvs(void)
{
    ESP_LOGI(TAG, "Saving settings");
    settings_check(&g_sys_param);
    nvs_handle_t my_handle = 0;
    esp_err_t err = nvs_open(NAME_SPACE, NVS_READWRITE, &my_handle);
    if (err != ESP_OK) {
        ESP_LOGI(TAG, "Error (%s) opening NVS handle!", esp_err_to_name(err));
    } else {
        err = nvs_set_blob(my_handle, KEY, &g_sys_param, sizeof(sys_param_t));
        err |= nvs_commit(my_handle);
        nvs_close(my_handle);
    }
    return ESP_OK == err ? ESP_OK : ESP_FAIL;
}

sys_param_t *settings_get_parameter(void)
{
    return &g_sys_param;
}

bool settings_is_rgb_default_initialized(void)
{
    nvs_handle_t my_handle = 0;
    if (nvs_open(NAME_SPACE, NVS_READONLY, &my_handle) != ESP_OK) {
        return false;
    }
    uint8_t inited = 0;
    esp_err_t err = nvs_get_u8(my_handle, RGB_INIT_KEY, &inited);
    nvs_close(my_handle);
    return (err == ESP_OK && inited == 1);
}

esp_err_t settings_mark_rgb_default_initialized(void)
{
    nvs_handle_t my_handle = 0;
    esp_err_t err = nvs_open(NAME_SPACE, NVS_READWRITE, &my_handle);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Error (%s) opening NVS handle!", esp_err_to_name(err));
        return err;
    }
    err = nvs_set_u8(my_handle, RGB_INIT_KEY, 1);
    if (err == ESP_OK) {
        err = nvs_commit(my_handle);
    }
    nvs_close(my_handle);
    return err;
}
