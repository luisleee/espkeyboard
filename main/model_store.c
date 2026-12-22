/*
 * SPDX-License-Identifier: GPL-3.0-only
 */
#include "model_store.h"

#include <string.h>
#include "esp_log.h"
#include "esp_partition.h"

static const char *TAG = "model_store";

static const uint8_t *s_mapped_base = NULL;
static size_t s_mapped_size = 0;
static esp_partition_mmap_handle_t s_mmap_handle = 0;

esp_err_t model_store_init(void)
{
    if (s_mapped_base != NULL) {
        return ESP_OK;
    }

    const esp_partition_t *part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, 0x40, "models");
    if (!part) {
        ESP_LOGW(TAG, "Partition 'models' not found; GRU strategies will use rule fallback");
        return ESP_ERR_NOT_FOUND;
    }

    const void *ptr = NULL;
    esp_err_t err = esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &ptr, &s_mmap_handle);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_partition_mmap failed: %s", esp_err_to_name(err));
        return err;
    }

    const uint8_t *base = (const uint8_t *)ptr;
    if (part->size < sizeof(models_pack_header_t)) {
        ESP_LOGW(TAG, "Partition too small");
        return ESP_ERR_INVALID_SIZE;
    }

    models_pack_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.magic != MODELS_PACK_MAGIC || hdr.version != MODELS_PACK_VERSION ||
            hdr.count == 0 || hdr.total_size > part->size) {
        ESP_LOGW(TAG, "No valid KGRU bundle in 'models' partition (magic=0x%08lx, ver=%u, cnt=%u)",
                 (unsigned long)hdr.magic, hdr.version, hdr.count);
        return ESP_ERR_INVALID_STATE;
    }

    s_mapped_base = base;
    s_mapped_size = hdr.total_size;
    ESP_LOGI(TAG, "Mapped 'models' partition: %u models, %u bytes",
             hdr.count, (unsigned)s_mapped_size);
    return ESP_OK;
}

const void *model_store_find(const char *name, size_t *out_size)
{
    if (!s_mapped_base || !name) {
        return NULL;
    }

    models_pack_header_t hdr;
    memcpy(&hdr, s_mapped_base, sizeof(hdr));
    size_t table_end = sizeof(models_pack_header_t) + (size_t)hdr.count * sizeof(models_pack_entry_t);
    if (table_end > s_mapped_size) {
        return NULL;
    }

    const models_pack_entry_t *entries = (const models_pack_entry_t *)(s_mapped_base + sizeof(models_pack_header_t));
    for (uint16_t i = 0; i < hdr.count; i++) {
        if (strncmp(entries[i].name, name, sizeof(entries[i].name)) == 0) {
            uint32_t off = entries[i].offset;
            uint32_t sz = entries[i].size;
            if ((size_t)off + (size_t)sz <= s_mapped_size && (off % 4U) == 0) {
                if (out_size) {
                    *out_size = sz;
                }
                return s_mapped_base + off;
            }
        }
    }
    return NULL;
}
