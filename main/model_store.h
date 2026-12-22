/*
 * SPDX-License-Identifier: GPL-3.0-only
 */
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MODELS_PACK_MAGIC   0x5552474BU /* "KGRU" */
#define MODELS_PACK_VERSION 1U

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint16_t version;
    uint16_t count;
    uint32_t total_size;
    uint32_t reserved;
} models_pack_header_t;

typedef struct __attribute__((packed)) {
    char name[16];
    uint32_t offset;
    uint32_t size;
} models_pack_entry_t;

/**
 * @brief Memory-map the dedicated "models" Flash data partition (zero RAM copy).
 */
esp_err_t model_store_init(void);

/**
 * @brief Look up a packed model blob by name inside the mapped partition.
 *
 * @param name Model name (e.g. "english_gru", "pinyin_gru").
 * @param out_size Optional pointer to receive blob byte size.
 * @return Pointer to memory-mapped model blob, or NULL if unavailable.
 */
const void *model_store_find(const char *name, size_t *out_size);

#ifdef __cplusplus
}
#endif
