/*
 * SPDX-License-Identifier: GPL-3.0-only
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "predictor_strategy.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Initialize the input prediction engine and all registered strategies.
 *
 * @param initial_predictor Initial strategy index (clamped to valid range).
 */
void predict_engine_init(uint8_t initial_predictor);

/**
 * @brief Notify the engine that Input Prediction Mode was entered.
 */
void predict_engine_on_enter_mode(void);

/**
 * @brief Notify the engine that Input Prediction Mode was exited.
 *
 * Pauses background Core 1 inference until Prediction Mode is re-entered.
 */
void predict_engine_on_exit_mode(void);

/**
 * @brief Feed a newly pressed Layer-0 keycode into the history buffer.
 *
 * Non-Shift modifiers (Ctrl/Alt/GUI) are ignored as system shortcuts.
 *
 * @param kc HID keycode from keymaps[0].
 * @param modifier Current HID modifier bitmask.
 */
void predict_engine_on_key_press(uint16_t kc, uint8_t modifier);

/**
 * @brief Clear the input history buffer and notify active strategy.
 */
void predict_engine_clear_history(void);

/**
 * @brief Cycle to the next registered prediction strategy.
 *
 * @return Newly active strategy index.
 */
uint8_t predict_engine_next_strategy(void);

/**
 * @brief Select a specific prediction strategy by index (0 -> F1, 1 -> F2, 2 -> F3).
 *
 * @return Active strategy index after selection.
 */
uint8_t predict_engine_select_strategy(uint8_t index);

/**
 * @brief Get currently active strategy index.
 */
uint8_t predict_engine_get_strategy_index(void);

/**
 * @brief Get total number of registered strategies.
 */
size_t predict_engine_get_strategy_count(void);

/**
 * @brief Get the name of the active strategy.
 */
const char *predict_engine_get_strategy_name(void);

/**
 * @brief Configure pause delay before predictions are displayed.
 */
void predict_engine_set_idle_ms(uint32_t idle_ms);

/**
 * @brief Get current pause delay in milliseconds.
 */
uint32_t predict_engine_get_idle_ms(void);

/**
 * @brief Periodic render tick called from light_progress_task when in Prediction Mode.
 *
 * Draws the Esc rainbow indicator, F1/F2/F3 active predictor white LED,
 * and (after pause timeout) the highlighted candidate keys.
 */
void predict_engine_render(void);

#ifdef __cplusplus
}
#endif
