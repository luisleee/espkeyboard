# Modified for the standalone ESP32-S3 keyboard project, 2026.

set(_kbd_srcs
    "main.c"
    "../hid_device/usb_descriptors.c"
    "tinyusb_hid.c"
    "btn_progress.c"
    "settings.c"
    "model_store.c"
    "gru_infer.c"
    "tf_infer.c"
    "predict_engine.c"
    "predictors/predictor_english.c"
    "predictors/predictor_pinyin.c"
    "predictors/predictor_adaptive.c"
    "predictors/predictor_gru.c"
    "predictors/predictor_tf.c"
)

if(${IDF_VERSION_MAJOR} LESS 6)
    set(_kbd_priv_requires usb)       # esp_private/usb_phy.h is in usb component on IDF < 6.0
else()
    set(_kbd_priv_requires esp_hw_support)
endif()

set(_kbd_requires
    esp32_s3_kbd_kit
    keyboard_button
    espressif__led_strip
    lamp_array_matrix
    lijunru-hub__keyboard_rgb_matrix
    nvs_flash
    esp_partition
    esp_timer
    espressif__tinyusb
)

idf_component_register(SRCS ${_kbd_srcs}
                       INCLUDE_DIRS "." "../hid_device" "../common"
                       REQUIRES ${_kbd_requires}
                       PRIV_REQUIRES ${_kbd_priv_requires})

idf_component_get_property(tusb_lib espressif__tinyusb COMPONENT_LIB)

cmake_policy(SET CMP0079 NEW)
target_link_libraries(${tusb_lib} PRIVATE ${COMPONENT_LIB})

set(_models_bin "${CMAKE_SOURCE_DIR}/models/models.bin")
if(EXISTS "${_models_bin}")
    partition_table_get_partition_info(_models_offset "--partition-name models" "offset")
    if(_models_offset)
        esptool_py_flash_target_image(flash models "${_models_offset}" "${_models_bin}")
    endif()
endif()
