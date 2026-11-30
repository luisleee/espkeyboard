# Modified for the standalone ESP32-S3 keyboard project, 2026.
cmake_minimum_required(VERSION 3.16)

if(DEFINED IDF_TARGET AND NOT IDF_TARGET STREQUAL "esp32s3")
    message(FATAL_ERROR "This keyboard project supports ESP32-S3 only (current: ${IDF_TARGET})")
endif()
set(IDF_TARGET esp32s3)

if(NOT EXISTS "$ENV{IDF_PATH}/tools/cmake/project.cmake")
    message(FATAL_ERROR "ESP-IDF is required: set IDF_PATH and activate the ESP-IDF environment")
endif()

include($ENV{IDF_PATH}/tools/cmake/project.cmake)

project(keyboard)

# Make MAX brightness configurable
idf_component_get_property(keyboard_rgb_matrix lijunru-hub__keyboard_rgb_matrix COMPONENT_LIB)
target_compile_definitions(${keyboard_rgb_matrix} PUBLIC "-DRGB_MATRIX_MAXIMUM_BRIGHTNESS=100")
