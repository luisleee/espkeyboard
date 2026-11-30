# ESP32-S3 键盘固件

本项目基于 Espressif `esp-iot-solution` 的 `examples/keyboard`，固定使用 ESP32-S3 和 ESP32-S3-KBD-KIT 板级配置。支持 USB 与 BLE 键盘、按键矩阵、RGB 灯效及电池电量报告。

## 构建条件

- ESP-IDF 5.2 或更新版本，包含 ESP32-S3 工具链及 ESP-IDF 组件管理器。
- CMake 3.16 或更新版本，以及 Ninja。
- 首次配置时能够访问 ESP-IDF 组件仓库，以下载 TinyUSB、LED Strip、RGB Matrix 和 CMake Utilities 等依赖。
- ESP32-S3-KBD-KIT 硬件。引脚和按键映射位于 `components/esp32_s3_kbd_kit/include/bsp/`。

当前机器使用 eim wizard 安装的 ESP-IDF 6.1。每次打开新的终端，在项目根目录激活 eim 环境和 uv 环境：

```sh
source ~/.espressif/tools/activate_idf_v6.1.sh
source .venv/bin/activate
export IDF_PYTHON_ENV_PATH="$PWD/.venv"
export TMPDIR="$PWD/.cache/tmp"
```

项目中的 `.venv` 使用 uv 创建。若重新创建环境，先运行以下命令安装 ESP-IDF 6.1 的 Python 依赖：

```sh
mkdir -p .cache/tmp
UV_CACHE_DIR=.cache/uv uv venv --python "$(command -v python)" .venv
UV_CACHE_DIR=.cache/uv uv pip install --python .venv/bin/python \
    -r "$IDF_PATH/tools/requirements/requirements.core.txt" \
    -c "$IDF_TOOLS_PATH/espidf.constraints.v6.1.txt"
```

项目固定目标芯片为 `esp32s3`。激活环境后运行：

```sh
cmake -S . -B build -G Ninja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build
```

首次完成 CMake 配置后，创建项目根目录的编译命令数据库链接：

```sh
ln -s build/compile_commands.json compile_commands.json
```

固件位于 `build/keyboard.bin`。CMake 在 `build/compile_commands.json` 生成编译命令数据库；项目根目录中的 `compile_commands.json` 是指向该文件的符号链接，供编辑器和语言服务器使用。重新配置或构建时，数据库会随之更新。烧录时使用 ESP-IDF 提供的 `idf.py -B build flash`；串口名称与权限由本机环境决定。

如需修改灯效或其他功能，使用 `idf.py menuconfig`。本地按键映射位于 `components/esp32_s3_kbd_kit/include/bsp/keymap.h`。ESP-IDF 构建过程需要 Python；自行配置 Python 环境时使用 `uv`。

## 源码与许可证

提取源码的上游提交为 `d2d935d0ee3e78deffa3981cc8c39ac8f534932b`，来源为 `https://github.com/espressif/esp-iot-solution`。本仓库保留键盘示例、ESP32-S3 板级组件、按键扫描组件、电池电量估算组件及其原有版权声明。对上游文件所做的修改已在对应文件中标注。

本项目新增内容与整体发布采用 GPL-3.0-only，条款见 `LICENSE`。上游保留其原有许可证：Apache-2.0 全文见 `LICENSES/Apache-2.0.txt`；`hid_device/` 中的 MIT 许可证声明、部分源文件的 `Unlicense OR CC0-1.0` 声明，以及各组件随附的许可证文件继续适用。通过组件管理器下载的第三方组件遵循各自的许可证。
