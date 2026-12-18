#!/usr/bin/env bash
# Prepare a new checkout. No device access.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

checkout() {
    local path="$1" url="$2" revision="$3"
    if [[ ! -e "$path" ]]; then
        git init -q "$path"
        git -C "$path" remote add origin "$url"
    fi
    if [[ ! -d "$path/.git" || "$(git -C "$path" remote get-url origin)" != "$url" ]]; then
        echo "请检查已有目录 $path，来源不符，已保留原文件。" >&2
        exit 1
    fi
    if ! git -C "$path" rev-parse --verify -q HEAD >/dev/null; then
        git -C "$path" fetch --depth 1 origin "$revision"
        git -C "$path" checkout --detach "$revision"
    fi
    if [[ "$(git -C "$path" rev-parse HEAD)" != "$revision" ]]; then
        echo "$path 已有其他版本，请在新目录安装。" >&2
        exit 1
    fi
}

case "${1:-init}" in
    install)
        command -v uv >/dev/null || { echo '请先安装 uv。' >&2; exit 1; }
        for path in runtime runtime/{i2rt,openpi,pin,policy} runtime/{i2rt,policy}/.venv; do
            if [[ -L "$path" ]]; then
                echo "保留已有链接 $path，install 适用于新目录。" >&2
                exit 1
            fi
        done
        unset UV_PROJECT_ENVIRONMENT VIRTUAL_ENV
        checkout runtime/i2rt https://github.com/i2rt-robotics/i2rt.git 120c3c81400171174604e503943f8d1ebc891058
        checkout runtime/openpi https://github.com/Physical-Intelligence/openpi.git 215abfb217dbac7d5f1273282331b9b1866c0479
        (cd runtime/i2rt && uv sync --frozen --python 3.10)
        uv pip install --python runtime/i2rt/.venv/bin/python -r requirements-robot.txt
        if [[ ! -x runtime/pin/bin/python ]]; then uv venv --python 3.11 runtime/pin; fi
        uv pip install --python runtime/pin/bin/python -r requirements-pin.txt
        if [[ ! -x runtime/policy/.venv/bin/python ]]; then uv venv --python 3.11 runtime/policy/.venv; fi
        uv pip install --python runtime/policy/.venv/bin/python torch==2.7.1+cpu \
            --index-url https://download.pytorch.org/whl/cpu
        uv pip install --python runtime/policy/.venv/bin/python -r requirements-policy.txt
        ;;
    init) ;;
    *) echo '用法  bash scripts/setup.sh [init|install]' >&2; exit 2 ;;
esac

for file in config.json presets/teleop_cameras.json; do
    if [[ ! -e "$file" && ! -L "$file" ]]; then
        cp -- "${file%.json}.example.json" "$file"
        printf '已生成 %s，请填入本机配置。\n' "$file"
    fi
done
