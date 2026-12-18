#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
mode="${1:---help}"
if (( $# )); then shift; fi

project_path() {
    if [[ "$1" == /* ]]; then printf '%s\n' "$1"; else printf '%s/%s\n' "$root" "$1"; fi
}

export YAM_I2RT_ROOT="$(project_path "${YAM_I2RT_ROOT:-runtime/i2rt}")"
export YAM_OPENPI_ROOT="$(project_path "${YAM_OPENPI_ROOT:-runtime/openpi}")"
export YAM_ROBOT_PYTHON="$(project_path "${YAM_ROBOT_PYTHON:-$YAM_I2RT_ROOT/.venv/bin/python}")"
export YAM_POLICY_RUNTIME="$(project_path "${YAM_POLICY_RUNTIME:-runtime/policy}")"
export YAM_PIN_PYTHON="$(project_path "${YAM_PIN_PYTHON:-runtime/pin/bin/python}")"
export YAM_TRAINING_VENV="$(project_path "${YAM_TRAINING_VENV:-runtime/training}")"
export YAM_CHECKPOINTS="$(project_path "${YAM_CHECKPOINTS:-checkpoints}")"
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
ui_python="${YAM_UI_PYTHON:-$(command -p -v python3)}"
export YAM_UI_PYTHON="$(project_path "$ui_python")"

case "$mode" in
    dagger-ui|dagger-web)
        if [[ "${1:-}" == --web ]]; then shift; fi
        export PYTHONPATH="$root"
        exec "$YAM_UI_PYTHON" -m yam_dagger.web.server "$@" ;;
    server)
        export JAX_PLATFORMS=cuda
        export PYTHONPATH="$root"
        exec "$YAM_POLICY_RUNTIME/.venv/bin/python" -m yam_dagger.policy.server "$@" ;;
    hardware|client|dagger|followers)
        export PYTHONPATH="$root/vendor:$root:$YAM_I2RT_ROOT"
        case "$mode" in
            hardware)  module=yam_dagger.hardware.daemon ;;
            client)    module=yam_dagger.policy.runner ;;
            dagger)    module=yam_dagger.capture.runner ;;
            followers) module=yam_dagger.capture.replay ;;
        esac
        exec "$YAM_ROBOT_PYTHON" -m "$module" "$@" ;;
    doctor)
        export PYTHONPATH="$root/vendor:$root:$YAM_I2RT_ROOT"
        exec "$YAM_ROBOT_PYTHON" "$root/scripts/doctor.py" "$@" ;;
    -h|--help)
        cat <<'HELP'
YAM Pro 双臂 RTC 推理与 DAgger 采集台 (v2)

网页采集台（本地或受信任局域网）
  bash launch.sh dagger-ui [--port 8890] [--lan [IP]]

硬件后台与双臂 DAgger 采集
  bash launch.sh hardware {start|status|release} [--sim]
  bash launch.sh dagger [--output DIR] [--server-url URL] [--task TEXT]
  bash launch.sh followers {preview|run} FILE_OR_DIR [--speed 1]
  bash launch.sh followers stop

独立 RTC 模型服务与客户端
  bash launch.sh server --list-models
  bash launch.sh server --plug [--plug-step STEP] [--port 8875]
  bash launch.sh server MODEL_OR_STEP_PATH [--prompt TEXT] [--port 8877]
  bash launch.sh client {check|probe|feedback|send|home|run|release} [options]

离线环境检查
  bash launch.sh doctor
HELP
        ;;
    *)
        echo "未知子命令: $mode，请运行 bash launch.sh --help" >&2
        exit 2 ;;
esac
