# YAM Pro 双臂 DAgger 采集台

通过网页选择和切换 π0.5 RTC 模型，查看俯视与双腕相机，控制双臂采集、人工接管和 MCAP 回放。默认控制频率为 30 Hz。左主臂使用 Dynamixel，右主臂使用飞特 HLS，双从臂使用 i2rt。

## 在新电脑安装

以下命令从仓库根目录执行。参考工作站使用 Ubuntu 22.04 x86_64。准备好 Git、uv、Python 3.10 和 3.11、支持 CUDA 12 的 NVIDIA 驱动。安装系统依赖和项目环境需要联网。

```bash
sudo apt install git build-essential cmake python3-dev python3-numpy python3-psutil python3-pil ffmpeg v4l-utils
bash scripts/setup.sh install
```

安装脚本将 i2rt 和 OpenPI 固定到工作站使用的提交，在 `runtime/` 下创建采集、推理和 Pinocchio 环境。网页使用系统 Python 3。脚本不下载策略权重、分词器或标定，也不会启动硬件。若已经有环境，运行 `bash scripts/setup.sh init` 只补齐缺失的配置模板。

## 准备本机文件

本私有仓库包含当前工作站的 `config.json`、左右主臂标定和三路相机配置，默认模型步数为 `19999`。这些文件含设备序列号，请保持仓库私有。同一套设备换电脑时，先核对端口和设备映射，再单独准备分词器和模型权重。更换机械臂时，请使用新设备自己的标定。

```text
config.json
presets/
  teleop_cameras.json
  leader_FTBIHS0V.json
  right_leader_zero.json
  right_gello_gravity.json
```

以下文件需单独迁移。

```text
runtime/policy/paligemma_tokenizer.model
checkpoints/pi05_yam_plug/plug_rtc_hg_r1_7030_b128_20k/19999/
  params/
  assets/yam_plug_dec08_30hz/norm_stats.json
```

- 对照 [配置模板](config.example.json) 核对两个 CAN 通道、夹爪、负载和重力参数。确认 CAN 已配置，当前用户能访问 CAN、相机、串口和踏板。设备命名与权限由目标机器配置。
- [相机模板](presets/teleop_cameras.example.json) 对应俯视、左腕和右腕。核对序列号与视频节点。默认使用 V4L2 的 YUYV 640×480、30 Hz 彩色流。独立客户端另用 `config.json` 的 `cameras`。
- [左主臂标定模板](presets/leader.example.json) 的 `serial` 要与文件名和 `dagger.left_leader_serial` 一致。`signs` 用于遥操作，`motor_to_model_signs` 用于重力模型。两组方向各有六个 ±1，需分别确认。
- [右主臂零位](presets/right_leader_zero.example.json) 和 [右主臂重力标定](presets/right_gello_gravity.example.json) 分别填写。核对串口、零位、夹爪行程、模型轴向和 `yam_dagger/paths.py` 中的 `RIGHT_LEADER_SIGNS`。
- 将完整模型放入项目根目录的 [checkpoints/](checkpoints/README.md)。每次打开「选择并启动模型」或「切换模型」时，采集台都会重新扫描该目录及其子目录。新增兼容模型无需改代码或重启网页。权重存放在数据盘时可通过 `YAM_CHECKPOINTS` 指定扫描目录。
- 默认采集目录为 `data/plug_bimanual`，可修改 `dagger.output` 或将 `data` 链接到数据盘。日志和界面上次选择的模型保存在 `runs/`。

## 自检与启动

```bash
bash launch.sh doctor
bash launch.sh dagger-ui
```

先检查自检输出。自检覆盖依赖、标定字段、动力学模型、分词器和默认模型文件，无法验证实机的零位、方向、接线或 GPU 推理。需要单独验证默认模型时，可在 GPU 空闲时执行 `bash launch.sh server --plug --check-only`，预热完成后自动退出。

打开终端打印的完整本地链接。在「选择并启动模型」里选择步数。切换前结束采集，可点「退出当前模型」后再选，或用切换按钮。DAgger 模型服务默认使用 8875 端口，独立 RTC 客户端使用 8877 端口。

确认设备映射和现场条件后再启动机械臂后台和 DAgger。默认「主臂保持 · 暂停对齐」模式下，按 **A** 启动策略，按 **Space** 暂停并对齐。看到 `CONTROL paused` 后托稳双主臂，按 **I** 接管，等到 `CONTROL human` 再推动。按 **P** 交还策略，**S** 保存，**F** 丢弃。关闭网页后后台可能仍在运行，可用 `bash launch.sh hardware status` 检查。

更多命令见 `bash launch.sh --help`。回放前可用 `bash launch.sh followers preview 文件.mcap` 做离线预检。

## 代码与依赖

- `yam_dagger/web`、`capture`、`cameras` 分别提供网页、录制回放和多相机采集。
- `yam_dagger/hardware`、`leaders`、`policy` 分别提供从臂后台、主臂控制与重力补偿、模型推理与客户端。
- [安装脚本](scripts/setup.sh) 和 [机器人](requirements-robot.txt)、[模型](requirements-policy.txt)、[动力学](requirements-pin.txt) 依赖清单用于重建环境。
- [飞特 HLS SDK](runtime/ftservo/README.md) 随源码提供。左右主臂只使用动力学模型，已省略显示和碰撞网格。第三方许可见 [飞特 SDK](runtime/ftservo/LICENSE)、[左主臂模型](vendor/yam_active_gello/LICENSE) 和 [右主臂模型](feetech_gello_description/LICENSE)。
