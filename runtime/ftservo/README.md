# FEETECH HLS Python SDK

本目录包含 [飞特 FTServo_Python](https://github.com/ftservo/FTServo_Python/tree/main/scservo_sdk) 的 HLS 部分，取自 2026-12-18 访问的 `main` 分支，保留上游 [MIT 许可证](LICENSE)。这是源码快照，没有使用 PyPI 版本号。

保留 `hls.py`、端口、协议、同步读写和常量模块。`__init__.py` 仅去掉了对未打包的 SCSCL、SMS/STS 和 IMU 模块的导入。SDK 通过项目现有的 pySerial 访问串口。

右主臂在 `yam_dagger/leaders/feetech.py` 中使用 SDK 的 `PortHandler`、`hls` 和 `GroupSyncWrite`。按寄存器分别写入位置、电流、速度，保留原站点的独占锁、30 ms 读超时和寄存器回读。更新 SDK 后请重新运行项目外部的 `test_feetech_sdk.py` 虚拟串口测试。

可在本目录运行 `sha256sum -c SHA256SUMS` 核对本地快照是否发生变化。
