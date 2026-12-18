# 采集台模型目录

把完整的模型步数目录放在这里。不同训练任务、实验和步数可以并存。Git 只跟踪本说明，权重和归一化文件留在本机。

```text
checkpoints/
└── pi05_yam_plug/
    └── plug_rtc_hg_r1_7030_b128_20k/
        └── 19999/
            ├── params/
            │   ├── _METADATA
            │   ├── manifest.ocdbt
            │   └── … 其余参数文件
            └── assets/
                └── yam_plug_dec08_30hz/
                    └── norm_stats.json
```

传输完成后，在网页打开「选择并启动模型」或「切换模型」。如果列表已经打开，关闭弹窗再打开即可刷新。切换时列表会隐藏当前运行的模型。

列表只显示以数字命名的步数目录。请保留完整的 `params/` 和 `assets/`。归一化文件的相对路径、SHA-256 和状态与动作维度须与当前任务匹配。找不到模型时，先核对 `config.json` 里的 `dagger.model_norm_relative` 和 `dagger.model_norm_sha256`。

若模型已在项目外，例如家目录下的 `checkpoints/`，可从项目根目录指定扫描位置，避免重复复制权重。

```bash
YAM_CHECKPOINTS="$HOME/checkpoints" bash launch.sh dagger-ui
```

选择其他模型无需修改默认配置。若要同时更换 `doctor` 和 `server --plug` 使用的默认模型，请将 `dagger.model_checkpoint` 设为完整步数目录的绝对路径或相对项目根目录的路径，并同步更新 `dagger.model_step`。
