# MLFuse 红外与可见光融合实验

当前基线为离散选源版。MSRS 1083 对正式训练 101 轮，361 对测试结果为 4/7。EN、VIF、Qabf 尚未超过参照。最后一轮双源共有灰度分布预检在 24 张训练侧整图上得到 ΔEN +0.04147 bit，但 Qabf 与 FMI_pixel 在全部 24 张下降，实验止于两次更新。下一次候选是利用另一源的亮度顺序拆分并列灰度，尚未实现。

## 新服务器

1. 使用 Python 3.8，安装 requirements.txt 中的依赖。已验证环境为 PyTorch 1.7.0+cu110；训练侧筛选可以在 CPU 运行。
2. 将已有的 MSRS 数据放在 data/MSRS 下，或在仓库根目录执行下面的命令。输入树应有 train/vi、train/ir、test/vi、test/ir，训练集包含 1083 对。
3. 运行预检脚本；它会覆盖本次运行所在检出目录中的对应实验结果，建议使用新的 clone。

```bash
mkdir -p data
ln -s /实际路径/MSRS data/MSRS
python -m pip install -r requirements.txt
bash results/msrs_exposure_envelope/shared_histogram/run.sh
```

正式离散版评测用 readout=discrete_source_band 和 without_egl_ssd=True，权重为 results/msrs_exposure_envelope/discrete_101/runs/SourceBandCut_20261204_055739/checkpoints/epoch_100.pth。模型输入顺序为可见光、红外。预检模型的入口为 shared_histogram。预检使用同一份模型评分代码、旧版初始化核对权重和归档的留出名单。运行环境可通过 PYTHON 指定解释器。

- [正式离散版逐指标结果](results/msrs_exposure_envelope/discrete_101/endpoint_comparison.json)
- [双源灰度实验与逐图结果](results/msrs_exposure_envelope/shared_histogram/)
- [上一轮可见光写入记录](results/msrs_exposure_envelope/vis_rank_exposure/实验记录.md)
- [排序曝光实验](results/msrs_exposure_envelope/rank_exposure/实验记录.md)
- [原项目说明](README-upstream.md)

历史实验目录保留原脚本与路径作为记录；上述双源灰度入口已经移除旧服务器路径依赖。完整数据集、Conda 环境、批量融合图及其他项目的论文稿需要单独迁移。
