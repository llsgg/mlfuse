# MLFuse 复现版与离散选源版

| 版本 | 源码 | 已训练权重 |
|---|---|---|
| MLFuse 复现版 | [reproduction](reproduction)，对应本地标签 reproduction-success | [MSRS 101 轮](reproduction/weights/msrs_epoch_100.pth) · [历史 MIX 501 轮](reproduction/weights/mix_epoch_500.pth) |
| 离散选源版 | [discrete_source](discrete_source)，保留 CMK 并对两个源候选做二元图割 | [MSRS 101 轮](discrete_source/weights/msrs_epoch_100.pth) |

复现版保留了官方网络；固定 Sobel 核随模型迁移到 CPU 或 GPU。另可从[作者仓库的固定提交下载官方权重](https://github.com/jialei-sc/MLFuse/blob/f40dccbbca79de063dbec44169beacfffbca7bc4/model/model_fuse.pth)，其 SHA-256 为 9b3133d60710d5dc1b73777d2719de6d5940e9140140dead58a06d421fd489ed。

## 换服务器与推理

已验证环境是 Linux、Python 3.8、PyTorch 1.7.0+cu110。安装 requirements.txt 后，在仓库根目录校验权重。两个模型均以可见光为第一输入、红外为第二输入。命令接受单对文件或两个同名 PNG 目录，默认使用对应的 MSRS 权重。GPU 推理可加 --device cuda。

```bash
git clone https://github.com/llsgg/mlfuse.git
cd mlfuse
python -m pip install -r requirements.txt
sha256sum -c CHECKPOINTS.sha256
python infer.py discrete_source --vis /data/MSRS/test/vi --ir /data/MSRS/test/ir --out fused/discrete
python infer.py reproduction --vis /data/MSRS/test/vi --ir /data/MSRS/test/ir --out fused/reproduction
```

## 训练与结果

正式实验仅以 MSRS 训练集 1083 对从零训练，101 轮、batch 16、Adam、初始学习率 0.0001、权重衰减 0.00005、seed 3；epoch_100.pth 为第 101 轮。数据由使用者在新服务器准备。训练根目录下需要四个同名 PNG 目录 img1（可见光）、img2（红外）、vsm_img1、vsm_img2（对应显著图）。

```bash
CUDA_VISIBLE_DEVICES=0 python discrete_source/train.py --root /data/MSRS/prepared --exp_name SourceBandCut --epoch 101 --batch_size 16 --optimizer ADAM --lr 0.0001 --wd 0.00005 --seed 3
CUDA_VISIBLE_DEVICES=0 python reproduction/train.py --root /data/MSRS/prepared --exp_name MSRS101_base --epoch 101 --batch_size 16 --optimizer ADAM --lr 0.0001 --wd 0.00005 --seed 3
```

两版的 MSRS 361 对逐图指标与均值在各自的 results 目录。离散版在七列中超过外部参照四列；全部精度见[逐项对照](discrete_source/results/endpoint_comparison.json)。[历史 MIX 配方和复现记录](reproduction/REPRODUCTION.md)另列。

## 七指标评测

先用 infer.py 保存融合图，再从仓库根目录运行 evaluate.py。两版共用 EN、SD、MI、SCD、VIF、Qabf 和 FMI_pixel 的归档实现。脚本将磁盘上的图像转为 8 位灰度；浮点指标使用 float64。FMI_pixel 采用原始像素特征和 3×3 窗口，七项均值均按图像等权计算。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python evaluate.py --msrs \
  --vis /data/MSRS/test/vi --ir /data/MSRS/test/ir \
  --fused fused/discrete --out scores/discrete --workers 4
```

评测复现版时，将 fused/discrete 和 scores/discrete 换为 fused/reproduction 和 scores/reproduction。输出 per_image.csv 和 means.json。--msrs 会严格核对 361 张测试图的文件名和顺序，并支持归档的 fusion_0.png 至 fusion_360.png。评测其他已配准目录时，去掉 --msrs，三个目录使用完全相同的 PNG 文件名。
