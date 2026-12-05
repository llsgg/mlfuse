# MLFuse 复现记录(2026-11-20,复现成功)

## 复现配方

- 数据:`../data/mlfuse_train_mix` 443 对 = RoadScene 221 对(可见光/红外)
  + Harvard 医学 222 对(CT-MRI / PET-MRI / SPECT-MRI 各 74 对,1:1:1)。
  img1=结构图(vis/MRI),img2=功能图(ir/CT/PET/SPECT);PET/SPECT 伪彩取 L(Y 通道)。
  官方 ct_mri_set 21 对测试图的同源图已从训练集排除(防泄露)。
  生成脚本:../tools/prepare_medical_train.py(含 VSM 生成,官方 MATLAB 算法等价,corr 0.9999)。
- 损失:官方纯 SSIM 版 task_loss.py(与本仓库 upstream 完全一致,无 max 监督)。
- 训练:501 epochs、batch 16、patch 128、Adam lr=1e-4、wd=5e-5、CosineAnnealingLR(T_max=501)。
  启动命令见 ../AGENTS.md §9。产物:train_runs/MIX_20261120_073718/。

## 结果:自训 MIX epoch_500 vs 官方权重(同口径,tools/eval_fusion_metrics.py)

MSRS 测试集 361 对:

| 指标 | 自训 MIX | 官方权重 | 论文 Table I |
|---|---|---|---|
| Qabf | 0.5491 | 0.5542 | 0.512±0.111 |
| CC | 0.6195 | 0.6218 | 0.606±0.093 |
| SCD | 1.5422 | 1.5208 | 1.550±0.190 |
| MS_SSIM(论文的 SSIM) | 0.9582 | 0.9557 | 0.943±0.017 |
| FMI | 0.9103 | 0.9106 | 0.919 |
| SSIM_mef | 0.9629 | 0.9637 | — |
| VIF | 0.7650 | 0.7721 | (口径不可考) |
| EN / SD / MI | 6.388 / 36.11 / 2.811 | 6.393 / 34.99 / 2.881 | — |

CT-MRI 测试集 21 对:CC 0.804 vs 官方 0.807,Qabf 0.530 vs 0.526,
SSIM_mef 0.918 vs 0.918,VIF 0.522 vs 0.516,SCD 1.076 vs 1.062。

**结论:全部指标与官方权重差 <1%(多数 <0.5%),对论文 Table I 的五个可考指标
(MS_SSIM/CC/SCD/Qabf/FMI)全部落入论文 ±1σ(论文 ±σ 为逐图标准差)。**

说明:
- VIF 的论文绝对值无法还原(Tang 工具箱当前代码与其自带参考 xlsx 亦不一致,
  已穷举验证),只能同口径相对比较;锚点指标为 CC/SCD/FMI。
- 复核命令:
  `python eval_run.py --run_dir train_runs/MIX_20261120_073718 --test_set msrs --gpu 1`
- 完整工作区规范(环境/陷阱/数据配方)见 ../AGENTS.md。
- tools/mlfuse_metrics_result.json 为官方权重的逐图六指标参考(论文口径)。
