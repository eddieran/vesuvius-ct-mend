# 在 PHerc. 139 两个片段上复现第二版纸面

2026-12-27 · [三版墨迹对照](../../outputs/ink-bridge-view/index.html) · [原实验](study.md) · [w035 校准计划](centered-plan.md) · [w043 迁移计划](w043-plan.md)

**同一套计算在两处不同网格上复现了官方表面体的全部 34,865,152 个灰度值。** 边界是 PHerc. 139 的指定网格和指定 76 个内部块。输入含公开网格。这里复现的是公开采样方式，无法据此断定网格在真实纸层上，也没有恢复新文字。

## 从 14.36% 到新版坐标

最早 14.36% 是旧网格上一块 128 × 128 窗口与存档的墨迹阈值分歧。改用双线性位置、最近节点法向、截断、模拟单精度运算后，分歧从 2,352 依次降至 932、128、17、0。见[初次消融](../curvature.md)。新版实验沿用这四项。下表的灰度差异是另一个量。

新版 TIFXYZ 的网格点数除以内部比例不再是整数。依据 [QuadSurface 的网格中心](https://github.com/ScrollPrize/villa/blob/87757aa400e795582c5bb4203386d62fc1246373/volume-cartographer/core/src/QuadSurface.cpp#L281-L296) 和 [渲染端画布的位置](https://github.com/ScrollPrize/villa/blob/87757aa400e795582c5bb4203386d62fc1246373/volume-cartographer/apps/src/vc_render_tifxyz.cpp#L335-L345)，网格中心以 float32 存储，减去整数画布的像素中心。两个轴独立取值。保持四像素边缘、法向、插值、模型与阈值不变。

```python
phase = float(np.float32(nodes * 0.5 / float(np.float32(scale)))) - (pixels - 1) / 2
```

| 片段 | 网格高 × 宽 | 画布高 × 宽 | 纵向偏移 | 横向偏移 |
|---|---:|---:|---:|---:|
| w035 旧版 |291 × 262|5820 × 5240|0.5|0.5|
| w035 T2 |283 × 255|5801 × 5227|0.73486328125|0.736328125|
| w043 T2 |297 × 395|6088 × 8097|0.734130859375|0.728759765625|

## 分开报告校准、复核和迁移

| 区域 | 28 层灰度总数 | 固定半像素不一致 | 按轴居中不一致 |
|---|---:|---:|---:|
| w035 先试的 4 块 |1,835,008|1,271,152|0|
| w035 其余 60 块 |27,525,120|19,917,058|0|
| w043 低曲率 4 块 |1,835,008|1,467,906|0|
| w043 中曲率 4 块 |1,835,008|1,459,422|0|
| w043 高曲率 4 块 |1,835,008|1,344,965|0|

w035 是事后校准，初始 64 块的总体误差已知。左上角四块用来核查推导。完整网格重算的 1,048,576 个墨迹分数与上次存档预测逐元素相等，初始为 34,587 处跨阈值。见[校验记录](../../outputs/ink-bridge-centered/reports/centering.json)。

w043 沿用[历史预选位置](../curvature/plan.json)的全部 12 个起点与原曲率分组，没有按新版曲率重排。读取新版参考像素前，先封存两种渲染的 24 个输出，不用墨迹模型或标签。新脚本再从登记的 116 项公开输入独立生成并逐一核对[原始预测摘要](w043-predictions.sha256)。[逐块结果](../../outputs/w043-replay/metrics.json)与第一次测量逐项相同。两个片段仍来自同一件实物。

## 同一批 633 个隐去的节点对模型的影响

九处同时修补。两次 T2 渲染使用字节一致的四套候选坐标。固定原方案的标称最近节点区域，隔离渲染变化，约四分之一像素的移动没有改变评测区域。统计按 265,814 个区域内像素汇总，模型输出 ≥ 0.5 为阳性。分歧均相对于校准后的完整网格，后者与存档一致。

| 方法 | 三维 RMSE，体素 | 最差节点，体素 | 阈值分歧 | 分歧率 |
|---|---:|---:|---:|---:|
| CT Mend 2.1 |1.581|5.426|17,223|6.48%|
| Gapfill |2.345|9.659|27,359|10.29%|
| 原生 VC3D |4.512|16.507|35,852|13.49%|
| 方向先验 |2.321|9.571|22,329|8.40%|

CT Mend 与 Gapfill 逐孔比较为七处更少、一处持平、一处更多。08 号孔两者分别为 4,472 与 3,021。与 VC3D 比为六处更少、一处持平、两处更多。区域内像素空间相关，不能按独立观测推断显著性。新版不套用旧标签。旧版有限的监督区域中 Gapfill 的 F₀.₅ 为 0.9409，CT Mend 为 0.9148。旧版 01 的 24 个阳性全部漏检。不能把减少阈值分歧写成提升辨字率。

## 本机复验

在项目目录运行 `make check-centered`。轻量复验只需 Python 3.11 与 requirements-repair.txt，运行 `python replay_w043.py --out outputs/another-w043 --online` 可取得 116 项登记文件并与预测锁核对。已缓存则省略联网参数。w035 重算需原 T2 批次、模型、旧版网格与锁定源码。原对照脚本仅接受最初 T2 预测摘要，新机器的复跑另作比较。T2 是研究适配器，原包通用导出命令仍限制 0.05 网格。

| 目录 | manifest.sha256 的 SHA-256 |
|---|---|
| outputs/ink-bridge-centered |23b753f3d663dc32b163e427b88aa4214150060c5ceb52d672479e69db761ab8|
| outputs/w043-replay |a535f4c60741dde12d148e9bfdf322d47411ffafb285eebca3ad046a275db15f|
| outputs/ink-bridge-view |75407e6231dd3a73f87adf4c1aed19656879e4f1d2894aa11fde562b101513a5|
| outputs/qa/hold-w043 |4064893a4d70e4cc29a8d60e7afd48b84af8651b56995376e6ab3be95f15ac8d|
| outputs/qa/render-t2-dev |ebdec165e9a022eda62b05beb760602a87de5a423bd01cd894be9a1c017ce3ac|

数据源为 Giorgio Angelotti 等的 [Vesuvius Challenge CT Scans of Herculaneum Papyri](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/)，按 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 做局部遮挡、重采样及可视化。模型与算法的使用条件独立。
