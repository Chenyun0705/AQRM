
# Complete FP-QME Dynamics

## 1. 计算方法与研究目的

本部分采用完整的 Fokker–Planck quantum master equation（FP-QME），研究 Brownian oscillator（BO）环境下非对称量子 Rabi 模型的自旋动力学。

计算体系由二能级系统和显式谐振子组成，环境的影响通过 FP-QME 中的摩擦、扩散及相关修正项引入。

直接使用完整 Liouvillian 生成元传播联合密度矩阵：

$$
\frac{d\rho(t)}{dt}=\mathcal{L}\rho(t).
$$

对谐振子自由度取偏迹，得到二能级系统的约化密度矩阵，并计算两个自旋观测量：

$$
\langle\sigma_z(t)\rangle
=\mathrm{Tr}[\rho_s(t)\sigma_z],
$$

$$
\langle\sigma_x(t)\rangle
=\mathrm{Tr}[\rho_s(t)\sigma_x].
$$

其中，$\sigma_z$ 表征二能级系统的布居差，$\sigma_x$ 表征两态之间相干性的实部。

通过比较不同摩擦系数、偏置及耦合强度下的动力学，研究强耦合对布居弛豫及自旋相干演化的影响。

## 2. 参数设置

### 2.1 固定参数

| 参数 | 符号 | 数值 |
|---|---|---:|
| 裸振子频率 | $\Omega_0$ | 1.0 |
| 逆温度 | $\beta$ | 1.0 |
| 隧穿参数 | $\Delta$ | 5.0 |
| 振子截断维数 | $N$ | 100 |
| 联合 Hilbert 空间维数 | $2N$ | 200 |
| Liouvillian 矩阵维数 | $(2N)^2$ | 40000 |
| 演化时间 | $t$ | 0–1500 |
| 数据输出时间间隔 | $\Delta t$ | 0.1 |
| 裸耦合强度 | $g$ | 1.0、2.5 |

初始状态取二能级系统的 spin-up 态与参考振子真空态的直积。

### 2.2 扫描参数与任务编号

选取原文章 Fig. 1–3 中的8组参数，每组分别计算 $g=1.0$ 和 $g=2.5$ 下的动力学。

| 对应图号 | 摩擦系数 $\zeta$ | 偏置 $\epsilon$ | $g=1.0$ 任务 | $g=2.5$ 任务 |
|---|---:|---:|---:|---:|
| Fig. 1(a) | 0 | 0 | 0 | 1 |
| Fig. 1(b) | 0.5 | 0 | 2 | 3 |
| Fig. 1(c) | 1.0 | 0 | 4 | 5 |
| Fig. 1(d) | 1.5 | 0 | 6 | 7 |
| Fig. 2(a) | 0 | 2.0 | 8 | 9 |
| Fig. 2(b) | 1.0 | 2.0 | 10 | 11 |
| Fig. 3(a) | 0 | 1.73404357447 | 12 | 13 |
| Fig. 3(b) | 1.0 | 1.73404357447 | 14 | 15 |

当 $\zeta=1$ 时，有效模型的振子频率为

$$
\Omega_{\mathrm{eff}}=0.8670217872367088.
$$

因此，有效模型的整数匹配偏置为

$$
\epsilon=2\Omega_{\mathrm{eff}}=1.7340435744734175.
$$

而 $\epsilon=2$ 对应失谐条件。
总计进行16组独立动力学传播，每组输出两个自旋观测量，共计32条目标动力学曲线。

## 3. 计算代码与数据

| 文件 | 功能 |
|---|---|
| [FPQME_32_dynamics_server.py](code/FPQME_32_dynamics_server.py) | 构建完整 Liouvillian 并传播密度矩阵 |
| [FPQME_32_dynamics.slurm](code/FPQME_32_dynamics.slurm) | 超算阵列任务提交脚本 |
| [task_manifest.csv](code/task_manifest.csv) | 16组计算任务的参数清单 |
| [FPQME_32_dynamics_plot_16.ipynb](FPQME_32_dynamics_plot_16.ipynb) | 数据读取、物理性检查及绘图 |
| [results_15932](results_15932/) | 动力学计算结果 |
| [FPQME_figures_16](FPQME_figures_16/) | 动力学图片 |

计算批次：

- Job 15932：首次动力学计算。
- Job 15993：重新计算任务8、9、12、13。

## 4. 动力学计算结果

蓝线和红线分别对应 $g=1.0$ 和 $g=2.5$。

### 4.1 零偏置条件

| 参数 | $\langle\sigma_z(t)\rangle$ | $\langle\sigma_x(t)\rangle$ |
|---|---|---|
| $\zeta=0$ | ![](FPQME_figures_16/fig1a_sigma_z_raw.png) | ![](FPQME_figures_16/fig1a_sigma_x_raw.png) |
| $\zeta=0.5$ | ![](FPQME_figures_16/fig1b_sigma_z_raw.png) | ![](FPQME_figures_16/fig1b_sigma_x_raw.png) |
| $\zeta=1.0$ | ![](FPQME_figures_16/fig1c_sigma_z_raw.png) | ![](FPQME_figures_16/fig1c_sigma_x_raw.png) |
| $\zeta=1.5$ | ![](FPQME_figures_16/fig1d_sigma_z_raw.png) | ![](FPQME_figures_16/fig1d_sigma_x_raw.png) |

### 4.2 固定偏置 $\epsilon=2$

| 参数 | $\langle\sigma_z(t)\rangle$ | $\langle\sigma_x(t)\rangle$ |
|---|---|---|
| $\zeta=0$ | ![](FPQME_figures_16/fig2a_sigma_z_raw.png) | ![](FPQME_figures_16/fig2a_sigma_x_raw.png) |
| $\zeta=1.0$ | ![](FPQME_figures_16/fig2b_sigma_z_raw.png) | ![](FPQME_figures_16/fig2b_sigma_x_raw.png) |

### 4.3 固定偏置 $\epsilon=1.73404357447$

| 参数 | $\langle\sigma_z(t)\rangle$ | $\langle\sigma_x(t)\rangle$ |
|---|---|---|
| $\zeta=0$ | ![](FPQME_figures_16/fig3a_sigma_z_raw.png) | ![](FPQME_figures_16/fig3a_sigma_x_raw.png) |
| $\zeta=1.0$ | ![](FPQME_figures_16/fig3b_sigma_z_raw.png) | ![](FPQME_figures_16/fig3b_sigma_x_raw.png) |

## 5. 计算状态与发散情况

| 对应图号 | $g=1.0$ | $g=2.5$ |
|---|---|---|
| Fig. 1(a) | 发散 | 发散 |
| Fig. 1(b) | 正常 | 发散 |
| Fig. 1(c) | 正常 | 正常 |
| Fig. 1(d) | 正常 | 正常 |
| Fig. 2(a) | 发散 | 发散 |
| Fig. 2(b) | 正常 | 正常 |
| Fig. 3(a) | 发散 | 发散 |
| Fig. 3(b) | 正常 | 正常 |

16组计算中，9组完成传播并通过约化自旋的采样检查，7组出现非物理数值发散。

发散主要集中在零摩擦系数及部分低摩擦强耦合条件下。重新计算任务8、9、12、13后仍然出现发散。

异常表现包括：

- Pauli 算符期望值超出物理范围 $[-1,1]$；
- 约化密度矩阵出现显著负本征值；
- 数值随时间快速增长，最终出现 Inf 或 NaN。

上述异常结果保留用于分析 FP-QME 在相应参数区域的稳定性，不纳入正常动力学的物理讨论。

## 6. 结果分析

### 6.1 耦合强度对布居弛豫的影响

在零偏置、$\zeta=1$ 的条件下，$g=1$ 时的自旋布居差较快趋近于零，而增大耦合强度至 $g=2.5$ 后，布居弛豫明显变慢。

这一结果说明强耦合能够显著延长二能级系统的布居弛豫时间，并为后续耦合强度扫描提供了依据。

### 6.2 自旋相干性的变化

在 $\zeta=1$、$\epsilon=0$ 的条件下，不同耦合强度对应的长时间 $\sigma_x$ 期望值为：

| 耦合强度 | $\langle\sigma_x(t=1500)\rangle$ |
|---|---:|
| $g=1.0$ | -0.730345 |
| $g=2.5$ | -0.225247 |

增大耦合强度后，自旋横向分量的绝对值明显减小，反映出体系与振子之间的强耦合对自旋相干分量的重整化作用。

### 6.3 非零偏置条件下的动力学

固定 $\zeta=1$、$g=2.5$，比较两种非零偏置：

| 偏置 | $\langle\sigma_z(t=1500)\rangle$ |
|---|---:|
| $\epsilon=2.0$ | -0.713478 |
| $\epsilon=1.73404357447$ | -0.652058 |

两种偏置下的自旋布居演化及长时间极化存在差异。

进一步区分普通偏置依赖与有效模型整数匹配条件的影响，需要结合后续平衡关联谱和偏置扫描结果。

## 7. 总结

完整 FP-QME 动力学表明，耦合强度、摩擦系数和偏置均会影响自旋动力学。其中，强耦合条件下的慢布居弛豫是本部分最值得关注的物理现象。

后续将通过密集的耦合强度扫描及 DEOM 独立计算，进一步研究弛豫时间随耦合强度的变化规律。
