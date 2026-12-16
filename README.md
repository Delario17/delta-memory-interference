# 线性注意力中的记忆更新与串扰抑制

## 组员与分工

| 成员 | 姓名 | 学号 | 负责内容 |
| --- | --- | --- | --- |
| A | 王祎 | 241250007 | 单键正交投影、公式校验和单步实验 |
| B | 盛浩宇 | 241250008 | 三种对照方法、递归更新接口和共同范数上限 |
| C | 王嘉乐 | 241250004 | 多键序列生成、最新值记录和评测 |
| D | 朱雨乐 | 241250011 | 实验入口、结果汇总与绘图、交叉复现 |

## 保护上一键后，干扰去了哪里？

假设记忆里保存着两场会议的时间。把会议 A 改到周五时，怎样让刚写入的会议 B 仍读出原来的时间？在线性注意力的递归记忆中，多个键共享一个状态矩阵。沿 A 的方向更新矩阵时，与 A 相似的键也会受到影响。我们研究**在相同的单步更新范数上限下，保护上一键要付出什么代价**。

单键投影让上一键的读出保持不变。第三个键受到的影响取决于三个键的相对方向。在三键实验中，原本不受影响的第三键出现漂移。在组内等相似度的 24 键实验中，其他键平均漂移反而下降，代价主要体现在新值写入不足。当相似度为 0.99 时，为完成同样的目标修正，投影所需的更新范数是普通 Delta Rule 的 **7.09 倍**。

## 方法

用矩阵 $S$ 保存记忆，查询单位键 $q$ 时读出 $Sq$。将新值 $v$ 写到单位键 $k$，写前残差为 $e=v-Sk$。固定步长为 1，普通 Delta Rule 的候选更新是 $ek^\top$，因此另一键 $p$ 的读出会改变 $e(k^\top p)$。[线性注意力的递归形式](https://proceedings.mlr.press/v119/katharopoulos20a.html) · [Delta Rule 的矩阵形式](https://papers.nips.cc/paper_files/paper/2024/file/d13a3eae72366e61dfdc7eea82eeb685-Paper-Conference.pdf#page=3)

受 [AlphaEdit 的零空间投影](https://openreview.net/pdf/603d5074d070d2a044477e975703809626e3557e.pdf#page=4)启发，我们保留误差修正，只改变写入方向。设上一事件的键为 $p$，其 ID 与当前键不同。令 $\rho=k^\top p$。要求 $u^\top p=0$ 保护上一键，同时要求 $u^\top k=1$ 保留目标修正。两键不共线时，满足这两个条件的最短方向给出

$$
u=\frac{k-\rho p}{1-\rho^2},\qquad
\Delta S_{\mathrm{proj}}=eu^\top.
$$

在相同的非零残差下，投影候选更新的 Frobenius 范数是普通 Delta Rule 的 $1/\sqrt{1-\rho^2}$ 倍。四种方法的候选更新超过预算 $\tau$ 时都等比缩小到上限。投影仍保护上一键，但目标写后误差变为

$$
\lVert S^+k-v\rVert_2=\max\left(0,\lVert e\rVert_2-\tau\sqrt{1-\rho^2}\right).
$$

首步和连续写入同一 ID 时采用普通 Delta Rule。不同 ID 的键近乎共线、正交分量平方范数不超过 $10^{-12}$ 时，本步矩阵更新取零。[单键投影实现](projected_delta.py) · [推导与边界条件](docs/线性注意力中的记忆更新与串扰抑制.md)

| 写入规则 | 候选更新 | 辅助状态 |
| --- | --- | --- |
| 加法写入 | $vk^\top$ | 无 |
| 普通 Delta Rule | $ek^\top$ | 无 |
| 对角 IA-DeltaNet | $eu^\top$，用历史键逐维平方和预调节并归一化写入方向 | 32 维累加向量 |
| 单键投影 | $eu^\top$，沿与上一键正交的方向写入 | 32 维上一键和一个 ID |

四种方法共用 $16\times32$ 的 CPU `float64` 矩阵，主状态占 4,096 字节。后两种方法各增加 256 字节的辅助张量。对角 IA-DeltaNet 按[原文第 3.4 节式（15）和（16）](https://arxiv.org/html/2611.34985v1#S3.SS4)实现，先用写前累加向量计算方向，再累加当前键的平方。[三种对照实现](baselines.py) · [公共写入接口](memory_updates.py)

## 实验结果

### 三键实验中，第三键为什么会出现漂移？

固定写前矩阵和单位残差，写入 A，保护 B。第三键 C 与 A 正交，却与 B 在 A 的正交补上的投影有重叠。普通 Delta Rule 对 C 的漂移为零。投影为了抵消 B 上的变化，引入了沿这个方向的更新。取 A 和 B 的相似度为 0.99、预算为 2，投影后 B 的漂移小于 $10^{-12}$，C 的漂移为 **1.4001**，A 的写后误差为 **0.7179**。[三键校验](check_projected_delta.py)

![三键实验中的候选更新范数、保护键漂移及第三键漂移](results/three_keys.png)

图中固定残差为 $(0.6, 0.8)$，范数预算为 2。候选更新范数在缩放前计算，两个漂移使用实际应用预算后的更新计算。图中各点使用公共写入接口计算。

### 多键实验中，为什么其他键的平均漂移反而下降？

我们沿用[重复键任务](https://proceedings.mlr.press/v139/schlag21a/schlag21a.pdf#page=7)中读取最新值的目标，构造 4 组、每组 6 个单位键。同组异键的余弦相似度均为 $\rho$，跨组键正交。每条序列先按随机顺序为全部 24 个键各写入一次，再重写 128 步。每步以 75% 的概率选上一键所在组的另一个键，否则从其他组抽取。各方法和预算复用相同的键、单位值向量与写入顺序。[序列生成](sequences.py) · [逐步评测](evaluation.py)

下图只统计连续写入同组异键的重写步。每行对应一个范数上限，误差棒为五个种子间的样本标准差。**漂移**衡量本步写前、写后读出之间的距离，**读取误差**衡量写后读出与最近输入真值之间的距离。两者均用欧氏距离。

![三档范数预算下四种方法的目标写后误差、上一键单步漂移和其余键平均单步漂移](results/full/main.png)

同组重写时，第三个同组键 $q$ 与当前键和上一键的内积都为 $\rho$，所以 $u^\top q=\rho/(1+\rho)$。其余 22 个键中，4 个与当前键同组，18 个与写入方向正交。投影更新缩放到预算上限时，其他键的平均漂移为

$$
D_{\mathrm{other}}=\frac{4}{22}\frac{\rho}{1+\rho}\,\tau\sqrt{1-\rho^2}.
$$

当 $\rho=0.99$、$\tau=2$ 时，全部 15,309 次同组投影重写均触发有效缩放。上式预测 **0.02552**，与[完整汇总表](results/full/summary.csv)一致。下表为该配置的五个种子等权均值，约零表示小于 $10^{-12}$。

| 方法 | 目标写后误差 | 上一键漂移 | 其他键平均漂移 | 上一键读取误差 | 其他键平均读取误差 | 实际更新范数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 加法写入 | 4.6676 | 0.9900 | 0.1800 | 4.6666 | 4.2731 | 1.0000 |
| 普通 Delta Rule | 约零 | 1.3813 | 0.2511 | 1.3813 | 1.1983 | 1.3952 |
| 对角 IA-DeltaNet | 0.0002 | 1.3729 | 0.2880 | 1.3730 | 1.2042 | 1.5322 |
| 单键投影 | 1.0229 | 约零 | 0.0255 | 0.7618 | 1.0480 | 2.0000 |

投影保留了上一键在本步开始时的读出。若上次写入时已留下残差，这次保护也会把残差保留下来。这解释了上一键漂移接近零、读取误差仍有 0.7618 的现象。

### 放宽预算后，谁受益？

固定相似度 0.99，仍只统计同组异键。下表列出单键投影的均值，目标误差一列同时报告种子间样本标准差。

| 预算 | 目标写后误差 | 上一键漂移 | 其他键平均漂移 | 其他键平均读取误差 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.0954 ± 0.0071 | 约零 | 0.0128 | 1.0468 |
| 2 | 1.0229 ± 0.0064 | 约零 | 0.0255 | 1.0480 |
| 4 | 0.7623 ± 0.0054 | 约零 | 0.0510 | 0.9611 |

放宽预算让当前键更接近目标值，也让其他同组键在这一步移动得更多。预算从 2 增至 4 时，其他键平均单步漂移翻倍，相对最新值的平均读取误差却下降了。评价记忆保留需要同时观察这两个量。

## 结论与适用范围

在 6 档正相似度与 3 档预算组成的 **18 个同组配置**中，相比普通 Delta Rule，单键投影的其他键平均漂移、上一键及其他键的最新值读取误差均更低，实际更新范数均更大。目标写后误差在 16 个配置中更大，在预算 4、相似度 0.25 和 0.5 的两个配置中差异小于 $10^{-12}$。[逐种子数据](results/full/by_seed.csv) · [完整推导和复核方法](docs/线性注意力中的记忆更新与串扰抑制.md#结果复核)

上述比较针对合成序列中的单步写入。组内等相似度决定了第三键的串扰系数，换成三键实验的几何关系，漂移就可能增加。这里每步只保护上一键，后续可在非等相似度的键分布上检验哪些键会承担额外漂移。

## 复现实验

完整扫描使用 Python 3.13.3、PyTorch 2.10.0+cpu 和 Matplotlib 3.10.6。所有写入和评测均使用 CPU 上的 `float64`。在仓库根目录运行以下命令。四个校验脚本依次检查公共接口、三种基线、三键投影和序列评测。快速实验和完整扫描可独立运行。

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install -r requirements.txt
python -B check_stage1.py
python -B check_baselines.py
python -B check_projected_delta.py
python -B check_sequence_eval.py
python -B plot_three_keys.py
python -B run_experiments.py --mode quick
python -B run_experiments.py --mode full
```

| 模式 | 同组相似度 | 范数上限 | 种子 | 每个种子和相似度的序列数 | 四种方法合计重写次数 |
| --- | --- | --- | --- | ---: | ---: |
| quick | 0、0.9、0.99 | 2 | 0 | 2 | 3,072 |
| full | 0、0.25、0.5、0.75、0.9、0.95、0.99 | 1、2、4 | 0–4 | 32 | 1,720,320 |

[实验入口](run_experiments.py) 对每个相似度和种子调用一次[序列生成器](sequences.py)，四种方法和各档预算复用相同的键、值与写入顺序。每条序列从零状态开始，先初始化 24 个键，再统计 128 次重写。完整扫描默认使用 4 个进程，可加 `--workers 1` 串行运行。用 `--output 路径` 指定独立输出目录。

结果默认保存在 `results/quick/` 和 `results/full/`。每个目录中的 `config.json` 记录参数和环境，`raw/*.csv.gz` 按相似度和种子保存逐步记录，原始压缩文件在本地生成，不纳入 Git。在对应文件内用方法、预算、序列编号和步编号定位一次写入。

[逐种子结果](results/full/by_seed.csv) 分别统计同组异键、跨组和全部重写。[汇总表](results/full/summary.csv) 对各个种子的均值等权求平均，报告种子间样本标准差。快速实验只有一个种子，标准差留空。执行 `python -B plot_results.py results/full` 可从汇总表重绘主图。

原始记录中的 `was_scaled` 表示写入时实际执行了缩放（`scale < 1`）。汇总表中的 `scaled_rate` 表示有效缩放次数占该组重写次数的比例。预算为正时，只有候选更新范数超过预算加 `1e-12` 才计入，以排除浮点舍入误差。预算为零时计入所有非零候选更新，不设上限时有效缩放率为零。

## 项目文档

| 文档 | 内容 |
| --- | --- |
| [课程作业要求](docs/2026大模型技术基础课程大作业.docx) | 评分、仓库和 Moodle 提交要求 |
| [研究方案](docs/线性注意力中的记忆更新与串扰抑制.md) | 数学推导、对照方法、实验设定和完整参考资料 |
| [写入接口与指标口径](docs/写入接口与指标口径.md) | 状态、辅助变量、缩放和逐步评测示例 |
| [任务分配](docs/任务分配.md) | 四位成员的职责、交付物和交接关系 |
| [实验计划](docs/实验计划.md) | 实施次序、建议日期和各阶段验收标准 |

## 参考文献与开源依赖

1. Widrow 与 Hoff（1960），[Adaptive Switching Circuits](https://isl.stanford.edu/~widrow/papers/c1960adaptiveswitching.pdf#page=4)。第 E 节式（13）给出误差梯度。
2. Katharopoulos 等（ICML 2020），[Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://proceedings.mlr.press/v119/katharopoulos20a.html)。线性注意力的递归形式。
3. Schlag、Irie 与 Schmidhuber（ICML 2021），[Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html)。第 4.2 节的更新规则和第 6.1.2 节的重复键任务。
4. Yang 等（NeurIPS 2024），[Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://papers.nips.cc/paper_files/paper/2024/hash/d13a3eae72366e61dfdc7eea82eeb685-Abstract-Conference.html)。第 2.2 节的矩阵更新式和在线回归解释。
5. Fang 等（ICLR 2025），[AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models](https://proceedings.iclr.cc/paper_files/paper/2025/hash/29c8c615b3187ee995029284702d3f43-Abstract-Conference.html)。第 3.1–3.3 节介绍保护已有知识的零空间投影，启发了本项目的单键约束。
6. Chu 等（2026，arXiv 预印本），[Interference-Aware DeltaNet for Streaming Data](https://arxiv.org/abs/2611.34985)。第 2.2 节分析历史键串扰，第 3.4 节给出本项目采用的对角基线。

### 代码与数据来源

三种基线按 Yang 等和 Chu 等的公式实现。单键投影借鉴 AlphaEdit 的零空间约束，将保护对象设为上一次写入的键。多键实验沿用 Schlag 等重复键任务中读取最新值的目标，由[序列生成器](sequences.py)按固定种子生成键、值和写入顺序，实验无需外部数据集或预训练权重。

核对仓库源码、提交历史和 PR 记录后，未发现直接复制或改编第三方实现的记录。[各模块的源码与提交记录](docs/写入接口与指标口径.md#代码来源与许可证)列出了实现依据和分工。项目直接使用的第三方 Python 包及其许可证如下。

| 依赖 | 用途 | 许可证 |
| --- | --- | --- |
| [PyTorch 2.10.0](https://github.com/pytorch/pytorch/tree/v2.10.0) | 张量计算、随机采样和递归更新 | [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/v2.10.0/LICENSE) |
| [Matplotlib 3.10.6](https://github.com/matplotlib/matplotlib/tree/v3.10.6) | 绘制实验结果 | [Matplotlib License](https://matplotlib.org/3.10.6/project/license.html) |
