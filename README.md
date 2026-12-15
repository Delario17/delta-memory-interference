# 线性注意力中的记忆更新与串扰抑制

## 组员与分工

| 成员 | 姓名 | 学号 | 负责内容 |
| --- | --- | --- | --- |
| A | 王祎 | 241250007 | 单键正交投影、公式校验和单步实验 |
| B | 盛浩宇 | 241250008 | 三种对照方法、递归更新接口和共同范数上限 |
| C | 王嘉乐 | 241250004 | 多键序列生成、最新值记录和评测 |
| D | 朱雨乐 | 241250011 | 实验入口、结果汇总与绘图、交叉复现 |

## 项目背景

线性注意力可以用固定大小的状态矩阵保存上下文中的键值关系。一条旧记录更新时，沿当前键写入的修正也可能改变其他键的读出。**在相同的单步更新预算下，保护一个历史键会怎样影响目标键和其他历史键的读取？**

我们复现 Delta Rule，再把它的写入方向投影到与受保护键正交的子空间。实验比较加法写入、普通 Delta Rule、对角 IA-DeltaNet 和单键投影。先用三个键校验串扰和更新范数的公式，再用共享的多键序列测量目标误差、历史键漂移和最新值读取误差。

## 运行与结果

### 第一阶段接口校验

在仓库根目录使用 Python 3.10 和 PyTorch 2.12.0 CPU 版运行。

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -B check_stage1.py
```

脚本用 `A → B → A` 的手算序列检查写前、写后矩阵、最新值记录和范数上限。写入上限为 `1`，第一步的候选范数刚好等于上限，后两步均触发缩放。第三步重写 A 后，A 的目标误差为 `0.4`，B 的读出漂移为 `0.6`，B 相对最新值的误差为 `0`。全部检查通过时输出 `Stage 1 checks passed.`。

### 统一写入接口

[memory_updates.py](memory_updates.py) 由盛浩宇负责。`initialize(rule, key_dim=..., value_dim=...)` 为每条序列初始化零矩阵 `S`，形状为 `(value_dim, key_dim)`。`read(state, query)` 返回 `S @ query`。

- `write(rule, state, key, value, key_id, max_update_norm=...)` 接收 CPU `float64` 的一维键和值，写入键为单位向量，键 ID 使用整数或字符串。四种方法处理相同序列时使用同一范数上限。传 `None` 可关闭上限，传 `0` 表示本步矩阵更新为零。
- 写入方法实现 `WriteRule` 的三个钩子。`initial_auxiliary` 初始化各自的辅助状态，`candidate_update` 使用 `step.target_before` 和旧辅助状态生成候选更新，`update_auxiliary` 在实际更新应用后返回新辅助状态。钩子把传入的张量和辅助状态当作只读。王祎可在辅助状态保存上一键和 ID，由公共写入入口对投影结果统一缩放。对角 IA-DeltaNet 可在辅助状态保存截至上一步的逐维平方和。
- 写入返回 `state_before`、`state_after`、`applied_update`、`candidate_norm`、`applied_norm`、`scale` 和 `was_scaled`。下一步传入 `state_after`。即使预算为零或候选更新为零，仍会推进辅助状态。
- 评测端独立维护每个 ID 的最新真实值。收到本步 `(key_id, value)` 后，用 `state_after` 的目标读出与当前值计算目标写后误差。历史键单步漂移来自两次读出的差，等价于 `applied_update @ query`。历史键最新值误差来自写后读出与该键最近一次输入值的差。运行端可直接记录实际范数 `applied_norm` 和缩放标记 `was_scaled`。

三种对照方法位于 [baselines.py](baselines.py)，分别实例化 `AdditiveWriteRule()`、`DeltaRule()` 和 `DiagonalIADeltaRule()`。三者均由公共 `write()` 应用范数上限。对角 IA-DeltaNet 以全 1 向量初始化逐维平方和，用截至上一次写入的值计算本步方向，并在本步结束后累加当前键的平方。[论文第 3.4 节](https://arxiv.org/html/2611.34985v1#S3.SS4)

运行 `python -B check_baselines.py` 可检查重复写入、对角状态的初始化与更新顺序，以及公共范数上限。

第二阶段的单键投影使用 `ProjectedDeltaRule()` 接入相同的接口。运行 `python -B check_projected_delta.py` 可复现三键相似度扫描、范数缩放和投影边界校验。[单键投影接入说明](docs/写入接口与指标口径.md#接入单键投影)

多键序列生成与评测由王嘉乐负责（[sequences.py](sequences.py)、[evaluation.py](evaluation.py)）。运行 `python -B check_sequence_eval.py` 可校验 7 步可手算重复键短序列、固定种子多键生成（含随机正交旋转和组内/跨组余弦相似度）以及 `ProjectedDeltaRule` 在快速设定下的评测指标。[序列与评测接入说明](docs/写入接口与指标口径.md#接入序列生成与评测)

## 项目文档

| 文档 | 内容 |
| --- | --- |
| [课程作业要求](docs/2026大模型技术基础课程大作业.docx) | 评分、仓库和 Moodle 提交要求 |
| [研究方案](docs/线性注意力中的记忆更新与串扰抑制.md) | 数学推导、对照方法、实验设定和完整参考资料 |
| [任务分配](docs/任务分配.md) | 四位成员的职责、交付物和交接关系 |
| [实验计划](docs/实验计划.md) | 实施次序、建议日期和各阶段验收标准 |

## 主要参考资料

- Schlag、Irie 和 Schmidhuber 提出了线性 Transformer 中的误差修正写入规则，并在重复键任务中验证了它。[Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html)
- Fang 等人在语言模型参数编辑中使用零空间投影来保护已有知识。[AlphaEdit](https://proceedings.iclr.cc/paper_files/paper/2025/hash/29c8c615b3187ee995029284702d3f43-Abstract-Conference.html)
- Chu 等人在 arXiv 预印本中分析了 DeltaNet 的历史键串扰，并提出基于历史键二阶矩的写入方向。[Interference-Aware DeltaNet for Streaming Data](https://arxiv.org/abs/2611.34985)
