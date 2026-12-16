# 王嘉乐复核记录（交接王祎）

## 复核提交与可复现命令

- **复核提交**：`b5a16e9965fccb1ee2cfb5673557c34d45dab29d`（`b5a16e9`，`Merge pull request #6 from Delario17/wy/final-research-analysis`）
- **提交说明**：项目原有代码、结果表与研究文档均未改动，本次仅提交 `results/review-quick/` 下的四份复核材料（`verify.py`、`evidence.txt`、`report.md`、`handoff.md`）；`quick` 生成物保留在本地，不纳入提交。
- **运行命令**（校验命令默认输出至终端，避免覆盖已跟踪的 `results/review-quick/evidence.txt`）：
  - 项目标准环境（已按 `requirements.txt` 安装依赖）：
    ```sh
    python -B run_experiments.py --mode quick --output results/review-quick
    python -B results/review-quick/verify.py
    ```
  - 本机不改 `.venv` 的隔离复现推荐命令（本机 `PATH` 无 `python`，`.venv` 仅含 PyTorch 2.12.0 未装 `matplotlib`；复现建议使用 `mktemp -d` 创建独有临时目录并搭配 `PYTHONPATH`，本次实际执行使用隔离临时目录 `/tmp/review-quick-mpl` 并在完成后清理）：
    ```sh
    TMP_DIR=$(mktemp -d)
    uv pip install --target "$TMP_DIR/site" --python .venv/bin/python matplotlib==3.10.6
    PYTHONPATH="$TMP_DIR/site" MPLCONFIGDIR="$TMP_DIR/cache" .venv/bin/python -B run_experiments.py --mode quick --output results/review-quick
    PYTHONPATH="$TMP_DIR/site" MPLCONFIGDIR="$TMP_DIR/cache" .venv/bin/python -B results/review-quick/verify.py > "$TMP_DIR/evidence.txt"
    rm -rf "$TMP_DIR"
    ```
- **运行结果与环境说明**：`run_experiments.py --mode quick --output results/review-quick` 正常退出（退出码 `0`，输出 `results/review-quick 3072 rewrites`），完整生成 `raw/rho_{0.0,0.9,0.99}_seed_0.csv.gz`（3,072 条重写记录）、`by_seed.csv`、`summary.csv`、`config.json` 与 `main.png`（118,924 字节，PNG 头校验通过）。本机运行环境为 Python `3.10.21` / PyTorch `2.12.0` / 隔离 `matplotlib==3.10.6`（完整扫描 `results/full/config.json` 为 Python `3.13.3` / PyTorch `2.10.0+cpu`）；清理临时目录后 `.venv` 保持原样未改，裸跑 `.venv/bin/python -B results/review-quick/verify.py` 同样全部断言通过。完整五种子统计以 `results/full/` 为准。

---

## 一、完整配置独立重算与对照结果（容差 `1e-12`）

先从 `results/full/by_seed.csv`（1,260 行 = 4 方法 × 7 档 `rho` × 3 档 `budget` × 5 种子 × 3 分组）独立按五种子等权均值和样本标准差重算 252 条汇总，再对照 `results/full/summary.csv` 和 `docs/线性注意力中的记忆更新与串扰抑制.md#结果复核`：

1. **汇总表重算对照**：252 行键集合、`seeds`、`count` 均完全一致；全部 `252 × 14` 个浮点项最大绝对偏差 **`6.836408e-17`**（`additive, rho=0.95, budget=2, same_group_diff_key, protected_drift_std`），所有均值列最大偏差 `0.0`。
2. **同组异键配对（排除 `rho=0` 正交对照）**：实际配对 **18 个配置、90 对逐种子结果**（`delta` 与 `projection` 每对事件数 0 差异）。独立重算、`summary.csv` 及文档复核代码（退出码 0）三方计数 100% 一致：

| 指标（单键投影相对普通 Delta Rule） | 18 配置（更低 / 持平 / 更高） | 90 对逐种子（更低 / 持平 / 更高） | 关键边界差值 |
| --- | :---: | :---: | --- |
| `target_error` | **0 / 2 / 16** | 0 / 13 / 77 | 持平配置确为 `(0.25, 4)` 差 `-5.96e-17`、`(0.5, 4)` 差 `-5.81e-17`；其余 16 配置最小正差 `1.41e-05`（`rho=0.75, B=4`，其 seed 2/3/4 持平） |
| `other_mean_drift` | **18 / 0 / 0** | **90 / 0 / 0** | 配置级最大负差 `-1.01e-02`，逐种子最大负差 `-1.01e-02`（`rho=0.25, B=1, s=4`） |
| `protected_error` | **18 / 0 / 0** | 90 / 0 / 0 | 配置级最大负差 `-9.75e-02`（`rho=0.25, B=1`） |
| `other_mean_error` | **18 / 0 / 0** | 90 / 0 / 0 | 配置级最大负差 `-3.85e-02`（`rho=0.25, B=1`） |
| `applied_norm` | **0 / 0 / 18** | 0 / 0 / 90 | 配置级最小正差 `1.53e-03`（`rho=0.25, B=1`） |

   - 正交对照 `rho=0`：`same_group_diff_key` 与 `cross_group` 各 15 对逐种子，两方法在 7 项指标上的最大绝对差分别为 `4.440892e-16` 和 `2.220446e-16`。
3. **几何漂移公式核对**（含同组、跨组及正交对照）：
   - `results/full/by_seed.csv`（420 条）：最大偏差 **`3.261280e-16`**（`projection, rho=0.99, B=4, seed=1, same_group_diff_key`）。
   - `results/full/summary.csv` 与独立重算汇总（84 条）：最大偏差 **`3.122502e-16`**（`projection, rho=0.99, B=4, same_group_diff_key`）。
   - 文档引用数字核对：`rho=0.99, B=2` 投影同组 `count=15309`、`scaled_rate_mean=1.0`、`other_mean_drift_mean=0.02551972338`（与理论值偏差 `1.56e-16`）；跨组均值 `0.314327 / 0.293465`（文档 `0.3143 / 0.2935`）及 README 表格数值均一致。
4. **加法写入、预算 1 有效缩放率**：
   - `by_seed.csv` 实际 **105 条**（7 `rho` × 5 `seed` × 3 `group`）：非零条数 `0`，最大 `|scaled_rate| = 0.0`（`max |applied_norm - 1.0| = 1.11e-16`）。
   - `summary.csv` 实际 **21 条**（7 `rho` × 3 `group`）：`scaled_rate_mean` 与 `scaled_rate_std` 非零条数均为 `0`，最大绝对值均为 `0.0`。

---

## 二、快速实验原始记录抽查（`rho=0.99, budget=2, seed=0`，两方法同事件）

全量 `results/review-quick/raw/*.csv.gz` 共 3,072 条重写记录，1,536 条 `delta`/`projection` 逐步几何漂移公式最大偏差 `3.989864e-16`；从 `raw` 重算 `quick/by_seed.csv` 最大偏差 `4.440892e-15`，`quick/by_seed.csv` 与 `quick/summary.csv` 偏差 `0.0`。独立重放目标步与 `raw/rho_0.99_seed_0.csv.gz` 所有字段最大偏差均为 **`0.0`**。

### 1. 同组重写抽查：`seed=0, seq_id=0, step=25`（`prev/protected_key_id=19 -> key_id=21`，同属 group 3，`pair_cosine=0.99`）

其余 22 个键中恰有 **4 个**与当前键同组（`[18, 20, 22, 23]`，与 $k,p$ 余弦均为 `0.99`），18 个属其余三组（`[0..17]`，与 $k,p$ 正交，最大内积 `1.11e-16`）。

| 指标 | 普通 Delta Rule (`delta`) | 单键投影 (`projection`) |
| --- | ---: | ---: |
| 写前残差范数 $\|e\|_2$ | `1.665807685934` | `0.906982528496` |
| `candidate_norm` | `1.665807685934` | `6.429428677215` |
| `applied_norm` | `1.665807685934` | `2.000000000000` |
| `scale` / `was_scaled` | `1.0` / `False` | `0.311069630042` / `True` |
| `target_error` | `1.463042e-16` | `0.624847808902` |
| `protected_drift` | `1.649149609074` | `1.171420e-16` |
| `protected_error` | `1.649149609074` | `1.532285565634` |
| `other_mean_drift` | `0.299845383468` | `0.025519723380` |
| `other_mean_error` | `1.176974363270` | `1.102756836375` |
| `num_other_keys` | `22`（4 同组 + 18 异组） | `22`（4 同组 + 18 异组） |

- **公式代入与偏差**（记 $s=\sqrt{1-0.99^2}=0.141067359797$）：
  - `delta`：候选与实际范数 $A_D=\|e\|_2=1.665807685934$（偏差 `4.44e-16`）；目标误差 $\max(0, 1.665808-2)=0$（偏差 `1.46e-16`）；保护键漂移 $0.99 A_D = 1.649149609074$（偏差 `4.44e-16`）；其他键平均漂移 $D_D = \frac{4}{22}\times 0.99 \times 1.665807685934 = 0.299845383468$（偏差 `1.11e-16`；4 同组键各漂移 `1.649150`，偏差 `4.44e-16`）。
  - `projection`：候选范数 $\|e\|_2/s = 0.906982528496/0.141067359797 = 6.429428677215$（偏差 `1.78e-15`）；实际范数 $A_P=\min(\text{cand}, 2)=2.0$（偏差 `6.66e-16`）；目标误差 $\max(0, 0.906982528496 - 2s)=0.624847808902$（偏差 `1.11e-16`）；保护键漂移 $0$（偏差 `1.17e-16`）；其他键平均漂移 $D_P = \frac{4}{22}\times \frac{0.99}{1.99}\times s \times 2.0 = 0.025519723380$（偏差 `4.51e-17`；4 同组键各漂移 `0.140358`，偏差 `8.33e-17`）。
- **读取误差来源验证**：向量分解恒等式 $(S_{\text{after}}q - v_{\text{latest}}) = (S_{\text{before}}q - v_{\text{latest}}) + \Delta S q$ 最大偏差 `4.25e-16`。
  - 保护键 `key=19`：`delta` 在 step 24 写后目标误差为 `1.83e-16`（写前误差 ≈ 0），本步 `protected_error`（`1.649150`）与 `protected_drift`（`1.649150`）差 `2.22e-16`（在容差内一致），读取误差主要来自本步漂移；`projection` 在 step 24 留下目标误差 `1.532286`，本步漂移 `1.17e-16` ≈ 0，写后 `protected_error`（`1.532286`）与写前误差差 `4.44e-16`（在容差内一致），证明读取误差来自上步遗留残差。
  - 其余 22 键：两种方法的 18 个异组键本步漂移均 $\le 1.87\times 10^{-16}$，写前后误差最大变动 $\le 4.44\times 10^{-16}$（在容差内未变化），但写后平均读取误差仍达 `1.134855`（`delta`）和 `1.122350`（`projection`），来源于更早历史累积残差；4 个同组键则由写前误差（`1.486783` / `0.985119`）叠加本步漂移向量得到写后误差（`1.366513` / `1.014589`）。

### 2. 跨组重写抽查：`seed=0, seq_id=0, step=36`（`prev/protected_key_id=23` group 3 -> `key_id=3` group 0，`pair_cosine=1.39e-16`）

其余 22 个键中恰有 **5 个**与当前键同组（group 0：`[0, 1, 2, 4, 5]`，与 $k$ 余弦 `0.99`），17 个异组（其中 5 个与保护键同属 group 3：`[18..22]`，12 个属 group 1/2：`[6..17]`，与 $k$ 最大内积 `1.11e-16`）。

| 指标 | 普通 Delta Rule (`delta`) | 单键投影 (`projection`) |
| --- | ---: | ---: |
| 写前残差范数 $\|e\|_2$ | `1.398926855394` | `1.401017836436` |
| `candidate_norm` | `1.398926855394` | `1.401017836436` |
| `applied_norm` | `1.398926855394` | `1.401017836436` |
| `scale` / `was_scaled` | `1.0` / `False` | `1.0` / `False` |
| `target_error` | `2.505700e-16` | `2.658602e-16` |
| `protected_drift` | `1.749922e-16` | `1.200348e-16` |
| `protected_error` | `2.447375e-16` | `0.776893493597` |
| `other_mean_drift` | `0.314758542464` | `0.315229013198` |
| `other_mean_error` | `1.276630943563` | `1.140890128038` |
| `num_other_keys` | `22`（5 同组 + 17 异组） | `22`（5 同组 + 17 异组） |

- **公式代入与偏差**（跨组时 $c=k^\top p=0$，两方法写入方向均等于 $k$，差异仅源于历史状态导致的不同写前残差）：
  - `delta`：$A_D = \|e_D\|_2 = 1.398926855394$（偏差 `0.0`），目标误差与保护键漂移预测为 `0`（偏差 `2.51e-16` / `1.75e-16`），其他键平均漂移 $D_D = \frac{5}{22}\times 0.99 \times 1.398926855394 = 0.314758542464$（偏差 `1.67e-16`；5 同组键各漂移 `1.384938`，偏差 `2.22e-16`）。
  - `projection`：$A_P = \|e_P\|_2 = 1.401017836436$（偏差 `4.44e-16`），目标误差与保护键漂移预测为 `0`（偏差 `2.66e-16` / `1.20e-16`），其他键平均漂移 $D_P = \frac{5}{22}\times 0.99 \times 1.401017836436 = 0.315229013198$（偏差 `0.0`；5 同组键各漂移 `1.387008`，偏差 `2.22e-16`）。
- **读取误差来源验证**：向量分解恒等式最大偏差 `5.26e-16`。
  - 保护键 `key=23`：本步跨组正交，两方法 `protected_drift` 均约 `1e-16`。`delta` 上步（step 35）写后误差 `1.76e-16`，写后 `protected_error` 为 `2.45e-16`（在容差内与零一致）；`projection` 上步遗留目标误差 `0.776893`，本步写后 `protected_error` 为 `0.776893`（与写前误差在容差内一致，差 `0.0`），再次印证读取误差保留了先前写入残差。
  - 其余 22 键：17 个异组键本步漂移均 $\le 1.63\times 10^{-16}$、写前后误差最大变动 $\le 4.44\times 10^{-16}$，但写后平均读取误差仍为 `1.248904`（`delta`）和 `1.080219`（`projection`）；5 个与当前键同组的键写前平均误差 `1.035964` / `1.009007`，经本步单键漂移 `1.384938` / `1.387008` 后变为 `1.370902` / `1.347172`。

---

## 三、待处理差异与交付范围

- **待处理数据/文档差异**：**无**。所有计数、统计方向、几何公式、加法写入预算 1 有效缩放率及抽查步指标均在 `1e-12` 容差内完全通过（实测最大偏差量级 `10^-15 ~ 10^-17`），无需修改仓库原有代码、结果表或研究文档。
- **环境差异备注**：本地 `.venv` 原样保留（Python `3.10.21` + PyTorch `2.12.0`，未写入 `matplotlib`），通过临时目录隔离加载 `matplotlib==3.10.6` 完整跑通 `quick` 绘图并正常退出，完成后已清理临时依赖。与仓库 `results/full/config.json`（Python `3.13.3` + PyTorch `2.10.0+cpu`）存在版本差异，但全部复核断言均在 `1e-12` 容差内通过。
- **提交的四份复核材料**（`results/review-quick/`）：`verify.py`、`evidence.txt`、`report.md`、`handoff.md`。
- **仅保留在本地的 `quick` 生成物**（不提交）：`results/review-quick/` 下的 `raw/*.csv.gz`、`by_seed.csv`、`summary.csv`、`config.json`、`main.png`。
