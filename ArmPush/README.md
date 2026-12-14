# ArmPush：机械臂推方块（稀疏 reward）+ probly 不确定性探索

Franka Panda 机械臂在 PyBullet 中学习把方块推进目标区。每回合方块位置、方块朝向、目标方向和机械臂起点都随机。
只有方块中心进入目标区（半径 4 cm）才得到 reward 1，其余都是 0，没有任何引导分。
机械臂没有写死的脚本，每一步由 RL 选择指尖朝 8 个水平方向之一移动 2.5 cm，每回合最多 50 步。

研究问题：在探索困难的稀疏 reward 任务上，使用 probly ensemble 的不确定性来探索，能否让机械臂学得更快、更稳？

## 文件

| 文件 | 作用 |
|---|---|
| `arm_push_env.py` | PyBullet 环境（接口与 SlideStop 相同：`reset(seed)`、`step(action)`），三档难度，附带一个手写推动脚本用于检查任务可解 |
| `agents.py` | DQN 与 probly ensemble agent（4 个变体，见下） |
| `train.py` | 训练，训练过程中定期在固定测试布局上做 greedy 评估，可并行 |
| `analyze.py` | 汇总：学习曲线图、AUC、最终成功率、达到阈值所需步数、配对检验 |
| `watch.py` | 打开 PyBullet 窗口观看训练好的模型、手写脚本或随机策略 |
| `test_env.py` | 环境与 agent 的快速自检 |

## 对比的方法

| 变体 | 网络 | 探索方式 | 作用 |
|---|---|---|---|
| `dqn` | 1 个 | ε-greedy | 基准 |
| `ens_eps` | 5 个（probly ensemble） | ε-greedy（按平均 Q） | 控制组：网络和 probly 方法一样，但不用不确定性 |
| `ens_ts` | 5 个 | 每回合随机抽一个成员，整回合按它行动 | **probly 主方法**（Bootstrapped DQN / Thompson 式深度探索） |
| `ens_ucb` | 5 个 | `mean + beta * sigma`，sigma 来自 probly 的认知不确定性 | probly 第二方法 |

所有方法前 5000 步都随机行动（相同起点），之后按各自规则探索。评估一律关闭探索，按平均 Q 取 greedy。
**判断"不确定性有没有用"，主要看 `ens_ts` / `ens_ucb` 对比 `ens_eps`**；对比 `dqn` 时，结果还混入了"5 个网络"本身的影响。

## 难度

| 难度 | 方块到目标的距离 |
|---|---:|
| easy | 10 cm |
| medium | 17 cm |
| hard | 24 cm |

预期：难度越高，随机探索越难碰到成功，DQN 越吃力，probly 的优势应越明显。

## 安装

需要 Python 3.10 以上（SlideStop 用的是 3.12）。在本文件夹打开终端：

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows；macOS/Linux 用 source .venv/bin/activate
pip install -r requirements.txt
python test_env.py              # 自检，约 1 分钟
python watch.py --scripted      # 看手写脚本怎么推（会弹出窗口）
```

## 推荐的实验步骤

**第 1 步：确认难度合适（只跑 DQN）**

```bash
python train.py --variants dqn --difficulties easy medium hard --seeds 7 17 27 --steps 150000 --workers 3
python analyze.py
```

希望看到的情况：easy 上 DQN 能学会，hard 上明显吃力，但不是完全没有成功。
如果 hard 上 DQN 也很轻松，就加大距离（改 `arm_push_env.py` 里的 `DIFFICULTIES`）；
如果 easy 上 DQN 也完全学不会，就增加 `--steps` 或缩小距离。

**第 2 步：小规模对比**

```bash
python train.py --variants dqn ens_eps ens_ts ens_ucb --difficulties medium --seeds 7 17 27 --workers 4
python analyze.py
```

**第 3 步：正式实验（10 个 seed，事先固定主指标：AUC）**

```bash
python train.py --variants dqn ens_eps ens_ts ens_ucb --difficulties easy medium hard ^
    --seeds 7 17 27 37 47 57 67 77 87 97 --steps 150000 --workers 4
python analyze.py
```

（Windows 终端用 `^` 换行，macOS/Linux 用 `\`。）已完成的 run 会被自动跳过，中断后直接重跑同一条命令即可继续。

## 输出与指标

每个 run 输出到 `results/<难度>/<方法>_seed<seed>/`：

- `eval_curve.csv`：每 10,000 步在 30 个固定测试布局上的 greedy 成功率
- `training.csv`：每个训练回合是否成功、探索时偏离 greedy 的比例、平均 sigma
- `config.json`、`model.pt`

`analyze.py` 计算的指标：

| 指标 | 含义 |
|---|---|
| **AUC（主指标）** | 学习曲线下面积，即所有评估点成功率的平均。既奖励学得好，也奖励学得早 |
| 最终成功率 | 最后一次评估的成功率 |
| 达到阈值的 seed 数 | 多少个 seed 的成功率达到过 50%（稳定性） |
| 达到阈值所需步数 | 学得多快；没达到的 seed 记为总步数 |

并对相同 seed 做配对 t 检验和 Wilcoxon 检验，输出到 `results/summary.md`，学习曲线保存为 `results/learning_curves_<难度>.png`。

## 计算量参考

在单个 CPU 核心上，每 1 万步 DQN 约 45 秒，ensemble 约 90 秒，具体取决于电脑。
150,000 步的一个 run：DQN 约 11 分钟，ensemble 约 23 分钟。
第 3 步完整跑完（4 方法 × 3 难度 × 10 seed = 120 个 run）单核约 40 小时，用 `--workers` 按 CPU 核数并行可大幅缩短。

## 需要注意的限制

- 5 个网络的计算量是 1 个网络的约 5 倍，相同的环境步数不等于相同的计算量。
- `ens_ts` 和 `ens_ucb` 在热身之后不再使用 ε 随机动作，因此与 `ens_eps` 的差别包括"是否用不确定性"和"是否有 ε 随机"两方面。
- 机械臂只在水平面移动，手指保持闭合，高度固定；这是推动任务的常见简化。
- 训练曲线 `training.csv` 包含探索动作；判断是否学会请看 `eval_curve.csv`（greedy）。
