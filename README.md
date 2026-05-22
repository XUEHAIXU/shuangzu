# Stage-Wise CMORL

基于阶段化奖励塑造（Stage-Wise Reward Shaping）的约束多目标强化学习框架，用于让 Go1（四足）和 H1（人形）机器人完成 Back-Flip、Side-Flip、Side-Roll、Two-Hand Walk 等高动态动作。

> 论文：[Stage-Wise Reward Shaping for Acrobatic Robots: A Constrained Multi-Objective Reinforcement Learning Approach](https://arxiv.org/abs/2409.15755)
> 原始仓库：[rllab-snu/Stage-Wise-CMORL](https://github.com/rllab-snu/Stage-Wise-CMORL)

---

## 目录

1. [环境准备](#1-环境准备)
2. [项目结构](#2-项目结构)
3. [支持的任务](#3-支持的任务)
4. [Teacher 训练与回放](#4-teacher-训练与回放)
5. [Student 训练与回放](#5-student-训练与回放)
6. [批量评估 checkpoint](#6-批量评估-checkpoint)
7. [输出目录与日志](#7-输出目录与日志)
8. [常见问题](#8-常见问题)
9. [引用](#9-引用)

---

## 1. 环境准备

### 1.1 系统依赖

- Ubuntu 20.04 / 18.04（推荐）
- NVIDIA 显卡 + CUDA 11.x，显存 ≥ 16 GB（H1 任务建议 ≥ 24 GB）
- Python 3.7
- PyTorch 1.12.1
- [Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym)（需到 NVIDIA 官网注册下载）
- [IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs)

### 1.2 创建 conda 环境

```bash
# 创建并激活
conda create -n cmorl python=3.7 -y
conda activate cmorl

# 安装 PyTorch（按你的 CUDA 版本调整）
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113

# 其他依赖
pip install numpy==1.21.5 ruamel.yaml requests pandas scipy wandb
```

### 1.3 安装 Isaac Gym

从 NVIDIA 官网下载 `IsaacGym_Preview_4_Package.tar.gz` 后：

```bash
tar -xzf IsaacGym_Preview_4_Package.tar.gz
cd isaacgym/python
pip install -e .
```

### 1.4 安装 IsaacGymEnvs

```bash
git clone https://github.com/isaac-sim/IsaacGymEnvs.git
cd IsaacGymEnvs
pip install -e .
```

> 说明：本仓库目录下若已存在 `IsaacGymEnvs/` 子目录，是历史遗留的本地副本，不参与 Python 导入；按上面的方式独立安装即可。

### 1.5 克隆本仓库并验证

```bash
git clone git@github.com:XUEHAIXU/shuangzu.git
cd shuangzu

# 简单跑一下 import 看看环境是否就绪
python -c "import isaacgym, torch; print('isaacgym ok, cuda:', torch.cuda.is_available())"
```

---

## 2. 项目结构

```
Stage-Wise-CMORL/
├── algos/
│   ├── common/           # 共享的 actor / critic / agent 基类
│   ├── comoppo/          # Teacher 算法（CoMOPPO）实现 + 各任务的算法 yaml
│   └── student/          # Student 蒸馏算法实现 + yaml
├── assets/               # 机器人 URDF / mesh
│   ├── go1/
│   └── h1/
├── tasks/                # 各任务的环境实现 + 任务 yaml
├── utils/                # logger / wrapper / slack / 通用工具
├── main_teacher.py       # 训练 / 测试 teacher 策略入口
├── main_student.py       # 训练 / 测试 student 策略入口
├── eval_checkpoints.py   # 批量评估多个 checkpoint
├── final_models/         # 已训练好的最终模型（如有）
└── results/              # 训练产物（checkpoint / 日志），运行后生成
```

---

## 3. 支持的任务

任务 yaml 与算法 yaml 配对使用。下面表格列出所有可用任务及其配置文件：

| 机器人 | 任务 | 任务 yaml | Teacher 算法 yaml | Student 算法 yaml |
|:-:|:-:|:-:|:-:|:-:|
| Go1（四足） | Back-Flip   | `tasks/go1_backflip.yaml`            | `algos/comoppo/go1_backflip.yaml`            | `algos/student/go1_backflip.yaml` |
| Go1 | Side-Flip   | `tasks/go1_sideflip.yaml`            | `algos/comoppo/go1_sideflip.yaml`            | — |
| Go1 | Side-Roll   | `tasks/go1_sideroll.yaml`            | `algos/comoppo/go1_sideroll.yaml`            | — |
| Go1 | Two-Hand Walk | `tasks/go1_twohand.yaml`           | `algos/comoppo/go1_twohand.yaml`             | — |
| H1（人形） | Back-Flip | `tasks/h1_backflip.yaml`             | `algos/comoppo/h1_backflip.yaml`             | — |
| H1 | Two-Hand Walk | `tasks/h1_twohand.yaml`              | `algos/comoppo/h1_twohand.yaml`              | — |
| A1 legs | Back-Flip (h1 style) | `tasks/a1_legs_backflip_h1style.yaml` | `algos/comoppo/a1_legs_backflip_h1style.yaml` | — |
| A1 legs | Side-Flip | `tasks/a1_legs_sideflip.yaml`        | `algos/comoppo/a1_legs_sideflip.yaml`        | — |

每个任务的奖励 / 代价（reward / cost）函数定义见 [`tasks/README.md`](tasks/README.md)。

---

## 4. Teacher 训练与回放

完整训练 → 回放工作流由 `main_teacher.py` 提供。**Student 训练前必须先训完 teacher。**

下面以 **A1 legs Back-Flip (h1 style)** 为运行示例（Unitree A1 的双腿子集做后空翻，奖励/状态对齐 H1 风格）。换其他任务时，只需把两个 yaml 路径替换成 [§3 任务表](#3-支持的任务) 中对应的一行即可。

### 4.1 训练

```bash
python main_teacher.py \
    --task_cfg_path tasks/a1_legs_backflip_h1style.yaml \
    --algo_cfg_path algos/comoppo/a1_legs_backflip_h1style.yaml \
    --seed 1 \
    --gpu_idx 0 \
    --wandb
```

常用参数：

| 参数 | 说明 | 默认 |
|:-|:-|:-|
| `--task_cfg_path` | 任务 yaml 路径 | 必填 |
| `--algo_cfg_path` | 算法 yaml 路径 | 必填 |
| `--seed` | 随机种子，决定 `results/.../seed_{seed}/` 子目录 | 1 |
| `--gpu_idx` | 使用的 GPU 编号 | 0 |
| `--device_type` | `gpu` 或 `cpu` | `gpu` |
| `--wandb` | 启用 Weights & Biases 在线日志 | off |
| `--slack` | 启用 Slack 通知（需配置 token） | off |
| `--save_freq` | 保存 checkpoint 的步数间隔 | 1e7 |
| `--wandb_freq` | wandb 写日志的步数间隔 | 5e4 |
| `--model_num` | 从指定步数 checkpoint 继续训练（0 = 从头开始） | 0 |
| `--comment` | wandb run name 后缀，便于区分实验 | None |

> 总训练步数由任务 yaml 的 `n_total_steps` 决定，例如 `tasks/a1_legs_backflip_h1style.yaml` 是 1e9 步。

### 4.2 后台运行（推荐用于长任务）

```bash
nohup python main_teacher.py \
    --task_cfg_path tasks/a1_legs_backflip_h1style.yaml \
    --algo_cfg_path algos/comoppo/a1_legs_backflip_h1style.yaml \
    --seed 1 --gpu_idx 0 --wandb \
    > train_a1_bf.log 2>&1 &
```

### 4.3 断点续训

`results/{task}_{algo}/seed_{seed}/checkpoint/` 下保存的最大 `model_*.pt` 即可作为 `--model_num`。以 A1 为例，假设已经训到 5e8 步：

```bash
python main_teacher.py \
    --task_cfg_path tasks/a1_legs_backflip_h1style.yaml \
    --algo_cfg_path algos/comoppo/a1_legs_backflip_h1style.yaml \
    --seed 1 --gpu_idx 0 --wandb \
    --model_num 500000000
```

### 4.4 测试 / Play（带 GUI）

```bash
python main_teacher.py \
    --task_cfg_path tasks/a1_legs_backflip_h1style.yaml \
    --algo_cfg_path algos/comoppo/a1_legs_backflip_h1style.yaml \
    --test --render \
    --seed 1 --gpu_idx 0 \
    --model_num 500000000
```

测试模式下额外参数：

| 参数 | 说明 |
|:-|:-|
| `--test` | 切换到回放模式（不再训练） |
| `--render` | 打开 Isaac Gym 视窗（需要图形环境） |
| `--model_num` | 加载哪个 checkpoint（步数） |
| `--test_start_time` | 起始仿真时间，调试阶段化奖励时有用 |
| `--test_stochastic` | 使用随机策略采样而非确定性动作 |

> 远程服务器若没有图形输出，可以省略 `--render`：动作会跑完，但只能从控制台看到 reward / cost 数字。

---

## 5. Student 训练与回放

Student 通过模仿一个已训完的 teacher 策略来学一个更精简的网络。**仓库中目前只有 `go1_backflip` 的 student 配置**，A1 / H1 任务暂未提供 student yaml；如需要可参照 [`algos/student/go1_backflip.yaml`](algos/student/go1_backflip.yaml) 自行复制一份并改 `teacher.model_num` 等字段。

下面用唯一可用的 `go1_backflip` 演示工作流：

### 5.1 训练

```bash
python main_student.py \
    --task_cfg_path tasks/go1_backflip.yaml \
    --algo_cfg_path algos/student/go1_backflip.yaml \
    --seed 1 --gpu_idx 0 --wandb
```

`algos/student/go1_backflip.yaml` 中的 `teacher.model_num` 决定它去加载哪一步的 teacher checkpoint，需要和 teacher 训练产物对应。

### 5.2 测试 / Play

```bash
python main_student.py \
    --task_cfg_path tasks/go1_backflip.yaml \
    --algo_cfg_path algos/student/go1_backflip.yaml \
    --test --render \
    --seed 1 --gpu_idx 0 \
    --model_num 50000000
```

参数语义和 teacher 一致。

---

## 6. 批量评估 checkpoint

`eval_checkpoints.py` 用于一次性跑完一组 checkpoint，并打印每个的 backflip 成功率、失败率、阶段（stage）占比、平均 reward 等指标：

```bash
python eval_checkpoints.py
```

脚本默认评估 H1，要评估 A1 只需把脚本头部几行改成 A1 对应的路径，例如：

```python
TASK_CFG   = "tasks/a1_legs_backflip_h1style.yaml"
ALGO_CFG   = "algos/comoppo/a1_legs_backflip_h1style.yaml"
SEED       = 1
N_EPISODES = 20
CHECKPOINTS = [100_000_000, 200_000_000, ..., 1_000_000_000]
```

> 注意 `eval_checkpoints.py` 中还有两处 `h1backflip_comoppo` 的硬编码路径（`args.name` 和 `args.save_dir`），改成 `a1legsbackfliph1style_comoppo` 即可对齐 §7 的目录命名规则。

输出形如：

```
         model |  flip% |  fail% | ep_len | stand |   sit |  jump |   air |  land |   reward
-----------------------------------------------------------------------------------------------------
   500,000,000 |  85.0% |   5.0% |    300 | 0.120 | 0.080 | 0.150 | 0.250 | 0.400 |   142.35
==> Best checkpoint: model_500000000.pt  (flip success 85.0%)
```

---

## 7. 输出目录与日志

训练时会自动建立（任务名 = `task.name` 全小写、去下划线）：

```
results/
└── {task_name}_{algo_name}/      # 例如 a1legsbackfliph1style_comoppo、h1backflip_comoppo
    └── seed_{seed}/
        ├── checkpoint/
        │   └── model_{step}.pt   # 周期性保存的策略 checkpoint
        ├── logs/                 # 本地 csv 日志
        └── backup/               # 训练时使用的 yaml / py 备份
```

`results/` 已在 `.gitignore` 中，不会被 git 跟踪。

### Weights & Biases

加上 `--wandb` 即可上传指标。首次使用前请先 `wandb login`。可以通过 `--project_name` 修改项目名（默认 `Stage-Wise-CMORL`），用 `--comment xxx` 区分不同实验。

### Slack 通知（可选）

加 `--slack`，并按 `utils/slackbot.py` 中提示设置 token。

---

## 8. 常见问题

**Q: `IsaacGym` 必须先于 `torch` import？**
A: 是的。`eval_checkpoints.py` 已经处理；自己写脚本时务必：

```python
import isaacgym  # 必须最先 import
import torch
```

**Q: 训练时显存爆了怎么办？**
A: 在任务 yaml 的 `env.num_envs` 中调小并行环境数。H1 任务默认 1000，Go1 任务可以更高。

**Q: 想看 wandb 上有哪些指标？**
A: 算法 yaml 的 `logging` 段决定。`task_indep` 是和 reward/cost 无关的指标（fps、actor lr、kl 等）；`reward_dep` / `cost_dep` 会按每个 reward / cost 维度展开。

**Q: 训练中断了怎么恢复？**
A: 找 `results/.../checkpoint/` 下最新的 `model_{step}.pt`，把 step 传给 `--model_num` 即可。

---

## 9. 引用

```bibtex
@article{kim2024stagewise,
  title   = {Stage-Wise Reward Shaping for Acrobatic Robots: A Constrained Multi-Objective Reinforcement Learning Approach},
  author  = {Kim, Dohyeong and others},
  journal = {arXiv preprint arXiv:2409.15755},
  year    = {2024}
}
```
