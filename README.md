# openpi_rollout

**pi0.5 后训练模型 rollout 代码库** —— 干净、可移植、可迁移到别的主机复现。

- **异步分块推理** + velocity-continuous 平滑执行（隐藏推理延迟）
- **SpaceMouse 随时干预** —— 推理过程中拨动空间鼠标即刻接管，松手自动交还并从真实位姿续推
- **按键判定采集** —— 每条 rollout 结束按键决定 保存/成功/失败，落盘 LeRobot + Raw 两份数据
- **两进程架构** —— GPU 上跑 policy server，机器人主机跑 client，走 websocket。迁移到新机器人主机只需把
  `client_host` 指向 GPU 机 + 改一份 `host.yaml`

这是原 `deploy_pt_adapt.py` 框架剥离 RL_Token / online-RL / 最重 force-control 后的 clean 版本。

---

## 为什么不直接用原始 openpi 仓库？

原 `/home/pine/openpi` **不能**直接推 GitHub 复现：整体 407GB（checkpoints 就 138GB）、
启动脚本里含 `WANDB_API_KEY` 等 secret、20+ 个 `deploy_*` 变体 + 死代码、且到处 import 仓库外的
绝对路径。本仓库把 rollout 那条链路抽干净、自包含（robot 端已 vendor `openpi_client`，无需装整个 openpi），
模型权重与录制数据通过 `.gitignore` 排除、单独同步。

---

## 目录结构
```
openpi_rollout/
├── openpi_rollout/         # 主包
│   ├── config.py           # HostConfig —— 唯一迁移面（host.yaml）
│   ├── server/serve.py     # GPU 端 CFG policy server（无 RL_Token）
│   ├── client/             # rollout 主循环、异步推理、动作缓冲、安全滤波
│   ├── hardware/           # UR 机械臂(RTDE)、Robotiq 夹爪、RealSense 相机、13 维状态
│   ├── teleop/             # SpaceMouse 读取 + 完全接管干预
│   ├── recording/          # LeRobot + Raw 录制、ffmpeg 写入
│   ├── control/            # 键盘 episode 生命周期（termios）
│   └── vendor/             # 内置 robotiq / realsense 采集驱动
├── openpi_client/          # 内置的 websocket 策略客户端（robot 端无需装 openpi）
├── configs/host.example.yaml
├── scripts/                # serve.sh / rollout.sh / setup_robot_env.sh / selfcheck.py
└── docs/                   # 详细中文教程（见下）
```

## 📖 教程（按顺序读）
| 文档 | 内容 |
|---|---|
| [docs/01_环境配置.md](docs/01_环境配置.md) | 虚拟环境（server GPU 端 + robot 端）、系统依赖（spacenavd/RealSense udev/ffmpeg/UR RTDE）、硬件 SDK 安装 |
| [docs/02_模型与权重.md](docs/02_模型与权重.md) | 模型加载、checkpoint 同步、server 端 openpi 依赖、CFG serve 原理、**权重路径清单** |
| [docs/03_主机配置.md](docs/03_主机配置.md) | `host.yaml` 逐项详解：机器人 IP、相机序列号、SpaceMouse 轴变换、复位位姿、夹爪约定 |
| [docs/04_运行rollout.md](docs/04_运行rollout.md) | 启动 server+client、`--dry-run`/自检、按键操作（`r/f/a/s`）、SpaceMouse 干预、采集流程 |
| [docs/05_数据与排错.md](docs/05_数据与排错.md) | 数据格式（LeRobot/Raw）、常见故障排查、上真机前自检清单 |

参考：[docs/architecture_design.md](docs/architecture_design.md)（架构设计）、
[docs/contracts.md](docs/contracts.md)（模块契约）、
[docs/implementation_notes.md](docs/implementation_notes.md)（验证记录 + 真机注意事项）。

---

## 快速开始（三步）

**① GPU 机：启动 policy server**（需要 openpi + jax + checkpoint，见 docs/02）
```bash
OPENPI_DIR=/path/to/openpi CKPT=/path/to/force_all_45000on199999 PORT=8001 ./scripts/serve.sh
```

**② 机器人机：装环境**（一次性）
```bash
./scripts/setup_robot_env.sh
cp configs/host.example.yaml configs/host.yaml    # 改机器人IP / 相机序列号 / client_host / 位姿
```

**③ 机器人机：自检 → 跑 rollout**（需真实 TTY）
```bash
PYTHONPATH=. ~/openpi_rollout_env/bin/python scripts/selfcheck.py --config configs/host.yaml
PY=~/openpi_rollout_env/bin/python ./scripts/rollout.sh
```
运行中：拨动 **SpaceMouse** 即接管；按 `r`=保存为成功、`f`=丢弃为失败、`a`=遥操、`s`=切回策略。

---

## ⚠️ 上真机前务必确认（详见 docs/05）
机器人 IP、**三台相机序列号→角色**、**SpaceMouse 轴变换符号**、夹爪极性（a1_0708 high=闭合，`gripper_open_norm=0.60`；
cpu 任务改 0.40）、`move_home` 抬升高度不撞。先 `--dry-run` 与 `selfcheck.py`，再实际运行。
