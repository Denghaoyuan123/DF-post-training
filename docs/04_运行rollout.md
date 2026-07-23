# 04 · 运行 rollout —— 实际运行与操作手册

本篇讲“把两台机器跑起来、采集一整个 session”的全部操作。前置阅读：`01_架构`、`02_模型与权重`、`03_配置`。这里只讲操作，不重复安装。

## 0. 你面前的两个进程（先建立心智模型）

| 进程 | 跑在哪 | 依赖 | 作用 |
|---|---|---|---|
| **policy server** | GPU 机 | 改版 `openpi` 库 + jax + checkpoint | 收观测、跑 CFG 推理、回一整块 action chunk |
| **robot client** | 机器人主机（py3.10） | 已 vendor `openpi_client`，只需 `pyrealsense2 / ur_rtde / spnav / opencv` 等，**不需要装整个 openpi** | 采图、读机器人状态、执行动作、SpaceMouse 干预、键盘打标、录制 |

两者走 **websocket**：client 用 `server.client_host:server.port` 连到 GPU 机。off-host 推理时，把 client 侧 `host.yaml` 的 `server.client_host` 改成 GPU 机 IP（默认 `127.0.0.1` 只适合同机）。

> 本仓库已剥离 RL_Token / online-RL / 重型 force-control。不要去找这些配置——它们不存在，也不需要配。

---

## A. 启动顺序（严格按 ①→②→③→④）

### ① GPU 机：起 policy server

```bash
# 在 GPU 机上，仓库根目录
./scripts/serve.sh
```

`serve.sh` 关键行为（`scripts/serve.sh`）：

- `cd $OPENPI_DIR`（默认 `/home/pine/openpi`，改版 openpi 工作区，含 `cfg_policy` 与 `pine_foundry` 配置），用 `uv run` 起 `python -m openpi_rollout.server.serve`；同时把本仓库放进 `PYTHONPATH`，所以 `import openpi` 和 `import openpi_rollout` 都能解析。
- 可用环境变量覆盖：

  | 变量 | 默认 | 含义 |
  |---|---|---|
  | `OPENPI_DIR` | `/home/pine/openpi` | 改版 openpi 工作区 |
  | `CKPT` | `/home/pine/post_training/force_all_45000on199999` | checkpoint 目录（必须有 `params/`） |
  | `PORT` | `8001` | websocket 端口 |
  | `POLICY_CONFIG` | `pine_foundry_rl_a1_0708` | openpi 侧策略配置名 |
  | `XLA_PYTHON_CLIENT_MEM_FRACTION` | `0.9` | 显存占比 |

  启动前脚本会硬校验 `$CKPT/params` 存在、`$CKPT/assets/norm_stats.json` 存在（缺则告警走扁平回退）。

**等这一行日志再进行下一步**（`openpi_rollout/server/serve.py`）：

```
openpi_rollout server: checkpoint=... config=pine_foundry_rl_a1_0708 sampling=positive_conditional guidance=1.000
```

- **`sampling=positive_conditional` 是硬性正确性条件**：guidance_scale 必须 = 1.0，此时 CFG 走 positive-conditional 采样。若日志里 sampling 不是 `positive_conditional`，serve 会打 `WARNING`，说明你改了 guidance——那不是本 checkpoint 的评估行为，**停下来修正，别继续跑**。
- 随后 `WebsocketPolicyServer` 开始 `serve_forever()` 监听端口，server 即就绪。

### ② robot 机：跑自检 selfcheck（只读，不动机器人）

```bash
# 机器人主机上，仓库根目录，用 robot venv 的 python
PYTHONPATH=. python scripts/selfcheck.py --config configs/host.yaml
```

`scripts/selfcheck.py` 是 **READ-ONLY**：它**从不发任何运动指令**，只逐项探测子系统，每项打 `PASS/FAIL/SKIP`，**退出码 = 失败项数**。逐项含义：

1. **config load / config check** —— 加载并 `validate(cfg)`；有告警即 FAIL（例如 chunk_size 过小、guidance≠1.0）。
2. **ffmpeg on PATH** —— 录 mp4 需要 `recording.ffmpeg_bin`（默认 `ffmpeg`）在 PATH 上。
3. **interactive TTY** —— 键盘 r/f/a/s 控制需要真实 TTY；非 TTY 会 FAIL（此时正式 rollout 的键盘控制会失效）。
4. **camera[role] serial=…** —— 逐台 D405 起流、`read_latest()`，检查有 RGB 帧并打印 shape/age。任一相机无帧即 FAIL。
5. **robot RTDE @ ip** —— 连 UR 的 RTDE，**只读** `get_actual_tcp_pose()`；再验：
   - **TCP wrench read（13-D state 的 7..12 维）**：`get_tcp_wrench()` 必须是 6 维——这是 13 维 state 保留力/力矩分量的来源。
   - **gripper read**：读夹爪原始位置与 `max_position`。
   - **13-D state build**：`build_state()` 必须 shape=(13,)。
6. **SpaceMouse reader（spnav）** —— 若 `teleop.enabled=true`：起 spnav 读取器，提示你**现在拨动设备**，3 秒内看到 motion 则打印各轴值（借此核对 `axis_transform` 符号是否与机器人 base 系一致）；没拨动=SKIP，不算失败。`teleop.enabled=false` 时整项 SKIP。
7. **policy server** —— 用一份**全零合成观测**（zeros 图 + zeros 13-D state + `task.prompt`）向 `server.client_host:port` 发**一次推理**，检查返回 action chunk 是 2 维且列数 ≥7（期望 `[>=chunk_size, >=7]`）。这一步不动机器人，只验证与 GPU server 的连通性和契约。`--skip-server` 可跳过。

> 目标：**所有关键项 PASS、退出码 0** 再往下走。任何 FAIL 都先修（相机序列号、UR IP、GPU server 是否在跑、client_host/port 是否指对）。

### ③ robot 机：`--dry-run`（复位 + 一次观测 + 一次推理，不发动作）

```bash
PY=~/openpi_rollout_env/bin/python ./scripts/rollout.sh --dry-run
```

`--dry-run`（`openpi_rollout/client/rollout.py` 的 `main`）会：`runtime.start()` → 取**一次真实观测** → 打印观测键、13-D state、以及推理返回的 **action chunk shape** → 关闭。**它不进入控制循环、不执行任何动作**，用来最终确认“真实硬件观测 + 真实 server 推理”这条链路通。看到 `action chunk shape: (>=50, >=7)` 即通过。

> 注意：`start()` 会触发硬件初始化，其中 URArm 在 `zero_ft_sensor=true` 时**启动即 `zeroFtSensor()`** 归零力传感器（`hardware/arm.py`），这是 13 维 state 力分量可信的前提。dry-run 本身不做 move_home。

### ④ robot 机：正式跑

```bash
PY=~/openpi_rollout_env/bin/python ./scripts/rollout.sh
```

`scripts/rollout.sh` 关键点：

- **`PY` 必须指向 robot-client 的 py3.10 venv**（含 pyrealsense2/ur_rtde/spnav + vendored openpi_client）。默认 `python` 多半不对，务必显式设置，例如 `PY=~/openpi_rollout_env/bin/python`。
- `CONFIG` 默认 `configs/host.yaml`（不存在会提示你先 `cp host.example.yaml host.yaml` 再改）。
- 末尾的 `"$@"` 会透传给 client，所以 `--dry-run`、`--prompt "..."` 都能加在 `rollout.sh` 后面。
- 需要真实 TTY（键盘控制）。

启动后 client 会打印控制键提示（见 D 节），并根据配置先回 home。

---

## B. 一条 rollout 的完整生命周期

按 `RolloutClient.setup()` → `run_online_control()`（`client/rollout.py`）：

1. **启动 / setup**：`validate` 配置 → `runtime.start()`（相机、UR、SpaceMouse 监控线程全部起来，力传感器归零）→ 键盘监听线程起来 → 若 `reset_on_success` 或 `startup_fast_forward` 为真，先 `move_home(close_gripper=False)` 回 home 并等 `reset_before_first_inference_wait_s`（默认 2.0s）→ 开一条新 episode（新建 recorder）。
2. **复位到 home**：机械臂到 `robot.home_tcp_pose` / `home_joint_pose`（`host.yaml` 里逐台标定）。
3. **异步分块推理 + 连续执行**：主循环持续做——
   - 需要新动作时：`sync bootstrap` 阻塞推理拿到第一块 chunk 并安装到 action buffer；
   - 执行时按 **micro-batch slice** 一次推 `control_batch_size` 步（默认 4），`action_interval_s`（默认 0.15s）一步；
   - buffer 快用完（`remaining <= inference_trigger_remaining`）且在 policy-step 边界时，**prefetch** 提前异步发起下一块推理，与当前执行重叠，做到速度连续、不停顿；
   - 执行夹爪时按极性契约 `actions[:,6] = max(actions[:,6], gripper_open_norm)`——**a1_0708 high=闭合**，这一步把执行夹爪值下限钳到 `gripper_open_norm`。
   - 每步观测和执行动作都被录进 recorder（见 E 节）。
4. **需要时用 SpaceMouse 干预**（见 C 节）。
5. **结束按键判定**：你按 `r`（成功）或 `f`（失败）来给这条 rollout 打标并收尾（见 D 节）。达到 `task.n_iterations`（默认 200000，实际相当于不靠计数结束）也会停。

---

## C. SpaceMouse 随时干预（“完全接管”，不是残差）

核心事实（`teleop/intervention.py`）：**只要拨动 SpaceMouse（有 output），就立刻完全接管机器人**——

- **完全接管，非残差**：接管时先 `_halt_robot_motion()` 停掉 policy 正在跑的 servo/speed 运动，随后用 **`speedL` 直接把 SpaceMouse 的速度命令喂给机械臂**。当前 policy 的 action chunk 被丢弃。
- **任意时刻可触发**——空闲、推理中、伺服中都行。内部靠 `takeover_mutex` + `model_command_active` 门闩把两条路径串起来：
  - 策略**正在伺服**时：只有伺服循环通过 `wants_control()` 发起接管，后台监控线程只 arm 一个短 latch（0.25s）；
  - **空闲/推理**时：由后台监控线程直接发起接管，rollout 在安全点用 `consume_background_intervention()` 排空。
  - 这样 `servoL` 与 `speedL` 永不重叠。
- **自动交还**：你停手后，接管循环持续计 idle 时间，空闲达到 `release_grace_s`（默认 0.05s）即退出接管、`speedStop` 停车。
- **续推位姿**：交还后，rollout 把续推锚点设为**人移动后机械臂的真实 TCP 位姿**（`last_executed_rotvec` 取 `actual_tcp_pose[3:6]`，清 `last_executed_policy_action`），并等 `post_release_observation_delay_s`（默认 0.10s）后**用真实位姿重新观测再推理**。即：**策略从“人放手处”接着干**，不会跳回接管前的轨迹。
- **夹爪按钮**（仅当 `teleop.gripper_buttons=true`，`host.yaml` 默认 true）：`_drive_gripper` 里——**按钮 0 = 张开**（`command_position(gripper_open_norm * max)`）、**按钮 1 = 闭合**（`command_position(max_position)`）。两键同按不动作。

> `axis_transform` 决定 SpaceMouse 各轴到机器人 base 系的映射与符号；换安装座后务必用 selfcheck 第 6 项核对方向。

---

## D. 键盘操作表（与代码严格一致）

键在 `control/keyboard.py` 由**监听线程只锁存**（set Event / 记 mode），**从不直接动机器人**；主循环在**安全点**调用 `check()` / `consume_mode_request()` 把锁存转成动作。默认键位（`control` 段可改）：

| 键 | 语义 | 主循环实际行为 |
|---|---|---|
| **`r`** | 成功 | `mark_success()` → `finalize(success=True)` **保存本条为成功** → 打印保存路径 → 若 `reset_on_success` 回 home 并等待 → **起一条新 episode** |
| **`f`** | 失败 | `open_gripper()` **张爪** → `discard()` **真删除本条 episode 目录**（`shutil.rmtree`）→ 若 `reset_on_failure` 回 home → **起一条新 episode** |
| **`a`** | 切遥操 | 取消在飞推理、进入 `_switch_to_teleop()`：**纯 SpaceMouse 完全接管**，直到你按 policy 键 |
| **`s`** | 切回策略 | 退出遥操模式，回到策略推理执行 |

补充事实：

- **优先级**：`check()` 里失败优先于成功（`f` 压过 `r`）。
- 触发 `r`/`f`/`a` 时，主循环会先 `_cancel(submitted)` 取消在飞的异步推理，清空 buffer，再收尾/切换，并置 `pending_reobserve`（下一次从真实状态重新观测）。
- 监听后端：**主路径是原始终端**（termios/tty/select，SSH 无 X 也可用）；可选 `enable_pynput` 全局热键；可选 `/tmp` 控制文件（写 `s`/`f`/`a`/`p`）；另有信号 **SIGUSR1=失败、SIGUSR2=成功**（无 TTY 时的兜底）。
- 启动时会打印一行控制键说明，确认键位已生效。

---

## E. 采集与保存

- 每条 rollout 的**观测 + 执行动作**逐步录进 recorder（`recording/recorder.py`），格式由 `recording.formats` 决定，默认 **`[lerobot, raw]`**（LeRobot 数据集 + Raw 副本）。
- `include_force_in_state: true` → state 里含力分量（与 13 维 state 契约一致）。
- **成功（`r`）**：`finalize(success=True)` 落盘保存，打印保存路径。
- **失败（`f`）**：`discard()` **真删** episode 目录（不是标记，是 `shutil.rmtree`），打印被删路径。
- **回 home 由开关控制**：`reset_on_success` / `reset_on_failure`（`host.yaml` 默认都 true）决定收尾后是否 `move_home` 再开新条。设为 false 则原地起新 episode。
- 输出目录：`recording.output_dir`（默认 `./rollouts`），lerobot/raw 各自子目录。

---

## F. 停止

- **`Ctrl-C`**：`run()` 捕获 `KeyboardInterrupt` → 走 `close()`。若当前 episode 未收尾，`close()` 会 **`finalize` 它**（`success` 取键盘最后意图，默认按未成功/停止处理，`status="shutdown"`），然后停键盘线程、关 scheduler、关 runtime。**不会丢掉正在录的数据**，会安全落盘并释放硬件。

---

## G. 典型一个 session 的操作节奏

```text
# 一次性
[GPU 机] ./scripts/serve.sh
         → 等到日志 sampling=positive_conditional guidance=1.000   ✅ server 就绪

[robot 机] PYTHONPATH=. python scripts/selfcheck.py --config configs/host.yaml
         → 全项 PASS、退出码 0（相机/RTDE/wrench/13-D state/policy server 都 PASS）

[robot 机] PY=~/openpi_rollout_env/bin/python ./scripts/rollout.sh --dry-run
         → 打印 action chunk shape (>=50, >=7)   ✅ 端到端链路通

# 正式采集
[robot 机] PY=~/openpi_rollout_env/bin/python ./scripts/rollout.sh
         → 自动回 home，看到控制键提示

# 循环（每条 rollout）:
  1. 策略自动开始分块推理并执行
  2. 需要纠正时 → 拨 SpaceMouse（立刻完全接管 speedL；按钮0=开/1=闭）
                   停手 → release_grace_s 后自动交还，策略从真实位姿续推
  3. 任务成功 → 按 r   → 保存为成功 + 回 home + 起新一条
     任务失败 → 按 f   → 张爪 + 真删本条 + 回 home + 起新一条
     想手动摆位 → 按 a 进纯遥操，摆好后按 s 交回策略
  4. 重复直到采够

# 结束
  Ctrl-C → 未收尾的 episode 被 finalize，硬件安全关闭
```

---

## 常见排错要点

- server 日志 sampling 不是 `positive_conditional` → guidance_scale 不是 1.0，停下修正。
- selfcheck 的 `policy server` FAIL → serve.sh 没在跑，或 `server.client_host/port` 没指向 GPU 机。
- 键盘 r/f/a/s 无反应 → 不是真实 TTY（selfcheck 第 3 项会先报 FAIL）；用 `/tmp` 控制文件或 SIGUSR1/2 兜底。
- SpaceMouse 方向反 → 改 `teleop.axis_transform`，用 selfcheck 第 6 项核对。
- 夹爪张/闭反了 → 确认 `gripper_open_is_one=false`（a1_0708 high=闭合）与 `gripper_open_norm`（ram=0.60 / cpu=0.40）。
