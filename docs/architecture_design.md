# Clean Rollout Codebase — 架构设计（评审稿）

> 目标：从当前 pi0.5 后训练模型部署框架中，梳理出一套 **clean / 可移植 / 可干预 / 可采集** 的
> rollout 代码库。**本文件是设计稿，确认后再动手实现。**

## 0. 范围（已确认）

| 决策项 | 结论 |
|---|---|
| 覆盖侧 | **client + server 一并**；server 只保留纯后训练模型 serve |
| RL / RL_Token | **全部移除**（`_RLTokenCFGPolicy`、`rlt_openpi`、`--rl-token-*`、`--online-rl-*`、TD3+BC residual actor、wandb） |
| 控制层保真度 | **折中**：保留 async 分块推理 + velocity-continuous 执行 + SpaceMouse 随时接管；**砍掉** 最重的 force-control（`forceMode` 阻抗、motion↔force 混合切换、`0708_force_control` 模块、~80 个 force CLI 参数） |
| 三大交互需求 | ① 迁移新主机 ② SpaceMouse 随时干预 ③ 每条 rollout 按键判定 保存/成功/失败 |
| 产出形态 | 先设计（本文）→ 你确认 → 实现 |

---

## 1. 现状（as-is）

### 1.1 真实拓扑：3 个进程

```
┌─────────────────────────┐   websocket    ┌──────────────────────────┐   pickle/stdio   ┌───────────────────────────┐
│  Policy Server (GPU)     │  msgpack 8001  │  Client-Main (py3.11)    │   (同主机)        │  Hardware Helper (py3.10) │
│  deploy_pt_adapt.py serve│ ◄────────────► │  deploy_pt_adapt.py <cli>│ ◄──────────────► │  --hardware-helper 子进程  │
│  JAX / openpi / CFGPolicy│                │  只依赖 openpi_client     │                  │  ur_rtde / realsense /    │
│  + RL_Token(torch)【删】 │                │  async 推理 + 键盘 + 录制 │                  │  robotiq / spnav          │
└─────────────────────────┘                └──────────────────────────┘                  └───────────────────────────┘
```

- **迁移的关键杠杆**：client↔server 是 websocket（`--host/--port`）。机器人主机可以是一台普通 CPU 机器，
  指向远程 GPU server 做推理。**只有 server 需要 GPU。**
- Client-Main **不 import jax/torch/openpi**，只 import `openpi_client`（`websockets/msgpack/numpy<2/pillow`）。
- Hardware-Helper 是「同一个文件用 `--hardware-helper` 重新 exec」出来的子进程，两者用 `pickle` 走 stdin/stdout 通信。

### 1.2 现状的问题（为什么要重构）

- **继承 5 层 + 满地 monkeypatch**：`deploy_pt_adapt → switch0708 → force0708 → residual0619 → async0619 → base`；
  运行期靠 `_install_pt_adapt()` 改写模块全局、`residual0619._Runtime.args` 全局变量传参、类属性 reassign。
  导入顺序敏感，改一处静默崩另一处。
- **命名误导**：真正跑的 client 是 `switch0708.HybridResidualAsyncClient → force0708`（**force-control 路径**），
  不是 velocity_continuous。⇒「去掉 force control」是**行为变更**，需把 client 基类**改挂到** `0619_async.AsyncSlidingWindowThreeCameraClient`（0 RL 引用的干净基类）。
- **单文件巨型化**：主单体 `deploy_pi05_haoyuan_spacemouse_record_mp4.py` 6037 行；核心类一个就 2360 行。
- **绑死本机**：约 30 处硬编码（机器人 IP、相机序列号、home 位姿、`/home/pine/...` 路径、helper venv、外部 vendored 模块目录）。
- **泄露的 secret**：`command_pt.txt` 里硬编码了 `WANDB_API_KEY`（只被已删的 online-RL 用）——迁移时必须删。

### 1.3 三大需求其实都已存在，只是埋着

| 需求 | 现有实现 | 处置 |
|---|---|---|
| SpaceMouse 随时干预 | `SpaceMouseInput`(spnav) + 后台 200Hz 监控线程 + 每个 RTDE step 的中断钩子 ⇒ **完全接管**（speedL 速度遥操，policy chunk 丢弃，空闲自动交还）。注意：代码里的 "Residual" 指 RL_Token，**不是** SpaceMouse 残差 | 保留，把 4 个异常合并成 1 个 `InterventionResult` + `wants_control()` |
| 按键 保存/成功/失败 | `SuccessKeyMonitor`（termios/tty/select 终端监听）锁存按键。**实际键位：`r`=成功保存、`f`=失败、`a`=遥操、`s`=切回策略** | 保留，统一 `discard()` 语义 |
| 迁移新主机 | websocket client/server 拆分已具备 | 把 ~30 处硬编码收敛成 1 份 YAML；把 2 个外部 vendored 模块拷进包 |

---

## 2. 目标架构（to-be）

### 2.1 进程拓扑（**待确认，见 §9 决策 A**）

**推荐：收敛到 2 个进程。** Client-Main 只需要 `openpi_client`，而硬件 helper 需要 py3.10 的
`pyrealsense2/ur_rtde/spnav`。既然 client **不用 jax/torch**，就可以把 client-main 与 hardware-helper
**合并成一个 py3.10 进程**（该 env 同时装 `openpi_client` 即可）。这样直接消掉：

- pickle-over-stdio IPC、"重新 exec 自己" 的子进程机制
- 基于文件的 teleop-interrupt 信号（`a` 键的 race-prone 文件存在性检查）
- `numpy<2`(main) vs `numpy 2.2.6`(helper) 的跨进程 pickle 版本错配隐患

代价：100Hz 伺服循环与 async 推理线程同进程。因伺服(servoL)/相机(pyrealsense2)/websocket 都在 C 层释放 GIL，
可控；伺服跑独立线程 + RTDE `initPeriod/waitPeriod` 计时。**保留三进程**作为「需要 env 隔离时」的可选项。

### 2.2 包结构

```
openpi_rollout/                          # 新的、自包含的干净包（名字可改）
├── README.md                        # 迁移指南 + quickstart（§6 的清单）
├── pyproject.toml                   # robot-client env（py3.10：openpi_client + 硬件 SDK）
├── configs/
│   ├── host.example.yaml            # ★ 单一迁移面：机器人/相机/server/遥操/路径
│   └── tasks/ram.yaml               # 每个任务：prompt + reset 位姿 + gripper 约定
├── openpi_rollout/
│   ├── config.py                    # HostConfig 及子 dataclass + YAML 加载/校验（替代 argparse Namespace + _Runtime 全局）
│   ├── server/
│   │   └── serve.py                 # 干净 CFG policy server（无 RL_Token）= create_trained_cfg_policy + WebsocketPolicyServer
│   ├── client/
│   │   ├── rollout.py               # RolloutClient：主状态机 run_online_control()（保存/成功/失败/遥操/干预 收口）
│   │   ├── inference.py             # 观测构建 + websocket infer + 分块安装（无 RL 分支）
│   │   ├── action_buffer.py         # _AsyncActionBuffer / _BufferedAction；executable-window 选择、平滑、latency-skip
│   │   └── safety_filter.py         # 可选 MotionSafetyFilter（纯位置：每步/首步/加速度 xyz+rot 钳制）
│   ├── hardware/                    # 跑在机器人 env
│   │   ├── arm.py                   # URArm：RTDE 控制/接收、servoL 流式、velocity-continuous Hermite、home/reset
│   │   ├── gripper.py               # RobotiqGripperClient（vendored 驱动）
│   │   ├── cameras.py               # MultiCameraManager：N 路 RealSense、freshness、→ 观测 dict
│   │   ├── state.py                 # 13-D proprio（pose rotvec + gripper + TCP wrench）+ rotvec 规范化 + zeroFtSensor
│   │   └── runtime.py               # HardwareRuntime（组装 arm+cameras）；(可选)Bridge/helper 仅三进程模式用
│   ├── teleop/
│   │   ├── spacemouse.py            # SpaceMouseReader（spnav 后端可换）+ SpaceMouseConfig（轴变换/死区/scale）
│   │   └── intervention.py          # InterventionController：wants_control() / run_takeover() → InterventionResult
│   ├── recording/
│   │   ├── recorder.py              # EpisodeRecorder 协议 + LeRobotEpisodeRecorder(默认) + RawPolicyEpisodeRecorder(可选)
│   │   └── ffmpeg_writer.py         # _FFmpegRawVideoWriter（rgb24→h264/mp4）
│   ├── control/
│   │   └── keyboard.py              # KeyboardEpisodeController（termios 终端监听）+ 生命周期锁存
│   └── vendor/                      # 从仓库外拷进来的驱动（原来散在 /home/pine/pine_data）
│       ├── robotiq_gripper.py
│       └── realsense_capture.py     # 精简版 record_multi_camera_npy_web（只留采集，去掉 webapp/录制/robot-state）
└── scripts/
    ├── serve.sh                     # 起 server
    └── rollout.sh                   # 起 client
```

### 2.3 模块公共接口（要点）

**server/serve.py**
```python
def serve_policy_server(checkpoint_dir, *, policy_config="pine_foundry_rl_a1_0708",
                        host="0.0.0.0", port=8001, guidance_scale=1.0,
                        default_prompt=None) -> int
# = openpi.policies.cfg_policy.create_trained_cfg_policy(...) + WebsocketPolicyServer(...).serve_forever()
# 【必须】走 CFG positive-conditional（TokenizePromptWithPositiveGuidance，guidance=1.0）；
#         普通 serve_policy.py 的 raw-prompt server 会静默改变该 checkpoint 的行为。
```

**client/rollout.py**
```python
class RolloutClient:                 # 重命名自 OptimizedResidualAsyncClient，改挂 AsyncSlidingWindowThreeCameraClient
    def __init__(self, cfg: HostConfig, recorder_factory, keyboard, intervention): ...
    def run_online_control(self) -> None
    #  收集 ready 推理 → 在 policy-step 边界安装/替换 action buffer → remaining<=trigger 时异步预取下一块
    #  → 执行一个 micro-batch 切片 → 处理 SpaceMouse/遥操/成功/失败 中断
```

**hardware/arm.py**（KEEP velocity-continuous，去掉 forceMode）
```python
class URArm:
    def get_actual_tcp_pose()->np.ndarray[6]; get_tcp_wrench()->np.ndarray[6]; get_gripper_position_raw()->float
    def build_state()->np.ndarray[13]                       # x,y,z,rx,ry,rz,gripper,fx,fy,fz,tx,ty,tz
    def execute_action_trajectory(tcp_poses, gripper_norms, step_indices, *, step_interval_s,
                                  preview_tcp_poses=None)->dict   # Hermite 样条 + 跨 RPC 边界速度延续
    def move_home(*, close_gripper)->dict; move_to_tcp_pose(...)->dict; stop_motion()->dict
```

**teleop/intervention.py**（把 4 个异常收敛成 1 个结果对象）
```python
class InterventionController:
    def wants_control()->bool                 # 供伺服循环每步轮询（替代 _check_policy_stream_interrupt）
    def run_takeover(reason)->InterventionResult   # halt → speedL 速度遥操 → 空闲 release_grace 后交还
@dataclass
class InterventionResult: interrupted: bool; actual_tcp_pose; actual_gripper_raw; teleop_trace; reason
```

**control/keyboard.py**
```python
class KeyboardEpisodeController:          # 替代 SuccessKeyMonitor
    # 默认键位：success='r' failure='f' teleop='a' policy='s'（与现状一致，可配）
    def check()   # 抛 EpisodeFailureRequested(优先) / EpisodeSuccessRequested
    def consume_mode_request()->'teleop'|'policy'|None
```

**recording/recorder.py**（统一 save/discard 契约）
```python
class EpisodeRecorder(Protocol):
    def append_observation(obs, state); def append_action(action, result)
    def finalize(*, success: bool, status: str)->Path      # 保存并把 success/status 写进 metadata
    def discard(*, status='failure')->Path                 # ★ 真正丢弃（删除该 episode 文件）
# LeRobotEpisodeRecorder 为默认：discard=写空；RawPolicyEpisodeRecorder 现状 discard 仍写盘——需修成真删。
```

---

## 3. 端到端数据流（一条 rollout）

```mermaid
sequenceDiagram
    participant KB as Keyboard(termios)
    participant SM as SpaceMouse(spnav)
    participant RC as RolloutClient
    participant CAM as MultiCameraManager
    participant ARM as URArm(RTDE)
    participant SRV as PolicyServer(GPU)
    participant REC as EpisodeRecorder(LeRobot)

    loop 每个 policy step
        RC->>CAM: read_latest()  (后台采样线程/ring, freshness 校验)
        RC->>ARM: build_state() → 13-D (pose rotvec+gripper+wrench)
        RC->>SRV: infer({image,wrist_image,right_wrist_image,state,prompt})  [异步预取, 2 条 ws 连接]
        SRV-->>RC: action chunk [N,7]  (绝对 TCP 位姿 + gripper)
        RC->>RC: 安装到 action_buffer(选窗/平滑/latency-skip) + 可选 MotionSafetyFilter
        RC->>ARM: execute_action_trajectory(micro-batch + preview)  Hermite 速度延续 @100Hz
        RC->>REC: append_observation / append_action
        Note over SM,ARM: 任意时刻 SpaceMouse 一动 → 后台监控 halt policy → speedL 接管 → 空闲交还 → 重新观测
        Note over KB,RC: r=成功→REC.finalize(True)+home;  f=失败→REC.discard()+home;  a/s=遥操/策略热切换
    end
```

**干预（"随时"）的两条触发路径**，都是完全接管、丢弃当前 chunk：
1. **policy 空闲/推理中**：后台 200Hz 监控线程发现 `has_output()` 直接进入接管。
2. **伺服执行到一半**：policy servoL 流式过程中每个 RTDE 周期查 `wants_control()`，命中即跳出 → 接管。
接管结束后：取消在途推理 → 清 policy 尾部动作 → 等 `post_release_observation_delay` → 抓**新鲜观测**从人移动后的真实状态续推。

**保存/成功/失败**：键盘监听线程只**锁存** Event，绝不碰机器人；client 在安全点轮询：
- `r`→ `mark_success()` + `finalize(success=True)` + (可选)回 home + 起新 episode；丢弃在途 chunk 重新观测。
- `f`→ 张爪 + `discard()` + (可选)回 home + 起新 episode。
- `a`/`s`→ 遥操/策略**热切换**，不结束当前 episode。

---

## 4. Keep / Drop / Configurable 矩阵

| 能力 | 处置 | 说明 |
|---|---|---|
| websocket client/server（CFG positive-conditional serve） | **KEEP** | 迁移的根本机制；serve 必须走 CFG（否则该 checkpoint 行为漂移） |
| async 分块推理 + 预取重叠（2 条 ws 连接、1-worker executor、自适应 trigger、latency-skip） | **KEEP** | 藏推理延迟的核心；`0619_async` 0 个 RL 引用，作为干净基类 |
| velocity-continuous Hermite micro-batch 执行（跨 RPC 边界速度延续 + preview horizon） | **KEEP** | 平滑不停顿；纯运动平滑，非 force control |
| SpaceMouse 完全接管（speedL）+ 后台监控 + 每步中断钩子 | **KEEP** | 「随时干预」核心；4 异常合并为 1 结果对象 |
| 13-D state 里的 TCP wrench **读取** + 启动 `zeroFtSensor` | **KEEP** | ★ 是**模型输入契约**，不是 force control；丢了 VLA 会僵住/归一化崩 |
| 3 相机观测(hand/external/right_wrist) + resize 640×480 + bgr→rgb + freshness | **KEEP** | 匹配 checkpoint 输入 keys |
| reset 位姿（`custom_reset_pose.txt` + TASK_PRESETS）+ move_home/moveJ 兜底 | **KEEP** | 位姿值外置到 config/task 文件 |
| 键盘终端监听(termios) + LeRobot 录制(parquet+mp4) | **KEEP** | 三大需求之一；LeRobot 作为默认干净格式 |
| MotionSafetyFilter（纯位置钳制）、pause 键、gripper-guard 工作区启发式 | **CONFIG** | 有用但绑任务/桌面几何；默认关，显式开 |
| pynput 全局热键、control-file 远程触发、RawPolicy 逐步 trace、深度流录制、静态图替身 | **CONFIG** | 可选适配器/次要格式，默认关 |
| RL_Token（`_RLTokenCFGPolicy`/`rlt_openpi`/`--rl-token-*`）、online-RL（residual actor/TD3+BC/wandb/`--online-rl-*`） | **DROP** | 明确移除；server 回归纯 `create_trained_cfg_policy` |
| 最重 force-control（`forceMode` 阻抗、`_send_force_mode_target`、gravity 前馈、motion↔force 混合切换、`0708_force_control`/`_switch` 模块、~80 force 参数） | **DROP** | 折中口径；client 基类改挂 async 干净基类 |
| DataFoundry 录制器、high-rate action 记录、runtime reset-pose 热编辑键(`u`/`o`/`m`) | **DROP** | 冗余/实验性 |
| monkeypatch 架构（`_install_pt_adapt`、`_Runtime.args` 全局、类 reassign） | **DROP** | 换成显式组合 + 传入 config 对象 |

---

## 5. 关键正确性不变量（实现时必须守住）

1. **wrench 读取 ≠ force control**：去掉 forceMode 控制，但 `getActualTCPForce()` 读数仍进 13-D state 的后 6 维，
   且启动 `zeroFtSensor` 归零 F/T 偏置——否则策略静默失效。
2. **CFG 采样**：server 必须 `TokenizePromptWithPositiveGuidance` + `guidance=1.0`（positive_conditional）。
3. **gripper 约定**：a1_0708 是 **high=closed**（`--no-policy-gripper-open-is-one`）；弄反则抓取反向。
4. **rotvec 分支连续性**：动作是 base 系绝对位姿 + rotvec；相对上一执行 rotvec 做 branch-cut，避免 π-wrap 抄近路。
5. **两条 ws 连接**：sync + prefetch 各一条，否则异步预取会串行化到同步调用后面。
6. **速度延续对时序敏感**：边界速度 age>0.25s 或位姿/旋转跳变超阈就丢弃 → 退化为批边界停-走；
   `control_batch_size`/`trigger` 要和实测推理延迟一起调。
7. **chunk 大小**：a1_0708 是 h50，`chunk>=50`、exec-horizon 有下限保护（原 `_normalize_force_a1_0708_args` 的语义要以「显式 model-profile 配置」形式保留，不再靠嗅探 `/home/pine` 绝对路径）。
8. **discard 语义统一**：LeRobot=写空、RawPolicy 现状=仍写盘 → 统一为「discard 真删该 episode」。
9. **回 home 安全**：`move_home` 是 speedStop→盲抬 z+0.17→moveJ，抬升高度/关节目标绑本 cell，换机必须重标定。

---

## 6. 可移植性：单一配置面 + 迁移清单

### 6.1 `configs/host.example.yaml`（把 ~30 处硬编码收敛成一份）
```yaml
policy_server:
  client_host: 127.0.0.1        # ★ 改成远程 GPU 机 IP = 远程推理（迁移主杠杆）
  port: 8001
  checkpoint_dir: /path/to/force_all_45000on199999
  policy_config: pine_foundry_rl_a1_0708
  guidance_scale: 1.0
  xla_mem_fraction: 0.9         # RL 删除后可从 0.7 提高
robot:
  ip: 192.168.1.10              # UR：RTDE 控制/接收 + Robotiq socket 共用
  gripper_port: 63352
  rtde_control_frequency_hz: 100
  linear_speed: 0.15; linear_acceleration: 0.04; angular_speed: 0.35
  servo_lookahead_time_s: 0.06; servo_gain: 400
  home_tcp_pose:   [0.2506,-0.2463,0.3242,1.1388,-2.9149,-0.0240]
  home_joint_pose: [0.9519,-1.7670,1.9762,-1.7274,-1.5715,-0.5454]
  gripper_open_is_one: false    # a1_0708 = high closed
cameras:                        # 本机三台 D405 序列号（务必按角色钉死）
  hand:        {serial: null,          width: 640,  height: 480}
  external:    {serial: null,          width: 1280, height: 720}
  right_wrist: {serial: "409122273232", width: 640,  height: 480}
  capture_fps: 15; policy_image: [480, 640]
teleop:                         # SpaceMouse
  backend: spnav
  translation_scale: 0.08; rotation_scale: 0.30; deadzone: 0.30; max_value: 500
  axis_transform: [[0,0,-1],[1,0,0],[0,1,0]]   # ★ 换机/换安装朝向必须重验证符号
  gripper_buttons: true; release_grace_s: 0.05
control:
  success_key: r; failure_key: f; teleop_key: a; policy_key: s
  reset_on_success: true
recording:
  format: lerobot               # lerobot | raw
  output_dir: ./rollouts
  fps: 10; video_fps: 15
async:
  chunk_size: 50; max_action_execute_horizon: 10; control_batch_size: 4
  trajectory_preview_actions: 4; inference_trigger_remaining: 2
task:
  preset: ram; prompt: "RAM"
  reset_pose_file: ./configs/tasks/ram_reset_pose.txt
env:                            # 三进程模式才需要；两进程模式忽略
  ffmpeg_bin: ffmpeg
safety_filter: {enabled: false, max_xyz_step_m: ..., max_rot_step_rad: ...}
```

### 6.2 迁移到新主机 checklist
1. **装机器人 env**（py3.10）：`pyrealsense2 2.57`、`ur_rtde 1.6.2`、`spnav 0.9`（需 `spacenavd` 守护进程 + libspnav）、`opencv`、`numpy`、`openpi_client`。装 `ffmpeg`。（参考版本：`ur-serl` py3.10 / `gello_software` 用 pyspacemouse）。
2. **装 server env**（GPU）：`jax[cuda12]==0.5.3` + `flax/orbax/transformers/openpi`；需 NVIDIA + CUDA12 驱动。**client 不装 jax/torch。**
3. **拷 vendored 驱动**进包 `openpi_rollout/vendor/`：`record_multi_camera_npy_web.py`(相机采集，精简)、`robotiq_gripper.py`。
4. **同步模型权重**（见 §7）到新机，改 `checkpoint_dir`。
5. **系统前置**：RealSense udev 规则 + USB3；UR 开 RTDE/ExternalControl 且处于 remote 模式；`spacenavd` 起来；一个真实 TTY（否则键盘存档失效）。
6. **改 `host.yaml`**：机器人 IP、三相机序列号、home/reset 位姿、server IP:port、SpaceMouse 轴变换符号。
7. **删 secret**：不要把 `command_pt.txt` 里的 `WANDB_API_KEY` 带过去。
8. **冒烟测试**：`serve.sh` 起 server → `--dry-run` 拉一次观测+一次推理不发动作 → 手动 teleop 验证轴向 → 跑一条完整 rollout 存 LeRobot。

---

## 7. 模型权重 / vendored 资产 路径清单（供你后续同步）

| 用途 | 路径 | 备注 |
|---|---|---|
| **生产 serve 的 checkpoint** | `/home/pine/post_training/force_all_45000on199999` | `params/`(orbax) + `assets/norm_stats.json`；就是这套要同步 |
| 同族 a1_0708 备选 checkpoint | `/home/pine/post_training/force_15000on99999`、`.../force_all_29000on199999` | 同 config，name 模式自动识别 |
| 基座 VLA（训练用，不 serve） | `/home/pine/openpi/checkpoints/99999_inference`（另有 199999/180000/140000_inference、ckpt_50000） | post-train 的 base，serve 不加载 |
| 自包含可移植 bundle | `/home/pine/openpi_bundle_199999`（含 DEPLOYMENT_199999.md） | 199999 base 的便携部署包 |
| 备选独立 bundle | `/home/pine/ckpt_RAM20000`、`/home/pine/ram_only_ckpt_20000`、`/home/pine/ram_only_ckpt_40000` | 各含 `params/`+`assets/` |
| policy-config 定义 | `openpi/src/openpi/training/config.py:1114-1168` (`pine_foundry_rl_a1_0708`) | Pi0Config(pi05, action_horizon=50, discrete_state_input) |
| vendored 相机驱动 | `/home/pine/pine_data/webapp/record_multi_camera_npy_web.py` | → 精简后拷进 `vendor/` |
| vendored gripper 驱动 | `/home/pine/pine_data/spacemouse_teleoperation_datafoundry/robotiq_gripper.py` | → 拷进 `vendor/` |
| helper venv（参考） | `/home/pine/pine_data/data_record_env` (py3.10) | pyrealsense2/ur_rtde/spnav 的可用组合 |
| **【删】RL_Token** | `/home/pine/openpi/RL_Token/checkpoints/rl_token_ram_20260628/rl_token_step5000.pt` | 不同步 |

---

## 8. 实现计划（确认后分阶段）

1. **骨架 + config**：建包结构、`HostConfig` dataclass + YAML 加载/校验、`host.example.yaml`。
2. **server**：`serve.py` = 纯 CFG serve（剥 `_RLTokenCFGPolicy`，直接 `create_trained_cfg_policy`）。可独立冒烟。
3. **hardware**：从 `deploy_pi05_haoyuan*` 抽 `URArm`(velocity-continuous)、`RobotiqGripperClient`、`MultiCameraManager`、`state`；vendored 驱动拷入。去 forceMode/monkeypatch。
4. **teleop**：`SpaceMouseReader` + `InterventionController`（4 异常 → 1 结果）。
5. **recording + control**：`LeRobotEpisodeRecorder`(+可选 Raw) 统一 discard；`KeyboardEpisodeController`。
6. **client**：`RolloutClient.run_online_control` 收口全部（改挂 async 干净基类，去 RL 分支），显式组合替代 monkeypatch。
7. **合进程**（若选 2 进程）：把 helper 逻辑内联为线程，删 pickle-stdio / 文件 teleop 信号。
8. **README + scripts + 冒烟**：迁移清单、`serve.sh`/`rollout.sh`、`--dry-run`。
9. **验证**：对 §5 每条不变量做针对性检查；单条 rollout 端到端存盘复检。

---

## 9. 需要你拍板的决策

- **A. 进程拓扑**：推荐**合并成 2 进程**（单机器人 client，最干净、消掉 pickle/文件 IPC）；还是**保留 3 进程**（env 隔离更稳，但保留旧的子进程/IPC 复杂度）？
- **B. 包落位与命名**：新目录放在 `openpi/openpi_rollout/`（跟现有代码同仓，实现时能直接复用 openpi_client / cfg_policy）？还是独立目录 `~/rollout_clean`（更"干净迁移"，但要处理 openpi 依赖引用）？包名 `openpi_rollout` 可否？
- **C. 录制格式**：默认 **LeRobot only**（推荐，标准可训练格式，discard=写空）；还是 **LeRobot + RawPolicy trace**（多一份逐步 jsonl+npy，便于回放调试）？
- **D. 保真取舍再确认**：`MotionSafetyFilter`（纯位置钳制）与 `pause` 键——**默认关、可配开**是否 OK？gripper-guard 工作区启发式默认关（绑桌面几何）是否 OK？
