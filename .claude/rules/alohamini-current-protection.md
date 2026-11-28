# AlohaMini 电流保护开发交接

## 当前任务

在 `codex/alohamini-current-protection` 分支上改进 AlohaMini 的电流保护。目标是在启停、换向、带载保持和夹爪接触时减少电流峰值与持续堵转，保留现场已验证的关节活动范围。Xavier 的协同工作树是 `/nvme/lerobot_alohamini_current_protection`，已有 Conda 环境是 `lerobot_alohamini`。

接手时先看 `git status --short --branch` 和近期提交。按下文阶段一从源码和离线测试开始，向操作者说明准备改哪条路径、现有反馈缺什么，以及如何验证。

## 系统和代码入口

系统用 Quest 3 遥操作 AlohaMini 的双臂、夹爪、移动底盘和升降轴，采集用于 VLA 训练的演示。现场的 Quest Unity 应用通过 Windows 热点把 UDP 发给 Windows，Windows 转发到 Xavier。Xavier 上的 Bridge 接收 UDP，通常是 5005 端口，并经 LeKiwiClient 向同机 Host 发送动作。Host 通过左右飞特总线驱动舵机，并把关节状态和摄像头画面送回 Bridge。ZMQ 默认用 5555 发命令和 5556 回传观测。

| 入口 | 作用 |
| --- | --- |
| [采集操作说明](../../examples/alohamini/DATA_COLLECTION_README.md) | 现场拓扑、启动顺序、软件急停和采集流程 |
| [Quest Bridge](../../examples/alohamini/quest_mobile_dual_arm_safe_bridge.py) | UDP、按键使能、关节边界、夹爪卸力、底盘与升降互斥、超时和急停 |
| [Host 循环](../../src/lerobot/robots/alohamini/lekiwi_host.py) 和 [LeKiwi](../../src/lerobot/robots/alohamini/lekiwi.py) | 接收动作、通信看门狗、`send_action()` 写入总线、`get_observation()` 读取反馈和执行现有过流检查 |
| [升降轴](../../src/lerobot/robots/alohamini/lift_axis.py) 和 [飞特寄存器](../../src/lerobot/motors/feetech/tables.py) | 升降归零和动作控制，STS 反馈与保护寄存器映射 |
| [采集记录器](../../examples/alohamini/quest_session_recorder.py) | 记录 Quest 原始输入、Bridge 动作、机器人状态和五路视频，输出 LeRobot 数据集 |
| [安全保护验证记录](../../docs/project/安全保护验证记录.md) | 现场之前验证过的关节范围、超时、冻结、急停和复位行为 |

Host 的 `alohamini2` 配置见 `lekiwi.py` 中的 `_ROBOT_SPECS`。确认实物型号和供电后再确定电流参数。左右总线有重复的 ID，用总线加电机 ID 区分。Bridge 默认的物理左夹爪使用左总线 ID5（`arm_left_wrist_yaw.pos`），物理右夹爪使用右总线 ID6（`arm_right_wrist_roll.pos`）。左腕 ID6 是已知异常关节，继续沿用现有禁控设置。

## 已完成和待验证

- `d10848c` 已修正 STS `Present_Current` 的第 15 位方向解码。Host 和升降归零以电流幅值判断。原始 `0x800A` 是 `-10` 个计数，保护比较值为 `65 mA`。Windows 跑过 75 项针对性测试及 Host、升降的离线检查，Xavier 真机行为仍待验证。 [飞特 STS 内存表](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/)
- 现有 Host 在观测循环约每 200 ms 采电流，阈值是 2000 mA，三次连续超限触发。升降过流会停轴并锁存，其余触发会尝试停止底盘和升降、断开连接并退出。保留这条保护路径作为重构期间的后备。
- 先沿用既有机械范围、初始位、左右映射、标定、Bridge 使能与卸力逻辑、急停和看门狗。现场初始位及相机等机型配置在 Xavier 原采集目录 `/nvme/lerobot_alohamini`。切到协同工作树后，真机运行前确认仍使用现场配置，包括 `ALOHAMINI_CAMERA_CONFIG` 和实际加载的 LeRobot 源码位置。
- Host 启动会连接并配置舵机，`LeKiwi.connect()` 会执行 `lift.home()`。开发时使用静态检查、离线回放和模拟总线。通电、归零、下发运动、解除急停和真机启动由现场操作者执行。

## 开发顺序

1. **阶段一先验证反馈和采样时序。** 沿 `get_observation()`、`read_and_check_currents()` 和 `send_action()` 检查左右总线和已有位置缓存。第一笔功能改动以只读、限频的诊断为主。记录单调时间、总线和 ID、电流有符号计数及 mA 幅值、位置和速度、反馈有效性、Host 最近成功下发的目标与保护事件。能从现有读数获取时，关联舵机状态、电压和温度。若只能读到解码后的计数，按解码计数记录。分别统计五路视频采集时的反馈延迟和丢样，保持控制循环的时序。
2. **阶段二在 Host 写入前按关节降载和锁存。** 以新鲜反馈为依据，逐步限制目标推进速度和目标相对实际位置的领先量，并在电流稳定后逐步放开。堵转判定联合高电流、低实际速度和持续的目标误差，使用实际经过时间。明确夹爪、带载肩肘和升降轴各自的处置与恢复条件。舵机告警或持续堵转锁存后，拦住新的推进目标，恢复依赖现场确认和新鲜反馈。反馈缺失或过期时沿用现有通信降级，禁止把缺失值当零电流来解除保护。动作比较使用一致的单位和坐标。
3. **阶段三核对舵机本地兜底，再评估热保护。** 现场先读回每轴的 `Unloading_Condition`、`Protection_Current`、`Over_Current_Protection_Time` 和 `Status`，核对实际型号、保护使能及告警恢复行为。获得持续电流和温升数据后再标定带冷却的 `I²t`。永久寄存器写入、热限值和带载卸力策略需基于现场验证。

阶段二按轴采用实测阈值。优先用影子判定比较日志，确认可靠后才让新判定介入正常动作。肩肘和升降轴要先验证能安全承载再选择保持或卸力。采集侧新增保护介入时，要区分 Bridge 请求、Host 实际下发及舵机反馈，便于识别训练轨迹里的保护动作。

## 验收与协作

- 离线覆盖正反向电流、低电流、真实超限、左右同 ID、通信超时和陈旧反馈。阶段二再覆盖堵转的联合判定、限幅释放、锁存后重复指令、恢复时的首帧，以及正常跟踪。复用 [STS 电流回归测试](../../tests/motors/test_feetech_current.py) 并按 [仓库开发约定](../../AGENTS.md) 运行针对性测试。
- 真机由操作者在同一已验证初始位、同等负载和五路采集条件下分轮对照启动、换向、带载保持和夹爪接触。比较电流峰值、超限持续时间、温升、误触发、反馈延迟和故障后承载。交接时分别报告静态检查、离线测试和真机结果。
- Windows 与 Xavier 用同一 GitHub 分支协作。先用快进同步，完成一项并验证后做小提交。现场配置、采集数据和 API 密钥保留在设备上。Xavier 的 GitHub 与模型外连沿用 Windows 的 SSH 隧道。
