# AlohaMini Quest 控制映射

## 当前控制模式

- 右手柄控制右机械臂
- r_grip：机械臂运动使能
- r_trigger：计划控制右夹爪

## 手柄姿态映射

- 手柄平移 → shoulder_pan / shoulder_lift / elbow_flex
- 手柄 roll → wrist_flex
- 手柄 yaw → wrist_yaw
- 手柄 pitch → wrist_roll

## 已确认的特殊映射

- 实际 wrist_roll 使用 arm_right_gripper.pos
- 实际 gripper 使用 arm_right_wrist_roll.pos

## 当前问题

- 缺少 UDP 超时保护
- 缺少关节独立限位
- 缺少接近限位减速
- 缺少软件急停
- 初始位复位流程尚未整合
