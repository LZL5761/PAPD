# PAPD Next Steps

## 下一步只改 PAPD 参数

- 保持当前 mixed-scene 训练协议不变
- 保持 PPO 和 PPO-Lagrangian 不变
- 只调整 PAPD 的约束强度

## 第一轮建议

- `cost_weight`: `42.0 -> 32.0`
- `pid_Kp`: `0.12 -> 0.08`
- `pid_Ki`: `0.006 -> 0.002`
- `pid_Kd`: `0.04 -> 0.03`

## 第二轮建议

- 如果第一轮后 PAPD 成功率仍明显低于 `PPO-Lagrangian`
- 再继续下调：

- `cost_weight`: `32.0 -> 28.0`
- `pid_Kp`: `0.08 -> 0.06`
- `pid_Ki`: `0.002 -> 0.001`
- `pid_Kd`: `0.03 -> 0.02`

## 暂时不要改

- 不要改 mixed-scene 采样策略
- 不要改 `per-scene aggregate` 约束方案
- 不要改 PPO / PPO-Lagrangian 的训练参数
- 不要改评估脚本的公平性协议

## 目标

- 先把 PAPD 成功率提高到 `40%+`
- 同时保持 PAPD 的关键风险低于 `PPO-Lagrangian`
