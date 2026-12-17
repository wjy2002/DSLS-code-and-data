# DSLS Main Experiment

仅包含 **主实验（Main Scenario, `TaV=3, HeV=2, IRS=48, MED3`）** 的算法实现、环境仿真与训练/评测入口代码（不含绘图脚本及实验最终结果数据）。

## 目录结构

- `configs/main_protocol.json`：主实验协议配置（仅含 `main` 场景及 6 个对比算法：`dsls`, `fixed_original`, `ddqn_standard`, `shared_td3`, `random_standard`, `greedy`）。
- `configs/formal_v7/main.json` & `configs/rpc_splits_v7.json`：主场景物理参数与阿里 RPC 拓扑划分数据集。
- `dsls/`, `v5/`, `v6/`, `v7/`, `v8/`, `scenario_audit/`：主实验核心算法、物理环境与网络实现。
- `native/`：`risk_core.c` 与编译配置（Linux 含 `.so`；在未编译 C 扩展的 Windows 环境，`v7/risk_native.py` 自动使用等价 Python/NumPy 参考实现）。
- `run_main.py`：主实验训练、A3 在线耗时测量与测试集评估入口。
- `verify_main.py`：本地端到端冒烟验证（校验 6 算法加载与物理守恒一致）。

## 快速运行

```bash
# 1. 本地冒烟与物理守恒验证
python verify_main.py

# 2. 运行主实验（训练 -> A3 计时测量 -> 30 场景评估）
python run_main.py all --workers 4
```
