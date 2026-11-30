# ICVEC Robot Vision

ICVEC（Instruction-Conditioned View-consistent Evidence Calibration）是一个
机器人目标选择研究原型。它融合检测候选、指令语义、外观特征和多视角 RGB-D
几何证据，再通过校准分数与 conformal 拒识决定是否接受目标。

## 当前包含内容

- 跨视角候选关联：三维协方差感知的 Mahalanobis 门控、外观嵌入代价和
  Hungarian 一对一分配。
- 目标证据融合：检测置信度、类别/属性/关系匹配、视角支持度、几何一致性、
  定位质量和掩码质量。
- 训练与校准：逻辑回归证据校准、温度拟合、split conformal 候选拒识。
- 推理：校准后的候选集合不是唯一目标时，拒绝自动选择。

## 环境

- Python 3.9 或更高版本。
- ICVEC 代码仅依赖 Python 标准库，不需要 PyTorch、NumPy、CUDA 或联网安装包。
- 在仓库根目录运行命令，以便 Python 导入 `icvec_robot_vision`。

## 训练

准备场景级 JSONL 数据，划分为互不重叠的 `train`、`temperature` 和
`conformal` 三个 split，然后运行：

```powershell
python -m icvec_robot_vision.train --input data/candidates.jsonl --output artifacts/icvec.json --alpha 0.05
```

每行需包含唯一 `scene_id`、`split`、`target_instance_id` 和 `candidates`。
训练与温度校准 split 都需要正、负候选。目标实例在不同视角中需使用相同
`instance_id`。完整字段、JSONL 示例、标签要求和算法公式见
[RESEARCH.md](RESEARCH.md)。

## 推理

推理输入为上游模型已生成候选结果的场景级 JSONL：

```powershell
python -m icvec_robot_vision.infer --model artifacts/icvec.json --input data/inference.jsonl --output outputs/predictions.jsonl
```

输出包括候选假设、三维中心及协方差、conformal 集合和 `accepted` 状态。只有
集合中恰好有一个候选时才接受自动选择；其他情况需要补充观测或人工复核。

## 范围与限制

本仓库提供的是**候选生成之后**的 ICVEC 训练与推理实现。Grounding DINO、SAM、
LLM/VLM、VLA 的模型代码和权重、相机驱动及机器人控制接口不包含在项目中；
上游适配器需提供检测框、掩码、语义/属性评分、外观嵌入和统一坐标系下的
RGB-D 位置。合成冒烟运行只验证代码流程，不代表真实数据上的精度提升。

Conformal 覆盖性质依赖校准与部署任务的可交换性；它不保证接受样本上的条件
精确率，也不会单独提高检测器的 mAP。

## 代码结构

- `icvec_robot_vision/icvec.py`：核心算法、关联、融合和 conformal 选择。
- `icvec_robot_vision/train.py`：校准器训练命令。
- `icvec_robot_vision/infer.py`：候选级推理命令。
- `icvec_robot_vision/dataio.py`：JSONL 与模型工件读写。
- `examples/rank_candidates.py`：最小 API 调用示例。
