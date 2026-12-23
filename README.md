# HD-DentalPrior

单牙形变先验、双颌装配与结构化几何编辑。默认编译接口见 [DentGraphCompiler](src/dentgraph/compiler.py)，候选算法从 [Engine](src/geometry/engine.py) 开始。改动算法前先读[坐标、拓扑与权重约定](ARCHITECTURE.md)。

## 只用源码

在仓库根目录和独立 Python 环境中运行。参考环境为 Python 3.11，依赖见 [requirements.txt](requirements.txt)。协议、路径和基础几何测试可在 CPU 上执行。没有配置资产时，测试会跳过需要模型的编译器用例。

~~~powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path ./src).Path
python -B -m unittest discover -s tests -v
~~~

## 使用已有资产

仓库不分发模型、样本或实验结果。设置外部资产目录和可信校验清单后，运行 `python -B -m eval.verify` 核验 16 类权重、L0 图谱和划分。请先阅读[配置、验证与回滚](docs/OPERATIONS.md)。显式指定自定义模型目录时，调用方负责核验来源和完整性。

```python
from dentgraph import DentGraphCompiler, apply_dentpatch

compiler = DentGraphCompiler(device="cpu")
state = compiler.new_state()
patch = {"upper": {"teeth": {"11": {"semantic_delta": {"md_width_mm": 0.2}}}}}
edited, logs, errors = apply_dentpatch(state, patch, compiler.atlas)
if errors:
    raise ValueError(errors)
mesh = compiler.compile(edited)
print(len(mesh["upper"]), len(mesh["lower"]))  # 14 14
```

按牙位访问 `mesh["upper"][11]`。渲染前过滤封底，见 [坐标与权重契约](ARCHITECTURE.md)。

## 从哪里继续开发

| 目标 | 维护入口 | 边界 |
|---|---|---|
| 单牙形变与可微测量 | [model.py](src/prior/model.py)、[anatomy.py](src/prior/anatomy.py) | 语义维数 K，残差维数 18−K |
| 装配、持久状态、双向编辑 | [arch_model.py](src/arch_model.py)、[compiler.py](src/dentgraph/compiler.py) | V1 默认版，支持显式 `model_dir` |
| 高清几何、局部操作、接触 | [engine.py](src/geometry/engine.py)、[physical.py](src/geometry/physical.py)、[mesh.py](src/geometry/mesh.py) | 候选版依赖新旧两套模型与对应数据 |
| 单轮输入表达 | [interfaces.py](src/dentgraph/interfaces.py)、[protocol.py](src/dentgraph/protocol.py) | J、T、D、H、G 统一解析为同一种编辑记录 |
| 训练与预处理 | [train](train/) | 输出到独立的新运行目录 |
| 几何计分与证据核验 | [judge.py](eval/judge.py)、[verify.py](eval/verify.py) | 区分计分和不调用模型的文件核验 |

修改几何时保持协议和计分器不变。研究协议时固定几何执行器。原版 `src/anatomy.py`、`train_prior.py`、`build_correspondence.py` 只保留兼容导入。
