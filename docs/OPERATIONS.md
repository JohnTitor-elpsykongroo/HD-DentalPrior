# 配置、验证与回滚

## 本机配置

在当前进程设置环境变量。实际值放在仓库外的私有配置中。不要将密钥写入配置、参数、日志或仓库。

| 变量 | 用途 |
|---|---|
| HD_DENTAL_ASSETS | 资产绝对目录。默认模型在 models/hd_prior，协议划分在 splits |
| HD_DENTAL_MANIFEST | 可信资产清单绝对路径，默认读取资产目录下的 manifests/assets.json |
| HD_DENTAL_RUNS | 独立的运行输出绝对目录，默认是资产工作区的 runs |
| HD_DENTAL_SSH | 本机已有的 SSH 主机别名 |
| HD_DENTAL_SSH_CONFIG | 可选，独立的 OpenSSH 配置路径 |
| HD_DENTAL_REMOTE | 远端 Windows 工作区绝对路径 |

资产清单的 sha256 字段按组存储相对路径和 SHA-256 摘要。default 覆盖模型、图谱与划分。候选执行器还检查 retrained 和 correspondence。每次发布将源码提交号、资产清单摘要、运行环境和回滚版本存入私有记录。不要从待验证的模型包中自动信任一份新清单。

## 私有清单约定

默认模型只需要 sha256.default 组。以下字段在对应功能启用时检查。对照值应由实验冻结时的清单提供，不能根据本次运行结果动态生成。

| 字段 | 用途 |
|---|---|
| workspace.repair | 重训模型和配套输入相对于工作区的子目录名 |
| workspace.protocol_ablation | 协议锁所在的相对子目录名 |
| validation.complete_training_count | 具有完整牙列的训练个体数 |
| validation.response_status_counts | 回答状态到预期条数的映射 |
| validation.responses_per_model | 每个模型的预期记录数 |

## 入口与条件

从项目根目录运行，将 src 加到 PYTHONPATH。运行单测时先按需配置资产。未提供资产时不会自动下载。

~~~powershell
$env:PYTHONPATH = (Resolve-Path ./src).Path
python -B -m unittest discover -s tests -v
python -B -m eval.verify
~~~

- 校验服务器候选资产时增加 --workspace 和工作区绝对路径。校验证据镜像时增加 --reports --evidence-root 和 reports 的上级目录。这些校验只读文件。
- 候选几何使用 geometry.Engine(root)，需要 CUDA、MeshLib、对应分片和配套的重训目录。默认 root 来自 HD_DENTAL_ASSETS。单进程复用一个实例。
- eval.judge.evaluate 使用引擎、实验臂、固定种子、规范编辑记录和独立的基线字典。语言正确性和几何评分分开报告。
- 训练模块依次为 train.extract_corpus、train.build_correspondence、train.atlas 和 train.train_prior。通过 python -m 模块名 --help 核对参数。显式提供 --root 与新 --run-id。--source runs/编号 指向同一输出根下的已有输入，--source retrained 使用清单中定义的重训目录。旧版重训使用修复过的对应分片，普通配准不会自动复现该修复。

## 几何重放

复用原冻结输入与网格摘要算法。牙冠细分按拓扑边序逐点相加，避免并发写入打乱浮点顺序。测试以 CPU 顺序累加校验 CUDA 结果。旧版并发累加生成的网格摘要保留在原记录中，不能用新摘要替换。跨版本核验需分别比对原始几何判定、缺陷集合、测量值和逐字节哈希。重放保持同一模型、输入锁、线程设置、硬件和数值库版本。

## 源码发布

从干净分支运行。目标工作区应提供 .venv 下的 Python。旧版源码、历史包、研究产物与本机配置不参与传输。

1. 运行 python -B tools/sync.py --check 离线核对本次发布内容。
2. 运行 python -B tools/sync.py 将指定提交暂存到 releases 下以提交号命名的独立目录。接收端逐文件核验，已有同名目录不会被覆盖。
3. 在暂存目录分别运行资产核验、测试与已授权的回归验证。核实外部资产清单和冻结输入锁。
4. 运行 python -B tools/sync.py --activate --expected 旧提交完整哈希。接收端再次校验并原子切换 CURRENT，不控制任何服务。
5. 回退到另一已暂存的干净版本时使用 --ref 分支或标签 --activate --expected 当前提交完整哈希。跨历史版本回滚用私有恢复目录内的原始指针、原资产清单和独立旧仓库，避免混入旧提交。
