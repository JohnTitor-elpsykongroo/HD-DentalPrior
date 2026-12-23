# HD-DentalPrior 技术架构与交接手册（人 / AI Agent 必读）

当前接口以源码、外部模型及其校验清单为准。

---

## 1. 两个坐标系（绝对不可混用！）

### 1.1 单牙局部坐标系 `AnatFrame`（`src/prior/anatomy.py`）
每颗牙齿权重（`U1..U8`, `L1..L8`）的 `v_mean` 与形变基 `Phi` 全部定义在统一局部坐标系（单位：`mm`）：
- `+X`：**远中（Distal）**，`-X`：近中（Mesial）
- `+Y`：**颊侧 / 唇侧（Buccal / Labial）**，`-Y`：舌侧 / 腭侧
- `+Z`：**咬合面 / 切端（Occlusal / Incisal）**，颈缘平面在 `z ≈ 0`

### 1.2 全口世界坐标系 `Clinical Bite World`（`src/arch_model.py`）
坐标方向按正畸正面口内照定义。
- `+X`：**患者左侧（Q2 / Q3，对应正面照片右侧）**；`-X`：**患者右侧（Q1 / Q4，对应正面照片左侧）**
- `+Y`：**后牙方向（Posterior）**；`-Y`：前牙切端方向
- `+Z`：**上方（Superior）**——上颌牙冠朝 `-Z` 向下萌出，下颌牙冠朝 `+Z` 向上萌出
- **上颌局部到世界变换**：`arch_model.py` 已在拟合 `l0_arch_atlas.json` 时将 `R_Y180 = diag(-1, 1, -1)` 预乘进上颌每颗牙的基底矩阵 `B`。因此下游直接做 `v_local @ B + origin` 即可得到世界坐标，**不要再重复乘 `R_Y180`！**

---

## 2. `HDDentalPrior` 数学结构与 `.pt` 权重 Schema

### 2.1 三层正交分解（`src/prior/model.py`）
对于任意牙齿类别 $c \in \{U1..U8, L1..L8\}$：
1. **平滑生物子空间 $\Phi \in \mathbb{R}^{52 \times V \times 3}$**：前 44 维 Teeth3DS 训练集 PCA 模态 + 8 维临床多项式，经 QR 严格正交归一化。
2. **L1 临床语义基 $W_{\text{sem}} \in \mathbb{R}^{K \times 52}$ + 非线性补偿 $\text{nl}_{\text{sem}}$**：
   - 在 $c=0$ 处求可微测量算子 $M_{\text{diff}}(V)$ 的精确雅可比 $A = \partial M / \partial c$；
   - 取最大似然右逆 $W_{\text{sem,phys}} = (A \Sigma_c A^\top + \epsilon I)^{-1} A \Sigma_c$，保证 $W_{\text{sem}} A^\top = I_K$（改宽度时不串扰厚度与冠高）；
   - 输入经过 `3.0 * tanh(s_norm / 3.0)` 饱和后送入零初始化 MLP `nl_sem`，消除大形变时的二阶漂移。
   - **前牙 $K=5$ vs 后牙 $K=6$**：
     - 前牙（`U1..U3`, `L1..L3`）：`[md_width_mm, bl_thick_mm, crown_height_mm, cervical_taper, buccal_prominence_mm]`（刻意去掉 `occlusal_relief_mm` 避免与切端冠高共线）。
     - 后牙（`U4..U8`, `L4..U8`）：额外包含 `occlusal_relief_mm`。
3. **L2 严格零空间残差基 $W_{\text{res}} \in \mathbb{R}^{(18-K) \times 52}$**：
   - 投影至测量零空间 $P_{\text{null}} = I - W_{\text{sem}}^\top A$ 后做 SVD 取前 18−K 维，前牙 13 维，后牙 12 维，满足 $A P_{\text{null}} = 0$。
   - **物理意义**：微调 L2 细节（牙尖圆度、边缘嵴、轮廓特征）在参考点满足一阶零空间约束。有限位移仍需测量。
4. **L3 局部解剖分区笼 `part_fields` + 切端磨耗算子 `apply_incisal_wear`**：支持单牙局部牙尖/沟窝微雕与磨耗斜面。

### 2.2 每个 `models/hd_prior/{CLS}_hd_prior.pt` 文件包含的键

| Key | 类型 / 形状 | 说明 |
|---|---|---|
| `cls_name` / `fdi` | `str` / `int` | 如 `"U1"` / `11`（所有 Q2/Q3 牙位通过 `B` 镜像复用 Q1/Q4 权重） |
| `state_dict` | `dict` | 含 `v_mean [V,3]`, `Phi [52,V,3]`, `m_mean [K]`, `m_std [K]`, `W_sem [K,52]`, `W_res [18-K,52]`, `part_fields [Z,V,3]`, `nl_sem.*` |
| `f0` | `np.ndarray [F,3]` | 完整水密三角面索引（含封底！） |
| `is_crown` | `np.ndarray [V]` | `1` = 真实牙冠表面，`0` = 底部水密封盖顶点 |
| `measure_names` | `List[str]` | L1 语义维度顺序（长度 5 或 6） |
| `part_names` | `List[str]` | L3 解剖分区名称列表 |
| `pca_Vt20` / `W_pca_sem` | `np.ndarray` | 供 Legacy PCA 对照实验使用的基线参数 |

---

## 3. 五大硬避坑指南

> [!CAUTION]
> **坑 1：底部水密封盖 `is_crown == 0` 必须过滤！**
> 所有 `.pt` 模板都在颈缘下方做了星形水密封盖以便 3D 体积计算。**在做 2D 投影、轮廓匹配、3D 渲染、STL 导出或口扫距离评测前，必须执行纯牙冠过滤**：
> ```python
> ic = ck["is_crown"].astype(bool)
> f_crown = ck["f0"][ic[ck["f0"]].all(axis=1)]
> ```
> 否则封底大三角面会拉偏投影质心并严重污染口扫误差。

> [!CAUTION]
> **坑 2：左侧象限（Q2: 21–28, Q3: 31–38）镜像后必须翻转面法向！**
> 16 类模板只存右半口标准形态，左半口通过 `l0_arch_atlas.json` 中 `det(B0) < 0` 的反射矩阵镜像生成。**只要 `np.linalg.det(B0) < 0`，三角面必须翻转绕序 `f_crown[:, [0, 2, 1]]`**，否则 OpenGL/WebGL 背面剔除与 STL 法线全反！

> [!CAUTION]
> **坑 3：`assemble_full_dentition()` 只平移顶点 `v`，不更新 `origin`！**
> `FullDentitionEngine.assemble_full_dentition()` 在做双颌咬合落座时，直接平移了 `asm["lower"][f]["v"]`，而字典里的 `origin` 字段保留的是落座前的原始值。
> 如果下游求解器需要求默认下颌落座向量 `dz_seat`，**必须用顶点均值差**：
> ```python
> dz_seat = np.mean([asm0["lower"][f]["v"].mean(0) - lr0[f]["v"].mean(0) for f in okf], axis=0)
> # 使用平移后的顶点计算位移，单独比较 origin 会得到零向量。
> ```

> [!WARNING]
> **坑 4　模型尺度与牙列发育阶段**
> 先检查输入的单位和牙弓尺度，再根据可信测量设置 global_scale。牙齿缺失本身不足以判断发育阶段，不能把缺牙直接当成混合牙列的依据。

> **坑 5　模型与路径绑定**
> 默认权重由外部资产目录定位，加载前校验摘要。自定义 model_dir 必须是可信、完整的模型目录。旧版 PyTorch 文件含 NumPy 对象，不能加载来源未知的文件。缺少任一牙类应立即报错。两套权重不可混用，即使图谱和拓扑一致，语义尺度及残差坐标也可能不同。

## 4. 两种输入契约

- V1 编译器位于 [compiler.py](src/dentgraph/compiler.py)。用 DentGraphCompiler(device="cpu", model_dir=...) 构造。new_state() 返回可持久化状态，apply_dentpatch(state, patch, atlas) 返回新状态、日志和错误。已识别参数出错时返回原状态，未知顶层字段可能被忽略。用 compiler.compile(state) 装配，decompile_clinical_diff 回读差异。
- 单轮研究协议位于 [protocol.py](src/dentgraph/protocol.py)。[interfaces.py](src/dentgraph/interfaces.py) 将普通 JSON、直接算子、嵌套表示和两种结构消融统一转换为 condition、fdi、value、angle、edits。普通编辑按牙位与算子排序，禁止同次混入特殊条件。这里的记录不能直接作为完整 V1 状态。
- [候选执行器](src/geometry/engine.py) 对每类旧版和重训版检查 f0 和 is_crown，仅读取训练行，用私有校验清单核对完整训练个体的数量。原尺度来自旧模型，候选使用重训形态、细分、物理编辑与牙弓装配。原生高分辨率模板属于历史独立生成路线。

训练和评测入口见 [操作说明](docs/OPERATIONS.md)。
