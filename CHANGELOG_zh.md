# CHANGELOG（cospacefold）

## 2026-12-02：教程只保留真实 small-intestine 数据

- 教程入口统一为 `tutorials/small_intestine/`，使用已有的 12 个 tissue units、4,269 个 spots、保存好的 CoSpaceFold auto 拟合与图。
- 移除默认使用 simulated data 的通用教程。开发检查 notebook 和模拟数据方向检查脚本移至 `tests/manual/`，不再列为用户教程。
- README、API 文档入口及打包文件同步更新。此次不新增 skin 教程；包代码、API、数据、保存的模型、图与 benchmark 均未改动。
- 以下旧版本条目保留当时的路径，作为历史记录。

> 公开的 repository 不包含 version 0.1 的历史材料（`REPRODUCTION_zh.md`、`MIGRATION_zh.md`、`provenance.json`、`examples/legacy_v0_1/`、旧 tutorial、zip bundle 与 wheel）；下文提到它们，只是作为记录。

## 0.2.3（2026-11-02）：使用性改进（数值不变）

algorithm version 不变：`cospacefold-S1-reference-free-2026-10-17`。alignment、training、defaults 与 cache 检查都没有改变。

- **新增：** `cf.plotting.plot_spatial(data 或 run.coords, iso, ...)` 与 `run.plot_spatial(iso=None, ...)`：在原始 spot 坐标上画出 axis；每个 slide 一个 panel，所有 panel 的长度比例相同（较小的组织不被放大），颜色范围共用；返回 matplotlib Figure，`path=` 时保存；`um_per_px=` 可把坐标换成 µm。`run.plot_spatial` 使用保存的坐标，`load_run` 之后不需要原始数据。
- **新增：** run 的作图方法（`plot_spatial`、`plot_celltype_fraction`、`plot_gene_expression`、`plot_gene_celltype`、`plot_celltype_gene_matrix`）接受 `iso=`：`run.orient_output(...)` 返回的 `OrientedOutput`，或恰好覆盖 run 全部 barcode 的 pandas Series；不给时仍用 `run.isodepth`。缺失、多余、重复的 barcode 或非有限值会报错。
- **新增：** `cf.example.synthetic_data()`：一个小的 synthetic 数据集（2 个 slide、3 个 unit、872 个 spot）及其模拟的真实 depth，用于不拟合模型时练习作图；不是生物学结果。
- **修正：** `plotting._sfkey` 把标准的 `A1|AAAC-1` 变成 `A1|AAAC-1|AAAC-1`，使 `CellTypeZ` 的 CSV 无法与 `run.isodepth` 对齐。现在标准格式保持不变，历史的 `A1Dec2024_...|AAAC-1` 仍映射为 `A1|AAAC-1`；格式不对或重复的 barcode 报错，与 axis 部分匹配时打印数量，不再静默。
- **修正：** `plotting.py` 在 import 时执行 `warnings.filterwarnings("ignore")`，在整个 session 中隐藏了所有 warning（包括 `AlignmentWarning` 与 `LegacyOrientationWarning`）。现在只在作图函数内部忽略 warning。低层作图函数在 axis 有重复 barcode 时报错，缺少值的 spot 会被报告。
- **文档：** README 缩短为安装、输入格式、quick start、结果；详细内容（procedure、options、global direction、orientation、structure scan、作图函数的 axis 规则、cache 规则、历史）移到 `docs/REFERENCE.md`。`tutorials/current/CoSpaceFold_current_tutorial.ipynb` 改写为面向使用者的教程；0.2.2 的 solver / invariance / smoke 内容移到 `tutorials/developer/CoSpaceFold_solver_reference.ipynb`。
- **Tests：** 新增 `tests/test_plotting.py`（barcode key、Z 匹配、spatial map 的对齐 / 比例 / 颜色、run 作图方法的 `iso=`、没有全局 warning filter）；只用 synthetic data，不训练 network。
- **code identity：** version 与 `pipeline.py` 的作图方法改变了 code identity；0.2.2 的 work directory 不会被 0.2.3 静默继续（新 work directory，或 `accept_code_lineage`）。

## 0.2.2（2026-11-02）：当前 tutorial 与安装说明（数值不变）

algorithm version 不变：`cospacefold-S1-reference-free-2026-10-17`。这一版只改交付与文档，不改任何算法。

- **核心已在 0.2.0 / 0.2.1 完成（本版没有改）：** pipeline 调用 `align.spectral_align`（每个 unit 内对 `[1, z_u]` 的 OLS projection、cohort centring、leading singular vector；没有 iteration，没有初始值，没有 reference cell type；signed per-unit slope；global sign 由 loading convention 决定）；`align.legacy_als_align` 只用于检查 0.1 的结果，`align.als_align` 报错；constructor 拒绝 `ref_celltype` / `ref_high` / `als_iters`；可选的 `run.orient_output` 只作用于输出。
- **本版的改动：** version 0.2.2（`pyproject.toml`、`cospacefold/_util.py` 的 `PACKAGE_VERSION`、`tests/test_reference_free.py` 中的 version assertion）；新增 `tutorials/current/`（英文 notebook `CoSpaceFold_current_tutorial.ipynb` 与 README：synthetic direct alignment 及其对 signed per-unit reversal 的不变性、一个 test budget 的 synthetic `PreparedFeatures` end-to-end run、可选的输出方向、完整 budget 的 API 示例作为不执行的说明）；新增 `tutorials/README.md`（当前与历史 tutorial 的区分）；README 的安装命令、版本检查、entry point 的说明（`SpatialData` / `PreparedFeatures` 计算新的 anchor，`FinalInput` 保留给定的 anchor、不是旧 anchor 的升级途径）与 0.2.1 → 0.2.2 的 cache 说明；`MIGRATION_0.2_zh.md` 第 9 节的旧 tutorial 说明与新的第 10 节；`MANIFEST.in`（sdist 包含 `tutorials/README.md` 与 `tutorials/current/`）；`examples/README.md` 指向当前 tutorial。
- **code identity：** package version 是 code identity 的一部分，所以 0.2.1 的 work directory 不能被 0.2.2 静默继续（`CacheMismatchError`；新 work directory，或用 `accept_code_lineage` 明确声明）。
- **历史材料：** `tutorials/beginner/`、`tutorials/beginner_en/`、`tutorials/practical_en/`、tutorial zip bundle 及其中的 0.1.0 wheel 原样保留，没有重建或改写，明确标为 0.1 的历史材料；其中的输出不是当前 spectral alignment 的结果。
- **限制：** 没有重新做真实数据的 training、30-seed scan 或 benchmark metric。anchor 的不变性 test 不说明 0.2 的 final network 与 0.1 等价。

## 0.2.1（2026-10-17）：可选的最终输出方向（output only）

algorithm version 不变：`cospacefold-S1-reference-free-2026-10-17`（alignment 与 training 没有改变）。

- **新增：** `run.orient_output(reference_celltype=<name> 或 reference=<pandas Series>, reference_high=<bool>)`，返回 detached 的 `cospacefold.OrientedOutput`（`.isodepth`、`.depth_oriented`、`.depth_raw`、`.reference`、`.metadata`、`.to_csv(path, overwrite=False)`，CSV 旁边写 `<path>.json` provenance sidecar）。代码在新 module `cospacefold/output.py`；`CoSpaceFold.orient_output` 只调用它。
- **规则：** 默认 isodepth 与 reference 在整个 cohort 上的一个 Spearman correlation；sign 与 `reference_high` 要求的不一致时整个 cohort 一起 reverse（`isodepth_out = 1 - isodepth_default`，`depth_oriented_out = -depth_oriented_default`），不做 per-unit 的变换；reference 或 axis 为常数、correlation 无法计算或 `|rho| ≤ 1e-12` 时为 undetermined（`OrientationWarning`，不 reverse，不编造 sign）。`depth_raw` 始终是 selected seed 的 network 输出。
- **sidecar 是 strict JSON：** correlation 无法计算时（reference 或 axis 为常数），`rho_before` / `rho_after` 在 sidecar 中写成 `null`（`output.metadata` 中仍为 `nan`，`undetermined_reason` 写明原因）；其他任何非有限的值都让 `to_csv` 报错。CSV 与 sidecar 先写临时文件，两个都写完才 rename，失败时两个都不写出。
- **不变的部分：** alignment、warm-up anchor、training、seed selection、fit record、保存的结果、所有 fingerprint、默认的 `run.isodepth` / `run.to_csv`。constructor 收到 `ref_celltype` / `ref_high` 仍以 `TypeError` 报错，error 现在指向 `orient_output`。
- **version：** 0.2.1。code identity 随 version 改变：0.2.0 的 work directory 可以 `load_run` 与 `orient_output`，但用 0.2.1 继续 fit 会以 `CacheMismatchError` 报错（检查没有放宽；新 work directory，或确认 training 数字不变后用 `accept_code_lineage` 声明）。
- **Tests：** 新增 `tests/test_orient_output.py`（17 个 test，全部通过）；完整 test suite 76 个 test，全部通过（58.6 s）；修改前的 0.2.0 baseline 59 个 test，全部通过。只用 synthetic data 与 test budget，没有真实 cohort 的 neural training。
- **跨 version 检查：** 0.2.0 baseline 写出的 synthetic 结果可被 0.2.1 原样读取并 `orient_output`：是；在该 work directory 中继续 fit 被拒：是；在副本上明确 `accept_code_lineage` 后复用 3 个 fit record、0 个重新 training，默认输出与 0.2.0 逐位相同：是；新 work directory 中 0.2.1 的 fit 与 0.2.0 逐位相同：是。
- **文档：** README（新节 “Optional: orient the final output”、global direction、cache 说明）、`MIGRATION_0.2_zh.md` 第 8 节、本 CHANGELOG、`examples/orient_output_synthetic.py`（synthetic，几秒钟）。
- **限制：** reference 的方向由使用者指定，不由 benchmark 结果选择；pooled Spearman 只决定整体 sign，不是 per-unit 的检查；全局 reverse 不改变 fit、pairwise distance 与 W1，但 signed correlation 变号，固定方向的 AUROC 变成 1 − AUROC。

## 0.2.0（2026-10-17）：不再需要 reference cell type

algorithm version：`cospacefold-S1-reference-free-2026-10-17`（0.1.0 为 `cospacefold-S1-2026-10-05`）。迁移说明见 `MIGRATION_0.2_zh.md`。本文中的数字都由 task 目录 `cospacefold_reference_free_20261017` 中的 script 计算，来源文件写在每一节。

### 发布前 code review 的修正（repair 1）

- **问题：** 修正前的 flat-unit diagnostic 用 `|beta_u| ≤ 1e-6 × max|beta|` 判断。当所有 unit 在 aligned axis 上都是常数、shared signal 只由 unit 之间的 offset 携带时，所有 `beta_u` 都只是 roundoff，用 roundoff 与 roundoff 相比会漏掉大多数 flat unit；这个比较还会随各 unit 的 `z_u` 的 affine 变换而改变。reviewer 的例子（3 个 unit，每个 30 个 spot，feature 只有 unit 之间的 offset）在修正前只标记了 ['b']，三个 `beta_u` 为 3.32e-16, 0, -8.31e-17，每个 unit 内 `d` 的 SD 最大为 2.87e-16（`logs/repair1_reproducer_before_fix.json`）。
- **修正：** flat 改用每个 unit 的 spread ratio `|beta_u| · sd(z_u) / sd(d)`，即该 unit 的 fitted coordinate 的 SD 与整个 cohort 的 `d` 的 SD 之比；它不随 `z_u` 的任何 affine 变换改变。ratio ≤ 1e-6 时该 unit 为 flat，并发出 `AlignmentWarning`；所有 unit 都是 flat 时另有一条明确的 warning。diagnostics 新增 `unit_spread_ratio`、`all_units_flat` 与 `thresholds.flat_unit_spread_ratio`。修正后同一个例子标记了 ['a', 'b', 'c']，`all_units_flat` 为 True；fitted coordinate（`beta`、`d` 的 unit 内 SD 与 unit mean）与修正前逐位相同：是（`logs/repair1_reproducer_after_fix.json`）。diagnostic 只发出 warning，不改变任何 fitted coordinate。
- **文档：** `FinalInput.zt` 的说明改为 0.2 推断出的 reference-free aligned anchor，0.1 文件中历史的 ALS anchor 写在明确的 legacy 说明里；`CoSpaceFold.prepare()` 的 docstring 同样改正。
- **新 test：** `test_10_all_flat_offset_only_example`（上面的例子：三个 unit 都被标记，warning 明确，fitted coordinate 不变）与 `test_11_flat_diagnostics_invariant_to_signed_affine_rescaling`（每个 unit 换成 `a_u + c_u z_u`，`|c_u|` 在 1e-3 到 1e3 之间且 sign 任意，8 次；一个部分 flat 的例子与上面的全部 flat 的例子，flat 判断与 spread ratio 都不变）。直接对应的 `tests/test_reference_free.py` 共 11 个 test：全部通过；完整 test suite 共 59 个 test：全部通过（50.7 s；`logs/tests_repair1_relevant.log`、`logs/tests_repair1_full.log`）。
- **三个 benchmark cohort 没有重算**（这次只改 diagnostic 与 docstring）：由已保存的 `verification/results/spectral_unit_beta.csv` 推算，因为 `z_u`（per-unit standardise）与 `d` 的 SD 都约为 1，每个 unit 的 spread ratio 约等于 `|beta_u|`；各 cohort 中最小的 `|beta_u|` 为 AB6 0.551 / CD9 0.882 / SI12 0.654，远高于 1e-6，所以修正前后的两种判断在这些 cohort 上都不会标记任何 unit。
- **存档：** 修正前的报告、QA、COMPLETION、source diff、file hash 与 build（wheel sha256 `8aa3c6fe573f9cca…`）保存在 `archive/pre_repair1_20261017/`，清单与 sha256 见其中的 `ARCHIVE_MANIFEST.json`。0.2.0 在这次修正之前没有发布，所以 version 号不变。

### 改了什么

| 文件 | 改动 | 原因 |
|---|---|---|
| `cospacefold/align.py` | 新增 `spectral_align`：每个 unit 内把每个 feature 换成它对 `[1, z_u]` 的 OLS fitted values，减去 cohort mean，取 leading singular vector；loading sign 约定；明确的失败处理。0.1 的 `als_align` 原样改名为 `legacy_als_align`，pipeline 不再调用；`als_align` 改为抛出说明性的 error | 得到精确的最优解，与任何 unit 的 sign 和 start point 都无关；消除 orthogonal start point 的问题 |
| `cospacefold/orient.py` | `orient(v, ref, ref_high)` 改为 `orient_to_anchor(v, anchor)` | 最终 axis 只朝向本次 run 的 anchor，不使用 cell type |
| `cospacefold/select.py` | 删除 `orient_rank`，新增 `rank_axis` | MI 的输入是 rank 本身，不再按 reference fraction flip |
| `cospacefold/inputs.py` | `FinalInput` 删除 `orient_ref` / `ref_celltype` / `ref_high`；0.1 文件中的这些 key 读入 `legacy_orientation`（只作 provenance）；training fingerprint 不再包含 orientation | 新 run 不使用这些 field，旧文件仍可读取 |
| `cospacefold/pipeline.py` | constructor 删除 `ref_celltype` / `ref_high`，连同 `als_iters` 一起以 `TypeError` 明确报错；upstream 改为 plain rank → MI → spectral anchor（记录 diagnostics）；最终 orientation 朝向 anchor；结果文件不再写 reference field；`load_run` 原样读取 0.1 结果并标记 | 去除 reference cell type；隔离 0.1 的缓存 |
| `cospacefold/_util.py`、`__init__.py`、`records.py` | version 0.2.0、新的 algorithm version、`LegacyOrientationWarning`、`AlignmentWarning`；`records.py` 只改一条 message 文本 | version 隔离；可识别的 warning |
| `pyproject.toml`、`MANIFEST.in` | version 0.2.0、description；sdist 增加两份新文档 | |
| `README.md`、`MIGRATION_zh.md`、`MIGRATION_0.2_zh.md`（新）、`REPRODUCTION_zh.md`（开头加历史说明）、`PROVENANCE.md`、`provenance.json`、`CHANGELOG_zh.md`（新） | 文档 | 说明 default / auto、没有 reference cell type 的用法、任意的全局方向、历史文件的定位 |
| `examples/` | 0.1 的复现 script 移到 `examples/legacy_v0_1/` 并加 version 检查；新增 `run_skin.py`、`run_small_intestine.py` | 旧 example 不再暗示 0.2 能原样复现 0.1 |
| `tests/` | 旧 test 改用新 API；新增 `tests/test_reference_free.py` | 见下文 Tests |

### 没有改什么

rough axis 的 fit、lateral coordinate、MI estimator 与它的 threshold、stage 1 的 feature、`build_targets`、final network 的结构、warm-up 与 joint training、Adam、全部 budget、seed、CV / fold / structure scan 的 rule、seed selection rule、record 与 lifecycle 的复用规则、plotting、data loader。

### 三个 benchmark cohort 的 upstream 检查（没有运行任何 neural network）

输入是 `benchmark_10000_exclude_b134_20261005` 中 frozen 的 selected features 与锁定 seed 的 rough axis 输出（`verification/v10_spectral_vs_frozen_als.py`、`verification/v20_mi_selection_without_reference_flip.py`；结果在 `verification/results/`）。只做 linear algebra 和 MI 的重算，没有加载任何 model，也没有 training。下表中 “arm A” 是 0.1 按 reference fraction flip 之后的输入，“arm B” 是不 flip 的输入。

| dataset | spot 数 | unit 数 | feature 数 | λ2/λ1 | 0.2 方向与 0.1 历史方向 | 0.2 anchor 与 frozen ALS anchor 的最大差（一次 mirror 后，standardised） | rank 完全相同 | arm A 与 arm B 的最大差 | arm A / B 的 rank 完全相同 | 决定 sign 的 feature（margin） |
|---|---|---|---|---|---|---|---|---|---|---|
| AB6 | 1392 | 6 | 16 | 0.23565 | 相反 | 1.24e-14 | 是 | 1.24e-7 | 是 | `ctfrac::Suprabasal`（0.219） |
| CD9 | 3888 | 9 | 25 | 0.17728 | 相同 | 1.18e-14 | 是 | 1.31e-7 | 是 | `ctfrac::monocytes and neutrophils`（0.198） |
| SI12 | 4269 | 12 | 35 | 0.16981 | 相反 | 7.11e-15 | 是 | 1.01e-7 | 是 | `genePC0`（0.093） |

- 保留的 `legacy_als_align` 在三个 cohort 上都逐位复现 frozen anchor（`iso_anchor`、`zt`、`beta`、MSE）：是。重建的 target matrix 与 frozen `S1_inputs.npz` 逐位相同：是。
- 0.2 的 anchor 与 frozen 0.1 ALS anchor 在允许一次全局 mirror 后，三个 cohort 的全部 9549 个 spot 的 rank 都完全相同：是。剩下的差（不超过 1.24e-14）的量级与 0.1 的 1e-12 slope shrink 及 floating-point rounding 相符（没有进一步分解两者）。
- 由于 sign 约定固定了方向，arm A 与 arm B 不需要 mirror，rank 完全相同：是；最大差 1.24e-7 / 1.31e-7 / 1.01e-7（AB6 / CD9 / SI12），来自 0.1 把被 flip 的 unit 存成 float32 的 `1 - rank`。
- 0.2 约定的全局方向与 0.1 的历史方向：AB6、SI12 相反；CD9 相同。这只是对这三个 cohort 的描述，不是规律。

| dataset | 0.1 中被 flip 的 unit | arm A 重算与 frozen MI table 逐位相同 | selected features 相同 | vote 数改变的 feature | median advantage 的最大变化 | selected feature 中 vote 恰好等于 threshold 的个数 | selected feature 的最小 median margin |
|---|---|---|---|---|---|---|---|
| AB6 | B1_1 | 是 | 是（16 个） | 无 | 3.62e-3 | 4 | 1.83e-2 |
| CD9 | C1_3、C1_4、C1_5、D1_3 | 是 | 是（25 个） | Dendritic cells、prolif. EpdSC、upper HF、Granulocytes | 5.01e-3 | 2 | 7.83e-3 |
| SI12 | C1_4 | 是 | 是（35 个） | 无 | 1.81e-3 | 10 | 3.56e-2 |

- 去掉 reference flip 之后，被 flip 的 unit 中 MIz 发生变化的 feature 占 261 / 272（最大变化 1.18e-2），说明 estimator 在数字上不是严格不受方向影响的；但三个 cohort 的 selected features 都完全相同：是。
- CD9 中 vote 数改变的 feature 都没有跨过 selection 的 threshold：Dendritic cells: votes 7->6, median 0.0487->0.0463, selected False->False；prolif. EpdSC: votes 2->3, median 0.0218->0.0218, selected False->False；upper HF: votes 5->6, median 0.0320->0.0289, selected False->False；Granulocytes: votes 7->8, median 0.0577->0.0573, selected False->False。
- 这个结果取决于具体数据：三个 cohort 中都有 selected feature 的 vote 恰好等于 threshold（见上表），只要其中一个 VALID flag 改变就会被去掉；在别的数据上，去掉 reference flip 可能改变 selection。

### 跨 version 的读取检查（`verification/v30a_make_v01_result.py`、`v30b_load_v01_with_v02.py`）

未修改的 0.1.0 package 在 synthetic fixture 上（test budget，CPU）写出一个结果；0.2 的 `load_run` 原样读取全部 array：是，发出 `LegacyOrientationWarning`：是，用保存的 weights 重算 depth 与原值相同：是，读取不写任何文件：是；在该 work directory 中做 0.2 fit 会以 `CacheMismatchError` 报错：是。0.1 的 `final_input.npz` 以 provenance 方式读取，并在新的 work directory 中完成了 2 个 fit 的 training，结果中没有 reference field：是。

### Tests

- 修改之前（package 与 original_package 逐位相同）：48 个 test，全部通过（42.9 s，`logs/tests_baseline_before_changes.log`）。
- 修改之后：57 个 test，全部通过（51.2 s，`logs/tests_after_changes.log`）。新增的 `tests/test_reference_free.py` 检查：signed per-unit affine reparameterisation；与 independent closed form（显式 projector + eigenvector）及 loss 的对照；orthogonal start point 的反例（0.1 iteration 的结果取决于预 flip，0.2 与之无关）；tie、constant unit、zero signal、重根 / 近重根、非有限值、flat unit；sign 约定与 tie；`d`、`alpha`、`beta`、`a`、`b` 的一致；API、输入、输出中没有 reference；读取 0.1 结果不变、跨 version 的缓存会报错；一个轻量的 end-to-end upstream。所有 test 都只用 synthetic data 与 test budget。
- 发布前修正（repair 1）之后：直接对应的 `tests/test_reference_free.py` 共 11 个 test，全部通过（7.8 s）；完整 test suite 共 59 个 test，全部通过（50.7 s）。上面两行是修正前的记录，保留不变。

### 限制

- 证明只针对固定的 feature matrix 与固定的 rough axis：它说明 alignment 的最优解不需要 reference cell type，但不保证 nonlinear final network 的 training 与 start point 或 anchor 方向无关。
- 全局方向是约定，不是生物学方向；它可能与 0.1 的方向相反（上表）。当两个 loading 的绝对值几乎相等而 sign 相反时，约定在很小的扰动下可能改变方向；margin 记录在 `upstream.json`。
- MI selection 在数字上可能因去掉 flip 而改变；上述三个 cohort 中没有改变，但 margin 很小。
- 0.2 的 final network 没有在 benchmark cohort 上重新做 training，所以没有对 final axis 或任何 benchmark metric 的结论；0.2 也不承诺与 0.1 或 benchmark bitwise 相同。
- near-repeated 的 threshold（λ2/λ1 ≥ 0.9）只是一个提示性的约定，不是 test；relative gap < 1e-6 时报错。flat unit 的 threshold（spread ratio ≤ 1e-6）同样是数字上的约定，只给出 warning。
- 历史 benchmark 与 0.1 的结果确实使用了 reference cell type；旧 tutorial 数据与旧 wheel 没有重建。历史中文文档（`REPRODUCTION_zh.md` 正文、`MIGRATION_zh.md` 中未改的行）保持原样，没有按新的 term lint 重写。

## 0.1.0（2026-10-05 / 06）

SkinDepth S1 的可 install 的 package，包含 reference cell type 定向的 ALS anchor 与最终 orientation；对 2026-10-05 benchmark 的 bitwise 复现见 `REPRODUCTION_zh.md`。
