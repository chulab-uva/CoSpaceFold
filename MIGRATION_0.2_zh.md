# cospacefold 0.1 → 0.2：去除 reference cell type 的迁移说明

> 公开的 repository 不包含 version 0.1 的历史材料（`REPRODUCTION_zh.md`、`examples/legacy_v0_1/`、旧 tutorial 与 wheel）；下文提到它们，只是作为记录。

本文可以单独阅读。0.2.0 的 algorithm version 是 `cospacefold-S1-reference-free-2026-10-17`，0.1.0 的是 `cospacefold-S1-2026-10-05`。

## 1. 一句话

0.2 不再需要、也不再接受 reference cell type。每个 unit 的 rough axis 不再按某个 cell type fraction 预先 flip；anchor 由精确的 spectral solution 求出，每个 unit 的 slope 可以为负；最终的 axis 只朝向本次 run 自己的 anchor。cell type fraction 仍然是 model 的 feature，这一点没有变。全局方向是数学约定，不是解剖学方向。

## 2. API 的变化

| 0.1.0 | 0.2.0 |
|---|---|
| `CoSpaceFold(data, workdir, ref_celltype="Suprabasal", ref_high=False)`，不写时默认 `"Suprabasal"` | `CoSpaceFold(data, workdir)`；传入 `ref_celltype` 或 `ref_high` 会抛出 `TypeError`，并说明它们已被移除 |
| `als_iters=400` | 已移除（alignment 不再有 iteration）；传入会抛出 `TypeError` |
| `FinalInput(..., orient_ref=..., ref_celltype=..., ref_high=...)` | 这三个 field 已移除。旧文件中的这三个 key 由 `FinalInput.from_npz` 读入 `legacy_orientation`，只作 provenance，并发出 `LegacyOrientationWarning`；它们不进入 training fingerprint，任何计算都不使用它们 |
| `FinalInput.from_npz(path, ref_celltype=..., ref_high=...)` | `FinalInput.from_npz(path)`；旧的 keyword 会抛出 `TypeError` |
| `align.als_align` | 新的默认是 `align.spectral_align`。旧 function 原样保留为 `align.legacy_als_align`，只用于检查 0.1 的结果；调用 `align.als_align` 会抛出说明性的 error |
| `orient.orient(v, ref, ref_high)`、`select.orient_rank` | `orient.orient_to_anchor(v, anchor)`、`select.rank_axis`（不 flip） |
| `run.info["ref_celltype"]` | 新的结果没有这个 key；读取 0.1 的结果时保留原值，同时 `run.info["legacy_result"]` 为 True |

## 3. algorithm 的变化（按 pipeline 的先后）

1. **rough axis**：不变（network 结构、10000 updates、seed 0–2、criterion 都不变）。rough axis 的 sign 本来就是任意的，0.2 不再改正它。
2. **MI feature selection**：输入从「按 reference fraction 决定是否换成 `1 - rank` 的 rank」改为 rank 本身，即 `uni(z_raw)`。mutual information 在数学上不受方向影响，但 `mutual_info_regression` 会加入极小的 random noise 来打破 tie，所以 MI 的最后几位可能不同，个别 feature 的 vote 也可能改变。threshold（150 permutations、0.10、floor(0.95 n_units)）不变。三个 benchmark cohort 的实测结果见 `CHANGELOG_zh.md`。
3. **alignment（anchor）**：由 400 次 ALS iteration 改为精确解。model 本身相同：每个选中的 standardised feature 满足 `F_j = a_j + b_j d`，在 unit u 内 `d = alpha_u + beta_u z`，`beta_u` 不加约束。精确解的做法是：在每个 unit 内，把每个 feature 换成它对 `[1, z_u]` 的 least squares fitted values；然后在整个 cohort 上减去 mean；`d` 取这个 matrix 的 leading singular vector。这一步与任何 unit 的 `z` 的 sign 和 scale 都无关，也没有初始值，不需要构造 N × N 的 matrix。
4. **anchor 的全局方向**：0.1 用 reference cell type fraction 决定（skin 的 `Suprabasal` 在低端，small intestine 的 `top zone enterocyte` 在高端）。0.2 用约定：loading 绝对值最大的 feature，其 loading 为正；绝对值完全相等时取列号较小者。决定 sign 的 feature 与 margin 写在 `upstream/upstream.json`。
5. **final network**：network 结构、warm-up、budget、seed 和 selection rule 都不变；warm-up 的 target `zt` 换成新的 anchor。
6. **最终 axis 的方向**：0.1 按与 reference fraction 的 Spearman 决定是否 flip；0.2 按与本次 anchor `zt` 的 Spearman 决定（rho < 0 才 flip；rho = 0 或无法计算时不 flip，并标记为 undetermined）。

## 4. 0.1 的 1e-12 slope shrink 与 0.2 的精确 projection

0.1 在每个 unit 内这样计算 slope：`be = Σ(z − z̄)(t − t̄) / (vz + 1e-12)`，其中 `vz = Σ(z − z̄)²`。这等于把 slope 部分乘以 `q_u = vz / (vz + 1e-12)`，所以 0.1 的一次 iteration 是 `Q Y Yᵀ d`，其中 `Q = P_int + Σ_u q_u P_slope,u`，而 `Q` 不是 orthogonal projector。0.2 使用没有 shrink 的精确 OLS projection `P`。由于 per-unit standardise 之后 `vz ≈ n_u`（benchmark 中每个 unit 有一百多到五百多个 spot），`1 − q_u ≈ 1e-12 / n_u`，两种解只相差约 1e-14 的量级（实测见 `CHANGELOG_zh.md`）。0.1 中另一处 `std + 1e-8` 只是一个正的 scale，不改变方向。

此外，0.1 返回的 `alpha / beta` 来自最后一次 iteration 中全局 standardise 之前的值，与返回的 anchor 并不同步。0.2 返回的 `d` 精确等于 `alpha_u + beta_u z`，`a`、`b` 是这个 `d` 的 least squares loadings。

## 5. 为什么不再需要 reference cell type，以及它不保证什么

- 在固定的 feature matrix `F` 与固定的 rough axis `z` 下，alignment 的全部最优解不受任何 unit 的 `z` 是否 flip 的影响：flip 会被该 unit 的 signed slope 吸收。
- 0.1 的 ALS 实际上是 power iteration，有限次 iteration 的结果取决于 start point。当 start point 与最优方向几乎 orthogonal、并且 λ2/λ1 接近 1 时，400 次 iteration 可能停在次优解；这时 per-unit 的预先 flip 确实会改变结果（package 的 test 中有一个构造出来的反例）。0.2 的精确解没有这个问题。
- 全局方向不可识别：`d` 与 `-d` 同样好。0.2 的约定不识别 superficial / deep，也不识别 crypt / villus。
- leading singular value 重根或接近重根时，shared axis 不唯一或只被弱地确定：前者报错，后者发出 `AlignmentWarning` 并记录。
- 这些结论不是对 nonlinear final network training 的保证：同一个 seed 的 training 结果会随 anchor 的方向而变。
- 历史 benchmark 与 0.1 的结果确实使用了 reference cell type；不能说它们是 reference-free 得到的。

## 6. 实际数据上的全局方向

- 0.2 的方向可能与 0.1 相反（三个 benchmark cohort 的实测见 `CHANGELOG_zh.md`）。0.2 的 final network 以新的 anchor 作为 warm-up target；当 anchor 的方向与 0.1 相反时，同一个 seed 从相同的初始 weights 出发、目标却方向相反，nonlinear training 的结果一般不是 0.1 结果的简单 mirror，selected seed 也可能不同。
- 如果需要某个生物学方向，可以在 fit 之后使用 0.2.1 的 `run.orient_output`（第 8 节），它按指定的 reference 决定是否 reverse 整个输出；这不改变 fit 本身。

## 7. 缓存与旧结果

- 0.2 的 algorithm version 与 0.1 不同，所以 0.1 的 work directory（manifest）、upstream lock 与 fit record 都不会被 0.2 复用（抛出 `CacheMismatchError`，或 record 不能 verify），即使是 rough axis 这种数字没有变化的 stage 也一样；`accept_code_lineage` 也不能跨越 algorithm version。请为 0.2 使用新的 work directory。
- `load_run` 照原样读取 0.1 的结果（reference-oriented，不重新定向），`run.info["legacy_result"]` 为 True，并发出 `LegacyOrientationWarning`；`run.result["orient_ref"]` 保留 0.1 当时用于定向的 fraction。
- 0.2 不承诺 neural 结果与 0.1 bitwise 相同：0.2 的 final network 没有在 benchmark cohort 上重新做 training。

## 8. 0.2.0 → 0.2.1：可选的最终输出方向

- 新增 `run.orient_output(reference_celltype="Suprabasal", reference_high=False)`，或者 `run.orient_output(reference=<按 barcode 索引的 pandas Series>, reference_high=True)`。它只在 fit 结束之后作用于输出：返回一个 detached 的 `OrientedOutput`（`.isodepth`、`.depth_oriented`、`.depth_raw`、`.reference`、`.metadata`、`.to_csv(path)`），run 本身、保存的结果、fit record、warm-up anchor、所有 fingerprint 与 seed selection 都不变。
- 规则：用整个 cohort（所有 unit 的全部 spot）上的一个 Spearman correlation 判断默认 isodepth 与 reference 的方向；与 `reference_high` 要求的 sign 不一致时，整个 cohort 一起 reverse：`isodepth_out = 1 - isodepth_default`，`depth_oriented_out = -depth_oriented_default`；不做任何 per-unit 的变换。reference 为常数、axis 为常数、correlation 为 0（`|rho| ≤ 1e-12`）或无法计算时，方向为 undetermined：发出 `OrientationWarning`，不 reverse，也不编造 sign。
- `to_csv` 写的 JSON sidecar 是 strict JSON（没有 `NaN` / `Infinity`）：correlation 无法计算时（reference 或 axis 为常数），`rho_before` / `rho_after` 在 sidecar 中写成 `null`，在 `output.metadata` 中仍是 `nan`，`undetermined_reason` 写明原因；其他任何非有限的值都会让 `to_csv` 报错，CSV 与 sidecar 都不会写出。
- 这不是恢复 0.1 的 reference cell type 定向：alignment 与 training 仍然完全 reference-free；constructor 收到 `ref_celltype` / `ref_high` 时仍以 `TypeError` 报错，error 会指向 `orient_output`。
- 全局 reverse 不改变 fit、spot 之间的 pairwise distance 和 unit 之间的 W1；但与任何固定变量的 signed correlation 会变号，固定方向的 AUROC 会变成 1 − AUROC。报告数字时要写明它基于默认输出，还是基于哪个 reference 定向后的输出。
- version 为 0.2.1；algorithm version 不变（training 没有改变）。但 code identity 会随 version 改变：0.2.0 的 work directory 可以 `load_run`，也可以 `orient_output`；用 0.2.1 在其中继续 fit 会以 `CacheMismatchError` 报错。请使用新的 work directory，或者在确认 training 的数字没有变化之后用 `accept_code_lineage` 明确声明；这个检查没有放宽。

## 9. 历史文件的定位

- `REPRODUCTION_zh.md`：0.1.0 对 2026-10-05 benchmark 的历史复现报告，不适用于 0.2.0。
- `examples/legacy_v0_1/`：0.1 的复现 script，只能用 0.1.0 的 package 运行。
- 旧 tutorial（`tutorials/beginner/`、`tutorials/beginner_en/`、`tutorials/practical_en/` 以及对应的 zip bundle）是 0.1 的历史材料，原样保留，没有重建，也没有改写：它们安装其中附带的 0.1.0 wheel，在 constructor 中传入 `ref_celltype` / `ref_high`（0.2 会以 `TypeError` 拒绝），其中保存的输出是 0.1 reference-oriented procedure 的结果，不是当前 spectral alignment 的结果。
- 当前教程为 [`tutorials/small_intestine/`](tutorials/small_intestine/README.md)：真实小肠数据、保存好的 CoSpaceFold auto 拟合和完整图示。原模拟数据教程已移除，开发检查放在 `tests/manual/`。

## 10. 0.2.1 → 0.2.2：当前 tutorial 与安装说明（数值不变）

- 没有改变任何数值：alignment（`align.spectral_align`）、rough axis、MI selection、final network、seed selection、orientation 与 `run.orient_output` 的 code 都没有改，algorithm version 仍是 `cospacefold-S1-reference-free-2026-10-17`。training 相关 module 中唯一的改动是 `_util.py` 的 version 字符串。
- 新增 `tutorials/current/`、`tutorials/README.md`；README 的安装命令改为 0.2.2 的 wheel / sdist，并说明如何确认 import 的是哪个版本。
- entry point 的区别写得更明确：`SpatialData` 与 `PreparedFeatures` 会在本 package 中重新计算 rough axis、MI selection 与 spectral anchor，所以总是得到新的 reference-free anchor；`FinalInput` 从 anchor 之后开始，它的 `zt` 按原样使用。因此 `FinalInput` 不是旧 anchor 的升级途径：0.1 写出的 final-input 文件（或 benchmark 的 `S1_inputs.npz`）仍带着历史的 reference-oriented ALS anchor，在它上面 fit 得到的是 given-anchor 的结果，不是 0.2 spectral alignment 的结果。需要当前的 anchor 时，请从 `PreparedFeatures` 或 `SpatialData` 重新开始，并使用新的 work directory。
- package version 是 code identity 的一部分，所以与 0.2.0 → 0.2.1 相同：0.2.0 / 0.2.1 的结果可以 `load_run` 与 `orient_output`，但用 0.2.2 继续其 work directory 会以 `CacheMismatchError` 报错；请使用新的 work directory，或在确认数字不变后用 `accept_code_lineage` 明确声明。cache 与旧结果不会被自动接受，也不会被悄悄替换。

## 11. 0.2.2 → 0.2.3：作图与教程（数值不变）

- 新增 `run.plot_spatial(...)` / `cf.plotting.plot_spatial(...)`；run 的作图方法新增 `iso=`，可以直接画 `run.orient_output(...)` 的结果；新增 `cf.example.synthetic_data()`。原有的调用方式与结果不变。
- `CellTypeZ` 现在接受标准的 `slide|base` barcode（以前会被改成 `slide|base|base` 而无法匹配）；历史的 `A1Dec2024_...|base` 仍然可用。
- `import cospacefold` 不再在整个 session 中关闭 warning。
- README 的详细内容移到 `docs/REFERENCE.md`；用户教程与 developer reference notebook 分开（`tutorials/README.md`）。
- version 是 code identity 的一部分：0.2.2 的结果可以 `load_run`，继续其 work directory 需要新 work directory 或 `accept_code_lineage`。
