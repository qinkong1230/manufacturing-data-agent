# 智能制造产线质量管控与异常处置标准（SOP-QC-2026）

## 1. 核心质量红线指标（Batch-Level Thresholds）

本标准适用于智能制造产线生产批次数据分析与异常预警分级，字段与产线 MES 导出数据表保持一致：

### 1.1 不良率（DefectRate）分级标准
- **优秀（A 级）**：`DefectRate < 1.5%`（数值 `< 1.5`），正常放行。
- **预警（B 级）**：`1.5 <= DefectRate < 3.0`，质量工程师（QE）需在 24 小时内抽检复核首末件工艺参数。
- **红线异常（C 级 / 严重）**：`DefectRate >= 3.0`，立即触发**红色质量预警**，要求班组长停线核查工装夹具、原材料批次及增材制造工艺时间（`AdditiveProcessTime`），并执行 100% 全检。

### 1.2 综合质量评分（QualityScore）标准
- **达标线**：`QualityScore >= 80`。
- **关注区间**：`70 <= QualityScore < 80`，需纳入周度持续改善（Kaizen）清单。
- **不合格红线**：`QualityScore < 70`，该批次禁止直接入成品库，必须转入 MRB（物料审查委员会）评审返工或报废。

### 1.3 成品缺陷状态（DefectStatus）管控要求
- `DefectStatus = 1` 表示存在缺陷批次，`DefectStatus = 0` 表示无缺陷合格批次。
- 若整体样本中 `DefectStatus = 1` 占比超过 **30%**，说明产线存在系统性工艺漂移或检验基准过严，须由工艺工程部牵头开展 **8D 根因分析**；同时在构建预测模型时需重点处理类别不平衡问题。

---

## 2. 供应链与设备运行红线标准

### 2.1 供应商来料质量（SupplierQuality）与交付延迟（DeliveryDelay）
- **合格供应商准入门槛**：`SupplierQuality >= 85`。若 `SupplierQuality < 85`，SQE 需发函要求供应商提交纠偏报告（SCAR）；若同时伴随 `DeliveryDelay >= 4` 天，须冻结新订单并启动备用供应商切换。
- **缺货率（StockoutRate）预警**：当 `StockoutRate > 0.06`（即 6%）时，PMC 计划部须上调安全库存水位并检查库存周转率（`InventoryTurnover`）是否过低（`< 4.0` 为呆滞风险）。

### 2.2 设备停机率（DowntimePercentage）与维护时长（MaintenanceHours）
- **停机率红线**：`DowntimePercentage >= 3.5`（即 3.5% 以上）判定为**设备稳定性异常**，设备工程部须检查预防性维护（PM）计划是否落地。
- **高频维保异常**：若单批次 `MaintenanceHours >= 15` 小时且仍出现高不良率（`DefectRate >= 3.0`），优先判定为**设备老化或关键备件精度不足**，建议安排大修而非反复临时抢修。

---

## 3. 安全、能效与成本管控规则

### 3.1 安全生产红线（SafetyIncidents）
- **零容忍红线**：安全事故数 `SafetyIncidents >= 5` 的高风险工况批次，须由 EHS 部门立即开展现场安全隐患排查与员工操作规程（SOP）复训。

### 3.2 成本与能效优化（ProductionCost / EnergyEfficiency）
- **高成本低质风险**：当 `ProductionCost > 15000` 且 `QualityScore < 75` 时，列为“高成本低质重点改善项”，优先核查增材材料成本（`AdditiveMaterialCost > 350`）与返工浪费。
- **能效偏低预警**：`EnergyEfficiency < 0.20` 且 `EnergyConsumption > 3500` 时，建议排查空载待机耗能与温控系统效率。

---

## 4. 整改优先级矩阵（SOP 响应顺序）

当数据分析同时发现多个异常维度时，严格按以下优先级输出整改建议：
1. **P0（最高优先级 — 立即停线/排查）**：安全红线（`SafetyIncidents >= 5`）或不良率红线（`DefectRate >= 3.0`）叠加高停机率（`DowntimePercentage >= 3.5`）。
2. **P1（24 小时内整改）**：综合质量分 `< 70`、供应商质量 `< 85` 或单批维保 `>= 15` 小时。
3. **P2（周度降本增效优化）**：高成本低能效工况（`ProductionCost > 15000` / `EnergyEfficiency < 0.20`）及库存缺货风险（`StockoutRate > 0.06`）。
