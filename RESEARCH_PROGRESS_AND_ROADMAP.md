# 研究当前状态与待办追踪（Current Status & Action Tracker）

> **重要说明**：为避免多份文档数字与表述冲突，本文档仅保留**当前状态与待办事项**。所有锁定实验结果、统计口径与图表说明均以单一事实来源（Single Source of Truth）为准：
> - **唯一结果汇总**：[CURRENT_RESULTS_SUMMARY.md](./CURRENT_RESULTS_SUMMARY.md)
> - **版本控制分析方案**：[ANALYSIS_PLAN.md](./ANALYSIS_PLAN.md)（v1.3，含偏离日志 D1–D7）
> - **STARD 2015 (+ TRIPOD+AI) 方法初稿**：[MANUSCRIPT_STARD_METHODS_DRAFT.md](./MANUSCRIPT_STARD_METHODS_DRAFT.md)
> - **自动校验核心数字**：[manuscript_verified_numbers.json](./outputs/tables/manuscript_verified_numbers.json)

---

## 1. 当前项目定位

- **修订后题目**：*Detectors tuned on simulated compensation transfer poorly to spontaneous compensation after stroke: a leakage-controlled, multi-cohort evaluation*
- **目标期刊**：*Journal of NeuroEngineering and Rehabilitation (JNER)*、*IEEE JBHI*、*Sensors* 或 *Frontiers in Neurology*
- **报告规范**：STARD 2015（诊断准确性评估框架）+ TRIPOD+AI（监督对比模型相关条目）
- **版本控制锁定记录**：
  - `721707c`：IRDS 外部验证前锁定 TRSP 指标定义与健康人阈值
  - `c010045`：NTU 外部验证前锁定无阈值已知组对比方案

---

## 2. 已完成里程碑

- [x] **TRSP 主评估与次要分析**（9 例脑卒中患者零样本迁移、患者内部 9 折 LOSO 与随机帧泄露审计）
- [x] **外部验证 1（IRDS 15 例患者）**：严格受试者级推断 + Holm–Bonferroni 校正（内部重训练与泄露审计置于补充材料）
- [x] **外部验证 2（NTU `02Kinect+IMU`，14 例卒中 vs 12 例健康 `pureNormal`）**：预指定 3 项无阈值主指标 + Holm–Bonferroni 校正
- [x] **事后机制与敏感性分析**：幅度差值分布、按指标区分的伪影剔除（含非循环仅跳变对照）、标签边界偏移与 ±0.5 s 容差、无肩胛中线代理指标分析
- [x] **科研诚信清理**：彻底清除全部合成数据代码与旧图，确认 100% 真实临床数据输出
- [x] **事后双盲临床复核（已完成）**：由**两位真实、未参与前期分析且未看过研究结果的独立康复治疗师**独立完成 24 段三视图火柴人盲评（$\kappa = 0.510/0.531$，已含伪影分层）
- [x] **全套投稿级图表**：图 1–5 与补充图 S1（见 `outputs/figures/`）
- [x] **完整英文 SCI 初稿**：[MANUSCRIPT_FULL_DRAFT.md](./MANUSCRIPT_FULL_DRAFT.md)（Structured Abstract + Introduction + Methods + Results + Discussion + Declarations + References）

---

## 3. 投稿前待办事项

- [ ] **GitHub 公开 + Zenodo 存档获取 DOI + OSF 上传 `ANALYSIS_PLAN.md`**（使锁定版本时间戳可由第三方核验）
- [ ] **补充两位独立治疗师的临床资质与工作年限**（填入 `MANUSCRIPT_FULL_DRAFT.md` 第 2.8 节 `[X and Y years]` 占位符）
- [x] **伦理声明已定稿**：仅涉及三项公开去标识化数据的二次分析，按 *JNER* / BMC 规范采用 `Not applicable` 标准表述（含原始数据集伦理说明及 NTU `IRB-2018-03-036`）
- [ ] **REHAB-120（暂缓）**：待确认受试者配对表与数据许可后再评估是否另作独立研究，不并入本篇论文
