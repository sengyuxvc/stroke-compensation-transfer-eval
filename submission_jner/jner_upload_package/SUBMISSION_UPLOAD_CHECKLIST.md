# JNER（BMC / Springer Nature）投稿上传清单（聚焦重构版 · 含 D9 患者校准研究）

**投稿系统**：[Journal of NeuroEngineering and Rehabilitation (SNAPP / Editorial Manager)](https://jneuroengrehab.biomedcentral.com/)  
**论文类型**：Research Article（研究论著）  
**最终标题**：*Brief patient-level threshold calibration did not rescue skeleton-based compensation detection after stroke: healthy-simulation transfer, single-clip calibration, and alarm burden*  
**投稿包目录**：`/Volumes/MacData/anti/rehab_assessment/submission_jner/jner_upload_package/`

---

## 一、文件上传对应表（按 JNER 投稿系统栏位逐一上传）

| 投稿系统栏位（File Type） | 本地文件 | 说明 |
| :--- | :--- | :--- |
| **Cover Letter** | `00_Cover_Letter_JNER.docx` | 致主编投稿信（更新至新标题，重点呈现 D9 患者个体化校准与跨患者阈值评估结论、IRDS 混合人群说明、未一稿多投、全员同意、利益冲突与通讯作者信息） |
| **Manuscript（Main Text）** | `01_Main_Manuscript_JNER.docx` | **主稿（已开启连续行号、不含内嵌图）**：标题页（含三位作者邮箱及 ORCID）+ 342词结构化摘要 + 8关键词 + 无编号标准章节（Background / Methods / Results / Discussion / Conclusions / Abbreviations / Declarations / Additional files / Figure legends / References）+ 5张可编辑三线表（Table 1, 2, 3A, 3B, 4）+ 6个原生 OMML 公式 + 34篇官方 `biomed-central.csl` 方括号参考文献（`[1]`, `[2,3]`） |
| **Figure 1** | `figures/Figure1.png` | 独立高分辨主图（4500×2580 px，RGB，300 dpi，775 KB）— STARD 2015 三队列数据筛选与患者校准分流流程图 |
| **Figure 2** | `figures/Figure2.png` | 独立高分辨主图（4500×1740 px，RGB，300 dpi，372 KB）— TRSP 健康模拟零样本迁移 ROC-AUC 与临床误报工作空间 |
| **Figure 3** | `figures/Figure3.png` | 独立高分辨主图（4350×1590 px，RGB，300 dpi，292 KB）— 健康模拟 vs 卒中自发代偿幅值分布与基线重叠（含 P08 伪影标注） |
| **Figure 4** | `figures/Figure4.png` | 独立高分辨主图（3932×1296 px，RGB，300 dpi，303 KB）— **【核心新增】** D9 患者个体化与跨患者阈值校准临床工作空间（含 C0 与 C1-free(Q95) 95% CI 及 Q99→Q95→Q90 扫描曲线） |
| **Figure 5** | `figures/Figure5.png` | 独立高分辨主图（3445×2003 px，RGB，300 dpi，359 KB）— **【核心新增】** 患者校准时长剂量–效应曲线（3 s 至 Full 5.6–23.8 s；含 4 例 ≥15 s 子集及匹配子集 C0 参照线） |
| **Additional file 1** | `02_Additional_file_1_Supplementary_Material.docx` | 补充材料合集：**4 张内嵌 300 dpi RGB 补充图**（Figure S1: P03/P04 时间序列；Figure S2: 阈值扫描权衡曲线；Figure S3: NTU 已知组别验证；Figure S4: P08 伪影诊断）+ **5 张补充表**（Table S1: ML/DL 超参数；Table S2: 事后机制敏感性与盲法审查；Table S3: IRDS 混合人群内 CV 与泄漏审计；Table S4A: D9 全部策略敏感性与冻结 ST-GCN Only；Table S4B: LnFwr CAL vs EVAL 分位数审计）+ **Supplementary Note S1**（Git 锁版与执行时间线逐字审计证据：`721707c`, `c010045`, `8e330cd`, `77abcf1`） |
| **Additional file 2** | `03_Additional_file_2_STARD_2015_Checklist.docx` | STARD 2015 诊断准确性报告规范 30 条完整核对清单（已同步至重构版主稿章节、图表及 D9 锁版信息） |
| **Additional file 3** | `04_Additional_file_3_TRIPOD_AI_Checklist.docx` | TRIPOD+AI（2024）27 条完整核对清单（已同步至重构版主稿及第 15 条患者阈值再校准条目） |

---

## 二、点击 Submit 前的最后 4 步核验

1. **在 Microsoft Word 中抽检主稿宽表与行号**：打开 `01_Main_Manuscript_JNER.docx`，确认左侧连续行号正常显示，重点检查 **Table 2**（10 列）、**Table 3A**（7 列）及 **Table 3B**（9 列）均完整落在页边距内未裁切或异常折行。
2. **推送最新 D9 代码并发布 Zenodo 新版本（v1.1.0）**：在点击投稿前，将本地包含 `ANALYSIS_PLAN.md` v1.5（commit `8e330cd`）和 `scripts/run_d9_patient_calibration.py`（commit `77abcf1`）的 `main` 分支推送至 GitHub（`https://github.com/sengyuxvc/stroke-compensation-transfer-eval`），并在 Zenodo（`https://zenodo.org/records/24644341`）点击 **New version** 上传同步后的压缩包并发布（Zenodo Concept DOI 会自动指向最新版本，原记录 `10.5281/zenodo.24644341` 亦持续可访问）。
3. **确认 GitHub 仓库为 Public 可访问**：无痕窗口打开 `https://github.com/sengyuxvc/stroke-compensation-transfer-eval`，确认审稿人可直接查验 `ANALYSIS_PLAN.md`、`scripts/run_d9_patient_calibration.py` 及 Git 历史提交。
4. **三位作者最终签核**：刘灿（`13281125075@163.com`, ORCID `0009-0001-1886-1824`）、曹金奎（`18408254540@163.com`）、盛瑜（`shengyuxv@126.com`, ORCID `0009-0003-1624-3760`）确认最终中英文稿件与投稿包一致。
