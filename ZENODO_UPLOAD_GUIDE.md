# Zenodo 上传打包指南（可直接复制粘贴表单字段）

> **重要合规提醒**：打包产物**不包含**三项第三方原始数据集（`data/raw/`），以避免触发第三方数据再分发许可限制；仅包含本研究全部原创分析代码、锁定参数、结果表、投稿图与版本控制分析方案（`ANALYSIS_PLAN.md`）。

---

## 一、待上传文件（已为您自动打包生成，严格不含文稿草稿与第三方原始数据）

- **干净发布压缩包**：`/Volumes/MacData/anti/rehab_assessment_zenodo_v1.0.0.zip`
  - **包含**：完整 `src/`、`scripts/`、`configs/`、`outputs/tables/`、`outputs/figures/`（按正文统一命名 `Figure1`–`Figure6` + `FigureS1`）、`outputs/clinical_audit/`（含 `CLINICAL_RATER_MANUAL.md`、24 段盲评动图、答案键及已去标识化的原始网页评分导出表 `blinded_rating_sheet.csv`）、`ANALYSIS_PLAN.md`（v1.4）、`README.md` 及 `LICENSE`（MIT）
  - **已明确排除**：`data/raw/`（第三方原始数据）、`MANUSCRIPT_FULL_DRAFT.md`、`CURRENT_RESULTS_SUMMARY.md`、`RESEARCH_PROGRESS_AND_ROADMAP.md`、`ZENODO_UPLOAD_GUIDE.md`、`__pycache__/`、`.DS_Store`
  - **评分文件说明**：`outputs/clinical_audit/blinded_rating_sheet.csv` 即为 `scripts/blinded_audit_webapp.py` 直接导出的去标识化原始评分记录（仅含 `Rater1` / `Rater2` 编号，不含个人姓名/手机号，两位评委在本地电脑上分时段在隔离界面独立完成评分，完成时间记录于 Git 提交 `84bdce8`），**已自动打包在压缩包内，无需额外手动补入文件**。

> ⚠️ **先预留 DOI，暂勿点 Publish！**  
> 在 Zenodo 新建草稿点击 **"Get a DOI now!"（Reserve DOI）** 即可先拿到正式 DOI 写入论文；待三位作者全部通读终稿并确认同意后再点击 **Publish**（Zenodo 发布后文件与 DOI 均不可再修改，Publication date 请届时改为实际发布当天日期）。

---

## 二、Zenodo 网页表单直接复制粘贴字段

1. **Upload type（上传类型）**：`Software`（如同时附带结果表/方案，也可先用 GitHub Release 自动同步到 Zenodo，更方便保留完整 Git 提交时间戳 `721707c` / `c010045`！）
2. **Title（标题）**：
   > Code, Locked Analysis Plan, and Evaluation Artifacts for: Detectors tuned on simulated compensation transfer poorly to spontaneous compensation after stroke: a leakage-controlled, multi-cohort evaluation
3. **Creators（作者列表，按顺序逐条添加）**：
   - **Creator 1**：
     - Family name: `Liu` | Given name: `Can`
     - ORCID: `0009-0001-1886-1824`
     - Affiliation: `Department of Rehabilitation, The Central Hospital of Wuhan, Tongji Medical College, Huazhong University of Science and Technology, Wuhan, China`
   - **Creator 2**：
     - Family name: `Cao` | Given name: `Jinkui`
     - Affiliation: `Xiangyang Hospital of Traditional Chinese Medicine, Xiangyang, China`
   - **Creator 3（Corresponding Author）**：
     - Family name: `Sheng` | Given name: `Yu`
     - ORCID: `0009-0003-1624-3760`
     - Affiliation: `School of Basic Medical Sciences, Chengdu University of Traditional Chinese Medicine, Chengdu, China; Department of Dermatology and Cosmetology, Chongqing Traditional Chinese Medicine Hospital (The First Affiliated Hospital of Chongqing University of Chinese Medicine), Chongqing, China`
4. **Version（版本号）**：`v1.0.0`
5. **Publication date**：`2026-11-29`
6. **Resource type**：`Software`
7. **License（协议）**：`MIT License`
7. **Keywords（关键词）**：
   `stroke rehabilitation`, `compensatory movement detection`, `skeleton tracking`, `Kinect v2`, `data leakage`, `STARD 2015`, `TRIPOD+AI`, `external validation`
8. **Description（简介，直接粘贴）**：
   > Analysis code, version-controlled statistical and biomechanical analysis plan (`ANALYSIS_PLAN.md`), locked TRSP thresholds (`locked_trsp_params.json`), runtime-verified numbers (`manuscript_verified_numbers.json`), publication figures (STARD flow diagram + Figures 2–6 + Supplementary Figure S1), and isolated local blinded clinical audit tools supporting the multi-cohort evaluation study across TRSP (Dolatabadi et al. 2017; Zhi et al. 2018), IntelliRehabDS (Zenodo 10.5281/zenodo.4610859), and NTU Repetitive Motion Capture (Zenodo 10.5281/zenodo.6075092). Raw third-party datasets are not redistributed; download links and reproduction commands are provided in `README.md`. Zero synthetic data are generated or used.
9. **Related identifiers（关联外部数据集 DOI，强烈建议填写）**：
   - `10.1145/3154862.3154925` — Relation: `References` (TRSP dataset paper)
   - `10.1109/JTEHM.2017.2780836` — Relation: `References` (Zhi et al. 2018 baseline)
   - `10.5281/zenodo.4610859` — Relation: `Is supplemented by` / `References` (IRDS dataset)
   - `10.5281/zenodo.6075092` — Relation: `Is supplemented by` / `References` (NTU dataset)

---

## 三、推荐最佳发布顺序（保留 Git 时间戳，审稿人最认可）

1. **先建 GitHub 公开仓库**，把 `/Volumes/MacData/anti/rehab_assessment`（不含 `data/`）连同完整 Git 提交历史（`721707c` → `c010045` → 最新提交）推送上去：
   ```bash
   cd /Volumes/MacData/anti/rehab_assessment
   git remote add origin https://github.com/<你的用户名>/stroke-compensation-transfer-eval.git
   git push -u origin main
   ```
2. **登录 Zenodo（用 GitHub 账号授权）** → 右上角 `GitHub` → 打开该仓库开关 → 在 GitHub 创建 `v1.0.0` Release，Zenodo 会自动生成永久 DOI（如 `10.5281/zenodo.xxxxxxx`）；**或者**直接把 `/Volumes/MacData/anti/rehab_assessment_zenodo_v1.0.0.zip` 拖入 `https://zenodo.org/uploads/new` 手动发布拿 DOI。
3. 拿到 Zenodo DOI 后告诉我，我立刻帮您把正式 DOI 填进 `MANUSCRIPT_FULL_DRAFT.md` 第 5 节 *Data and Code Availability*！
