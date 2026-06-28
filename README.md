# NIPT timing optimization with FCM and TOPSIS

与 CPCI 会议论文《Optimization of the optimal time point for NIPT detection in pregnant women with male fetuses based on FCM fuzzy clustering and TOPSIS》对应的开源复现项目。

项目使用 FCM 对男胎孕妇 BMI 进行模糊分组，再使用 TOPSIS 在“Y 染色体浓度达标率、临床风险、检测成本”之间进行多目标选择。仓库同时保留原竞赛脚本与经审计修正的主脚本，因为论文、原脚本与当前实跑结果之间存在可解释的版本差异。

> 本项目仅用于科研复现与方法讨论，不构成医疗建议或临床决策工具。

## 项目结构

```text
.
├── src/
│   ├── nipt_fcm_topsis.py   # 可移植、修正后的主实现
│   └── legacy_q2.py         # 原竞赛 Q2 实现，供历史结果复核
├── data/README.md           # 数据格式与合规说明
├── docs/
│   ├── PAPER_MAPPING.md     # 论文、代码、结果的对应关系
│   └── RESULTS.md           # 论文值、legacy 值、修正值对照
└── results/                 # 聚合结果和代表性图，不含患者级数据
```

## 快速开始

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
python src/nipt_fcm_topsis.py --data data/附件.xlsx --clusters 2
```

输出写入当前工作目录的 `results/`。请从仓库根目录执行命令。

若要重放原竞赛脚本，可从仓库根目录运行 `python src/legacy_q2.py`。该脚本仅将硬编码本机路径替换为 `data/附件.xlsx`，其余历史行为保持不变，不建议用于新的分析。

## 关键结果

- 论文结论值：两个 BMI 组 `[20.7, 32.8]` 与 `[32.8, 46.9] kg/m²`，对应 25 周与 11 周，达标率均为 100%。
- 原脚本实跑值：1069 条有效记录，两个非空组，得到 11 周与 25 周；标签/中心映射和相关方向存在错误。
- 修正脚本实跑值：1069 条有效记录，低 BMI 组 662 例、高 BMI 组 407 例，两组均选择 11 周，达标率分别为 90.48% 与 100%。

详细解释见 [docs/RESULTS.md](docs/RESULTS.md)。这些数值是特定数据与实现下的复现结果，不能外推为临床建议。

## 数据

原始 Excel 涉及临床检测记录，且再分发许可未确认，因此未上传。运行者需合法获得 `附件.xlsx` 并放在 `data/` 下。仓库不会跟踪 `.xlsx` 文件或患者级导出。

## Citation

软件引用信息见 [CITATION.cff](CITATION.cff)。论文的会议名称、页码和 DOI 未出现在现有终稿中，确认后可补充。

## License

代码采用 [MIT License](LICENSE)。数据和论文正文不在该许可范围内。

## English summary

This repository reproduces the CPCI paper on BMI-aware NIPT timing using FCM and TOPSIS. It includes both the legacy competition implementation and an audited implementation that fixes the FCM membership ratio, applies the stated 85% compliance constraint, and treats risk and cost as cost criteria. Raw clinical data are intentionally excluded.
