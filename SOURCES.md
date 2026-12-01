# 数据来源与版本

本仓库为课程合作保留两套公开 benchmark 的本地表示、官方划分及来源记录。打包日期：2026-12-01。原始准备与验收记录日期：2026-11-27。

## TabArena v0.1

- 项目：https://github.com/autogluon/tabarena
- 固定任务集合：OpenML suite 457，`tabarena-v0.1`。
- 任务清单来源：https://www.openml.org/api/v1/json/study/tabarena-v0.1
- 51 个任务 / 51 个 dataset ID，38 个分类任务、13 个回归任务。
- 本地保存从官方 OpenML 任务取得的完整特征、标签和 train/test 行索引。`X.parquet` / `y.parquet` / `splits.npz` 是本地统一表示，不是原始 ARFF 文件。
- `datasets/TabArena/manifest.json` 及逐任务 `metadata.json` 保留数据 ID、版本、目标、来源、许可记录和哈希；各任务的来源和许可应以对应记录及上游数据页面为准。

## TALENT 日期版

- 项目：https://github.com/LAMDA-Tabular/TALENT
- 官方数据目录：https://huggingface.co/datasets/LAMDA-Tabular/TALENT/tree/main
- 本地版本名：`dataset-250115`。按已保留的 2026-11-27 核验记录，本地源 ZIP 与当时官方 `dataset-latest.zip` 哈希相同；后续 latest 可能变化，因此不把 latest 当作固定版本号。
- 源 ZIP SHA-256：`4c8481107153593eb98ef5bb677b00dedfa04cd4c31441babf696a8d100f207c`。
- 源 ZIP 字节数：215,992,162。本仓库只保存解压数据和必要元数据，不重复提交 ZIP。
- 300 个任务，120 二分类、80 多分类、100 回归；原有 train/val/test 数组及 `info.json` 保持原样。
- 每个任务的 `info.json` 保留其来源链接、描述和引用信息。`dataset-250115_manifest.json` 保留原验收的数组形状、dtype、大小及哈希。

## 归属与引用

数据集归原作者所有；本仓库不为这些第三方数据重新授予统一许可。使用具体数据集和 benchmark 时，应保留各自的来源和引用信息，并遵循上游许可。项目新增说明和读取脚本不改变第三方数据的许可。

## 数据重叠

两个 benchmark 的条目数不等于独立来源数。`datasets/catalog.csv` 保留已有来源字段，方便课程团队后续核对同源条目。本次仅筛选并复制数据，没有重新执行跨格式逐样本去重，也没有划定用于 RSI 开发与最终评测的任务组。
