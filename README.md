# TFM RSI NLP Project

三人合作的 NLP 课程作业。项目计划参考 TabFM-Auto 的思路，让 LLM 提出表格预测 pipeline 的修改，并探索通过 RSI 迭代改进 TFM 的预测效果。目前只准备数据，尚未实现优化程序或运行模型实验。

这是独立的课程项目，与已有 TFM-Harness 研究项目分开维护。

## 获取完整数据

**以下两套数据的实际文件和官方划分均保存在本仓库中，使用普通 Git 管理。没有 Git LFS 指针，也不需要另外下载 OpenML 缓存、模型权重或原始数据包。**

```powershell
git clone https://github.com/songzipines/tfm-rsi-NLP-project.git
cd tfm-rsi-NLP-project
python scripts/verify_data.py
```

也可以在 GitHub 页面选择 **Code → Download ZIP**，解压后进入项目目录，执行同一个校验命令。仓库公开发布后可使用 [ZIP 下载链接](https://github.com/songzipines/tfm-rsi-NLP-project/archive/refs/heads/main.zip)。压缩下载大小与解压大小不同；两套数据连同清单约 786 MiB。

`verify_data.py` 只使用 Python 标准库，无需先安装依赖。它逐文件核对大小和 SHA-256，并检查两套集合的完整目录及任务数量。成功时显示 `PASS`。

Windows 下使用 Git 克隆前，可以运行 `git config --global core.longpaths true`。TALENT 有少数很长的任务名称，建议把项目放在较短的路径，例如 `D:\course\tfm-rsi-NLP-project`；下载 ZIP 后也应解压到较短路径。

## 包含哪些数据

| 集合 | 数据集 / 任务数量 | 二分类 | 多分类 | 回归 | 已有划分 |
|---|---:|---:|---:|---:|---|
| TabArena v0.1 | 51 | 30 | 8 | 13 | 全部官方 train/test 索引，共 1,530 对 |
| TALENT `dataset-250115` | 300 | 120 | 80 | 100 | 固定 train/val/test 数组 |

合计 351 条集合成员记录，**不是经过跨 benchmark 去重后的独立数据源数量**。部分条目同源；将来划分用于 RSI 开发和最终评测的数据集时，还需要核对来源。现有样本划分保持原样，本轮不决定课程实验的跨数据集分组。

没有包含 TALENT 旧版、TabZilla、OpenML SDK 缓存或重复的 ZIP 数据包。

## 目录

| 路径 | 内容 |
|---|---|
| `datasets/TabArena/tasks/<task_id>/` | `X.parquet`、`y.parquet`、`splits.npz`、`metadata.json` |
| `datasets/TabArena/selection.json` | 固定的 TabArena v0.1 任务清单 |
| `datasets/TabArena/manifest.json`、`dataset_index.json` | 数据来源、许可记录、版本、哈希、任务索引 |
| `datasets/TALENT/dataset-250115/data/<name>/` | 数值特征 `N_*.npy`、类别特征 `C_*.npy`、标签 `y_*.npy`、`info.json`；某类特征不存在时无对应文件 |
| `datasets/TALENT/dataset-250115_manifest.json` | 保留的上游文件与数组信息、源数据包哈希 |
| `datasets/catalog.csv` | 本仓库选定的 351 个条目的名称、任务类型、规模、来源与路径 |
| `datasets/checksums.json` | 本仓库所有数据文件的大小与 SHA-256 |
| `scripts/verify_data.py` | 下载后的完整性校验 |
| `scripts/read_example.py` | 分别读取两套集合的最小示例；不训练模型 |
| `SOURCES.md` | 数据来源、版本与归属说明 |

## 读取数据

先安装读取数组和 Parquet 文件所需的三个依赖：

```powershell
python -m pip install -r requirements.txt
python scripts/read_example.py --benchmark tabarena --task 363612
python scripts/read_example.py --benchmark talent --dataset cpu_act
python scripts/read_example.py --benchmark talent --dataset credit-g
```

脚本默认先核对将要读取文件的 SHA-256，然后输出任务信息和各部分的形状。可以直接打开脚本，把相应的加载函数用于后续实验；路径由脚本位置确定。

### TabArena

`X.parquet` 是特征表，`y.parquet` 的 `target` 列是标签。`splits.npz` 中的键形如 `r0_f0_s0_train`、`r0_f0_s0_test`，其中 r/f/s 分别表示 repeat/fold/sample。索引从 0 开始，是行位置，必须使用 `iloc` 选择样本。

本仓库保留全部官方划分。示例读取第 0 次重复、第 0 折；正式作业使用哪些重复和折数，后续再确定。若优化 pipeline 需要验证集，应在官方训练部分内划出，最终测试部分只用于最终评分。

### TALENT 日期版

`N_train.npy` / `N_val.npy` / `N_test.npy` 为数值特征；`C_*` 为类别特征；`y_*` 为标签。任务类型以当前目录的 `info.json` 为准。

部分官方类别和标签数组是 object dtype，需要 `allow_pickle=True`。读取示例先核对仓库记录的哈希，再加载这些已知数据；不要用该方式直接加载未知来源的 NPY 文件。少数标签形状为 `(n, 1)`，示例会显式压成一维。

## 当前边界

目前只有数据准备和读取入口。LLM 优化器、TFM 接入、RSI 更新规则、实验预算、组员分工与最终评测名单尚未实现或确定。后续 pipeline 的选择和修改应使用训练 / 验证结果，保留测试集用于最终评测。
