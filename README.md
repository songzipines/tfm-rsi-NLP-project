# When Does Validation Feedback Help an LLM Improve Tabular Pipelines?

**CUHK-Shenzhen NLP · Fall 2026 · Track A · LLM agents and harness engineering**

[组员入口与分工](docs/course/README.md) · [实验结果和案例](docs/course/evidence.md) · [Report 与 Poster](docs/course/writing.md) · [四分钟讲解与问答](docs/course/pitch.md)

We study how an LLM uses executable feedback to revise preprocessing and feature engineering for a frozen TabICLv2 predictor. Our two feedback branches diagnose high-error groups or measure what happens when an operation is removed. We then choose one pipeline by training-fold validation. No model weights are updated.

On **17 TabArena datasets** (54 matched dataset–seed pairs), the combined search improved mean test performance over the fixed starting pipeline on **10**, tied on **1** and declined on **6**. It beat raw TabICLv2 on 11 and independent Structured search on 11, **including 9 wins against both**. Combining both branches uses extra search. The results are exploratory because we inspected test results during development. The 21-dataset overview reuses four historical runs.

![Test wins, ties and losses on the 17 datasets](analysis/course/feedback.png)

## Reproduce the main tables offline

The replay uses the Python standard library (tested on 3.9.13 and 3.12.15). It never calls a model, trains a predictor or downloads data. For optional checks and figures use Python 3.12.

```powershell
git clone https://github.com/songzipines/tfm-rsi-NLP-project.git
Set-Location tfm-rsi-NLP-project
python ablation/report.py --check
```

If you already have the repository, run `git pull --ff-only origin main` on `main` and then the last command. To regenerate the CSVs, run `python ablation/report.py` without `--check`. The expected lines include `F vs B tasks W/T/L 10 1 6` and `F vs structured tasks W/T/L 11 0 6`.

- The replay starts with the [frozen search history](ablation/candidates.json) and [A score archive](ablation/reference_A.json). It replays B/C selection on the same proposals, reconstructs both D/E trajectories, validates the winners against committed selections, and chooses F from validation losses before reading test scores. See [B/C results](results/selection-ablation) and [D/E logs](results/feedback-extension).
- [Historical comparisons](analysis/latest_21_seed_scores.csv) preserve the source phase of each seed. [Earlier usage](analysis/continuation_usage.csv) is a numeric extract from the two final rounds of A and the four reused tasks. The optional maintainer exporter requires the original local transcripts. Replaying tables does not require them.
- Outputs include [counts](analysis/course/comparisons.csv), [per-seed scores](analysis/course/seeds.csv), [means and sample variances](analysis/course/scores.csv), [paired differences](analysis/course/paired_gains.csv), [costs](analysis/course/resources.csv), [candidate decisions](analysis/course/candidates.csv) and [sensitivity checks](analysis/course/audit.csv). Empty fields mean unavailable or inapplicable. Use [the evidence guide](docs/course/evidence.md) to interpret the columns.
- Regenerate the two figures with `python -m pip install matplotlib==3.11.2`, then `python ablation/figures.py`. PNGs and vector PDFs are already in [analysis/course](analysis/course).

## Experiment settings and stronger checks

The final continuation uses TabArena repeat 0, fold 0, sample 0, with three validation folds inside the official training split. The 17 datasets have either two seeds (42, 2026) or six (also 1, 7, 123, 777). Binary tasks use ROC-AUC, multiclass tasks use log loss, and regressions use RMSE. Each dataset gets one vote after averaging its matched seeds. The absolute tie tolerance is 0.000001.

D/E use `deepseek-flash` with high reasoning effort and a 16,384-token output limit per call. Each branch adds two rounds of two proposals per pair. Results were committed on 2026-12-14. The provider alias is recorded without an immutable service revision. TabICL 2.2.0 uses 8 estimators with PyTorch 2.9.1+cu128. [Pinned environment](requirements-experiment.txt) and [model hashes](ablation/candidates.json) document the runtime. The classification and regression checkpoints are dated 2026-02-12. Replay verifies existing measurements. A live rerun may produce different proposals or small GPU-dependent score differences.

The original validators below check branch artifacts. B/C use the standard library. D/E and the optional F export require the experiment dependencies. Use a separate virtual environment. These commands do not run a new experiment.

```powershell
python ablation/run.py B verify
python ablation/run.py C verify
python -m pip install -r requirements-experiment.txt
python ablation/extend.py D verify
python ablation/extend.py E verify
python ablation/extend.py F combine
```

See [diagnostics](ablation/diagnostics.py), [prompts and selection](ablation/extend.py) and the [data checker](scripts/verify_data.py). The original D/E contributor instructions describe live runs and are unnecessary for preparing the submission.

---

## 历史资料与数据读取

下文保留初期数据说明和九任务试验协议。课程报告采用上面的三折验证和追加实验口径。下文的单次验证切分、候选数和运行命令只适用于早期版本。

三人合作的 NLP 课程作业。项目参考 TabFM-Auto，以固定的 TabICLv2 比较 LLM 自由组织、按模板组织和按验证反馈修改表格预测 pipeline 的效果。

这是独立的课程项目，与已有 TFM-Harness 研究项目分开维护。

## 获取完整数据

**两套数据的实际文件和官方划分均保存在本仓库中，使用普通 Git 管理。数据校验无需模型权重。运行实验时，脚本使用外部缓存或已有的 TabICLv2 权重。**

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

本仓库保留全部官方划分。课程入口使用 `r0_f0_s0`，仅在官方训练集内划分拟合与验证数据。官方测试部分用于最终评分。

### TALENT 日期版

`N_train.npy` / `N_val.npy` / `N_test.npy` 为数值特征；`C_*` 为类别特征；`y_*` 为标签。任务类型以当前目录的 `info.json` 为准。

部分官方类别和标签数组是 object dtype，需要 `allow_pickle=True`。读取示例先核对仓库记录的哈希，再加载这些已知数据；不要用该方式直接加载未知来源的 NPY 文件。少数标签形状为 `(n, 1)`，示例会显式压成一维。

## 课程实验协议

配置在 `configs/experiment.json`。TabArena 使用官方划分 `r0_f0_s0`，在训练部分做 80/20 的内部划分，分类任务按标签分层。TALENT 入口直接读取官方 `train`、`val` 和 `test`。所有组使用同一组种子 `42` 和 `2026`。主实验任务是 `tabarena.priority` 和 `tabarena.additional` 的共 9 个任务，`tabarena.pilot` 用于开发试跑。

| 组别 | 方法 | 候选输入 |
|---|---|---|
| 1 | `baseline` | 原始表直通，最终评分时使用完整开发数据 |
| 2 | `free` | `{"operations": [...]}`，LLM 自由安排处理顺序 |
| 3 | `structured` | `{"cleaning": [...], "features": [...]}`，先清洗、再构造特征 |
| 4 | `rsi` | 同第 3 组。第二轮起提供最佳方案与上一轮总体验证结果 |

三组搜索各 6 轮，每轮一个候选，清洗与特征构造各允许 0–2 个操作。两个列表都可留空。`impute` 按训练中位数或众数填补，`clip` 使用训练分位数截尾，`log1p` 新增带符号的对数特征，`ratio` 新增安全比值特征。候选只能使用这些 JSON 操作。无效或重复的提案消耗轮次，重复方案复用评分。默认方案参与验证择优，同分时保留较早方案。第 4 组可通过 `--first-from` 使用同任务同种子的第 3 组首个提案，仍按 6 轮记录。

二分类使用 ROC-AUC，多分类使用 log-loss，回归使用 RMSE。搜索以 `1 − ROC-AUC`、log-loss 或 RMSE 最小为准。测试入口读取完成的搜索记录，先锁定获胜方案，再用完整官方训练集（TALENT 为 `train + val`）重新计算转换参数并建立 TabICL 上下文。测试标签仅交给评分函数。

## 本地入口

本地验收使用 Python 3.12。安装 `requirements-experiment.txt` 前可以先在自己的环境中装好所需的 PyTorch 2.9.1 CPU 或 CUDA 版本。

```powershell
python -m pip install -r requirements-experiment.txt
python -m rsi_experiment prepare --task 363626 --seed 42
python -m rsi_experiment search --help
python -m rsi_experiment evaluate --help
```

`prepare` 打印开发划分的行数和哈希，无需模型。`search` 默认用环境变量 `DEEPSEEK_API_KEY` 调用 DeepSeek Flash，也可读取 `--candidates` 指定的 6 个离线提案做调试。搜索记录存入 `--out` 指定的 JSON，中断后使用相同参数从记录继续。`evaluate` 对默认组可直接评分，对搜索组需要 `--from-search`。默认设备为 CPU，可用 `--device cuda` 选择已经可用的 CUDA 环境。可用 `--weights-dir` 复用现成的两个 v2 权重，否则按配置中的固定修订版从 Hugging Face 读取。
