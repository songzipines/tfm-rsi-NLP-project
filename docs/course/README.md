# 课程项目交接｜先看这里

项目研究一个问题。固定表格预测模型 TabICLv2 后，LLM 能否利用真实验证反馈改好数据处理管线，改动能否提高测试成绩？

**本目录是选材和写作建议。** 实验已经结束，无需重跑。孙正大负责完成报告与海报，刘在宜负责现场讲解。组员可以自行决定最终标题、表述、图表和排版。

| 成员 | 学号 | 分工 | 建议阅读 |
|---|---|---|---|
| 厉松子 | 226040351 | 提出主要实验思路，寻找并选择数据集，完成主实验 | [实验依据](evidence.md) |
| 刘在宜 | | 协助消融实验，负责现场展示 | [Pre 提示](pitch.md) 和[正反案例](evidence.md#cases) |
| 孙正大 | | 协助消融实验，负责报告写作和海报制作 | [Report 与 Poster 提示](writing.md) 和[结果表](evidence.md) |

## 建议统一的三件事

1. **研究对象。** LLM 提出修改，程序执行管线并计算分数。RSI 指单个任务内根据实测反馈反复修改管线。预测模型和 LLM 的权重始终固定。
2. **主要证据。** 17 个数据集上，合并搜索 F 相对起点 B 为 10 胜、1 平、6 负。另有 4 个任务复用历史结果。报告和海报都用 17 个任务讲主要发现。
3. **解释范围。** 同一批候选可以比较筛选规则。相同调用次数可以比较两类反馈。合并两路搜索体现追加计算后的系统表现。开发期间团队查看过测试成绩，所有结果按探索性研究解释。

## 成员贡献与 AI 使用披露

贡献按上表填写。两位组员在课程提交版本中补齐自己的学号，英文署名以各自校内记录为准。将来完成的工作按最终实际分工确认。下面是可供报告改写的英文要点。

| 项目 | 需要披露的事实 |
|---|---|
| Individual contributions | 厉松子 proposed the main experiments, selected the datasets and ran the main study. 刘在宜 assisted with the ablations and is responsible for the presentation. 孙正大 assisted with the ablations and is responsible for the report and poster. |
| Coding and analysis | ChatGPT/Codex assisted with experimental design, implementation, debugging, log analysis, verification scripts and figure generation. |
| Data | The team selected existing TabArena tasks. The agent received training-derived summaries and feedback. The evaluation used benchmark labels. |
| Evaluation | DeepSeek Flash proposed pipeline edits. The executor checked the operations and scored TabICLv2 predictions against labels. Scripts replayed selection decisions from recorded fold losses. |
| Writing | ChatGPT/Codex helped organize the findings and suggested figures, case studies, report structure and presentation topics. The team should add any further AI assistance used during drafting, translation or editing. |

最终只写实际发生的使用情况。若展示早期其他模型的实验，核对对应日志中的模型名称和角色。不要把 AI 使用声明最后一句给写作者的提醒复制进成稿。

## 材料和时间

- [课程项目页](https://nlp-course-cuhksz.github.io/final-project.html) · [写作与范例](https://nlp-course-cuhksz.github.io/writing-tips.html) · [海报模板](https://docs.google.com/presentation/d/1pBJuB-wazGyGHTiDNQ6msihS2cyyZDYL71VgE6o3FrE/edit) · [报告模板](https://www.overleaf.com/read/nkgjmyqghssh)
- 对照课程 PDF 第 3–5 页。深圳时间 2026 年 12 月 17 日 17:00 前提交海报，12 月 18 日每组讲 4 分钟，12 月 25 日 23:59 前交报告 PDF。具体提交入口以课程通知为准。
- [现成统计和图表](../../analysis/course) · [复核命令](../../README.md) · [实验原始记录](../../results/feedback-extension)。只想核对数字时，在仓库根目录运行 `python ablation/report.py --check`。无需 GPU、密钥或联网。
