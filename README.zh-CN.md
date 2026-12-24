# PFMT 多任务优化实验
[English](README.md) · **简体中文**

在 `/data/hyin/MTO_LLaMEA` 执行。开发要求见 [AGENTS.md](AGENTS.md)。

## 目录

| 路径 | 用途 |
| --- | --- |
| [docs](docs/) | [研究设计](docs/MTO_vs_Other_Paradigms_LLaMEA-MTO.pptx) 和 [基准论文](docs/landscape_MTO.pdf) |
| `scripts/llamea_mto/` → `runs/` | 算法生成、复评和当前对照。迁移记录在 `runs/migration.json` |
| `scripts/paper_benchmark/` → `benchmark_results/` | 基准实现、评估器校验、正式运行及汇总 |
| `scripts/gp_fgenerator/` | GECCO 26 的采样、ELA 和 GP 主流程参考源码。完整原件位于 `/data/hyin/GP_exp/gp_fgenerator` |
| `pfmt/`、`scripts/third_party/` | 问题库安装包和固定版本的上游代码 |
| `scripts/llamea_mto/generated/<实验名>/` | 生成算法、候选代码和复评对照 |
| `scripts/snapshots/<实验名>/` | 实验执行时的源码快照 |

根目录的 `paper_benchmark` 和 `third_party` 是兼容链接，供正在运行的任务和已安装的环境使用。
`scripts/benchmark_results` 指向根目录的结果。日志里的代码链接指向对应实验的源码。

## 冻结 AOCC-05 与 11 种算法的比较

问题是 R1 上事后选出的 BlackBoxMTO 能否在相同预算下保持搜索效率和最终解质量。
固定 `scripts/llamea_mto/generated/aocc-05/best_algorithm.py` 的 SHA-256，使用下节全量基准轨迹和
`benchmark_results/paired-r1/aocc-05.csv` 作独立复评对照。项目根目录执行

```bash
.venv-benchmark/bin/python -m scripts.llamea_mto.frozen
```

五种编码、8 组全长任务、种子 0–31、每任务 50000 FE。保留生成代码的 np.random 接口和统一维度，
基准使用 PCG64，同编号配对但随机流不同。32 个单线程进程执行。程序保存两任务的最终向量和所有最优改进时刻，
断点续跑时重新审计已有向量。主分析为每种编码的全部任务，另列从未参与生成的第 5–8 组曲目。
R2–R5 与 R1 共用曲目。R1 的选择偏差、测试集重复使用及单个算法样本均限制外推。

结果在 `benchmark_results/aocc05/`。progress.json 记录核验数和失败，winner.csv 保存复评数据，
baselines.csv 从官方基准的逐次改进轨迹重建并逐一核对终点。所有方法以全局 FE 为时间轴，
同一曲目用完整离散指法空间的动态规划上下界，包含某些编码可能无法达到的解。
[汇总表](benchmark_results/aocc05/comparison.csv) 和 [图](benchmark_results/aocc05/comparison.pdf) 中 AOCC 越大越好，
mean_final_rank_lower 按各任务 32 个种子的平均难度在 12 种方法间排名再平均，越小越好。
DE_gain_pct_higher 表示相对 DE 的任务改善率中位数。逐行胜平负均从 AOCC-05 视角计算。
AOCC_diff 为 AOCC-05 减对方，direct_gain_pct 以该行方法为分母计算最终改善率中位数，两者为正表示 AOCC-05 领先。
low/high 对运行编号配对抽样 10000 次，种子 42，给出固定任务下的 95% 区间，未校正多重比较或事后选择。
仅重算报告可用 `.venv-benchmark/bin/python -m scripts.llamea_mto.frozen_report`。
加 `--cached` 可使用已核验的 baselines.csv，跳过轨迹重读。

## MToP 版本复核

假设 MTES-KG 的表 II 偏差来自初始化及 CMA-ES 边界处理。论文未锁定 MToP 提交，保留 df73a9d8 为主对照。
完成原论文 benchmark 和冻结 AOCC-05 复评后，运行 `.venv-benchmark/bin/python -m scripts.paper_benchmark.historical`。
使用主实验的 manifest、raw_results.csv、table_II.csv、冻结复评的 baselines.csv、winner.csv 及 paired-r1/aocc-05.csv。
仅重建图表用 `.venv-benchmark/bin/python -m scripts.paper_benchmark.historical_report`。

逐项比对 MToP d436dec8 与 df73a9d8 的 11 个入口及公共算子，按旧规则重新评估下列四种算法。

| 方法 | d436dec8 | df73a9d8 |
|---|---|---|
| MTES-KG | 50 个均匀点的质心 | 单个均匀点 |
| CMA-ES | 用投影后的向量更新 | 越界惩罚排序，用原向量更新 |
| DE、MFMP | 子代严格更优才替换 | Selection_Tournament 允许平局替换 |

其余 7 种沿用主实验成绩。对无约束 PFMT，未发现会改变其算法规则的差异。向量化和随机数调用顺序仍可能影响单次轨迹。
这是 Python 规则复核，不能据此确定论文版本或保证 MATLAB 逐次一致。

R1–R5 全长各 8 组，每组共 100000 FE，每任务 50000 FE，初始种群 50，PCG64 种子 0–31。
复用两种 ES 的种子 0–3 并重新核验。结果在 `benchmark_results/paper/es_check/`。
progress.csv 记录已核验、失败和预期作业数。未全部完成时均值仅供监控。
verified.csv 保存四种算法的终值，每个任务需满足预算且与独立复算绝对误差不超过 1e-9。
[表 II](benchmark_results/paper/es_check/table_II.csv) 与[区间图](benchmark_results/paper/es_check/intervals.png) 对照两版与论文。
先对每个任务按种子求平均，再对 16 个任务相对各自单任务基线的改善率取中位数（%，越大越好）。
abs_error_reduction_pp 为当前版减旧版的绝对偏差（百分点），正数表示旧版更接近论文。
区间按种子配对重采样 10000 次，种子 42。论文点落在本地 95% 区间内只说明数值相容，不能证明实现等价。

[交叉对照](benchmark_results/paper/es_check/factorial.csv) 交叉使用两套 MTES-KG（single / mean）和 CMA-ES（penalty / projection）。
同时报告全部 32 个种子和剔除试跑后的 28 个种子，后者检验探索阶段发现能否在新增运行中重现。
[冻结算法排名](benchmark_results/paper/es_check/comparison.png) 与[配对表](benchmark_results/paper/es_check/comparison.csv) 沿用上节指标，替换四种算法的轨迹后重新计算。
关键公式与预算回归检查使用 `.venv-benchmark/bin/python -m unittest scripts.paper_benchmark.test_algorithms scripts.paper_benchmark.test_es`。

## 原论文全量 benchmark

本实验只验证论文 11 种优化算法在 R1–R5 上的结果。主要问题是同家族迁移率的方向和量级能否复现表 II，
其次检查图 5 中各算法的编码排名。项目根目录执行一条命令，使用已安装的 .venv-benchmark、PFMT 的 10 份曲目数据、
2 份预训练权重及 scripts/third_party 下固定版本的 PFMT 和 MToP。

```bash
.venv-benchmark/bin/python -m scripts.paper_benchmark.all_reps
```

每个算法与编码组合运行 8 组全长问题和 32 个独立种子（NumPy PCG64，0–31）。每任务初始种群 50。
论文第 5 页写每任务 100000 FE，40 个官方类均设置每组共 100000 FE。
这里沿用后者，每任务严格 50000 FE，末代截断。共 14080 个作业，28160 个任务终值。
40 个单线程进程执行。程序会复用来源和预算匹配且已有审计的 full-r1 和 de-100k 归档，
再用原论文 Python 评估器逐个核验向量。没有归档时从头计算。R1 的 GA、DE、BLKT-DE、CMA-ES 单独重跑，
用于检验早先长预算轨迹的中间分数。中断后同一命令复用当前版本完成的作业。全部分析无需模型服务。

输出在 [benchmark_results/paper/](benchmark_results/paper/)，所有迁移率单位为 %，越大越好。

- [progress.csv](benchmark_results/paper/progress.csv) 每约 15 秒更新已核验、失败和目标数量。子集平均难度随完成顺序变化，不宜用于排名。
- [raw_results.csv](benchmark_results/paper/raw_results.csv) 每行一个任务、种子和审计误差。仅纳入预算匹配且独立核验绝对误差不超过 1e-9 的记录。
  [task_statistics.csv](benchmark_results/paper/task_statistics.csv) 报告各任务跨种子的平均难度和样本标准差，难度越低越好。
- [论文值与复现值并排对照](benchmark_results/paper/comparison.md) 中星号表示论文值在本地 95% 区间外。
- [table_II.csv](benchmark_results/paper/table_II.csv) 对照原论文第 6 页 40 个值。以论文指定的 GA、DE 或 CMA-ES 为分母，
  各任务先跨种子平均最终难度，再计算 100 × (1 − MTO / STO)，取 16 个任务实例的中位数。
  diff_pp 为本地值减论文值，单位为百分点。原文“8 tasks”未说明如何合并组内两个任务，
  另列先平均组内改善率和先合计组内难度两种口径的 8 组中位数。主分析口径固定。
- low_pct 和 high_pct 按运行编号配对重采样 10000 次，种子 42，给出固定任务下本地 95% 百分位区间。
  same_sign 检查正负方向，paper_in_interval 仅描述论文点估计是否位于本地区间内。原始种子和论文误差未知，
  区间覆盖不代表数值等价，差异项需单独审查。本文未设事后容差。
- [ranks.csv](benchmark_results/paper/ranks.csv) 对每个算法按同一任务、种子比较五种编码，平均并列名次，1 最好。
  报告 512 个名次的中位数和四分位数。论文图 5 未提供逐条数值，且虽只列 5 种编码却出现第 6 名，无法逐点验证。
- [validation.json](benchmark_results/paper/validation.json) 汇总输入校验、完成数量、方向及 R1 历史分数差异。
  计算完成后自动出表。途中可用 `.venv-benchmark/bin/python -m scripts.paper_benchmark.paper_report --partial`
  重算快照。incomplete 行不报告未经配齐的估计。audited 仅表示预算和分数通过核验。

已知限制包括原始 MIDI 衍生数据版本、论文使用的 MToP 修订号、随机数流、数值线性代数和按任务截断。
算法移植细节见下文六种算法说明和 [README-benchmark.rst](scripts/paper_benchmark/README-benchmark.rst)。

### 表 II 对比图

全量复现命令在 40 项全部通过预算和分数核验后自动出图。只需基于已核验的 table_II.csv 重新制图时执行

```bash
.venv-benchmark/bin/python -m scripts.paper_benchmark.figures
```

[偏差热图](benchmark_results/paper/heatmap.png) 给出本地减论文的百分点差。蓝色偏低，橙色偏高，颜色随绝对偏差非线性加深。星号表示迁移方向相反。
[区间图](benchmark_results/paper/intervals.png) 按算法分面，各面板横轴范围不同。空心菱形为论文值，蓝点及横线为本地估计与跨种子的 95% 配对 Bootstrap 区间。横轴为相对同家族基准的改善率（%，越大越好）。[两页矢量 PDF](benchmark_results/paper/table_II.pdf) 含两张图。

## 一条 Python 命令复现

下面的命令直接指定项目解释器。已激活对应环境时可将解释器路径写为 `python`。

| 实验 | 命令 | 输出 |
| --- | --- | --- |
| DE 家族主实验 | `.venv-benchmark/bin/python -m scripts.paper_benchmark` | [表 II 对照](benchmark_results/de-100k/table_II.csv) |
| 仅重建主结果表 | `.venv-benchmark/bin/python -m scripts.paper_benchmark.de_table` | 同上，未完成项留空 |
| R1 预算敏感性对照 | `.venv-benchmark/bin/python -m scripts.paper_benchmark.campaign` | [两种预算的对比](benchmark_results/python-r1-first-four/table_II_R1.csv) |
| 随机搜索示例 | `.venv-llamea/bin/python -m scripts.llamea_mto --backend offline --candidates 1 --cases 1 2 --mode full --evaluations 40 --seeds 42 43 --eval-timeout 180` | 新运行目录中的 `candidates.csv` |
| 历史对照复评 | `.venv-llamea/bin/python -m scripts.llamea_mto.replay` | [固定算法复评表](runs/prompt-mto-v2-final/replay.csv) |
| AOCC 搜索 | `.venv-llamea/bin/python -m scripts.llamea_mto --backend cerebellum --candidates 6 --cases 1 2 --mode full --representation R1 --evaluations 2000 --seeds 42 43 --request-timeout 240 --eval-timeout 180` | `runs/cerebellum-*/candidates.csv` |
| 固定优胜算法与五个基准比较 | `.venv-llamea/bin/python -m scripts.llamea_mto.compare` | [对比表](benchmark_results/aocc-r1/comparison.csv) 和 [逐任务结果](benchmark_results/aocc-r1/task_statistics.csv) |

主实验使用 R1–R5 全长问题，8 组、种子 0–31、每任务种群 50。**每组共 100000 FE，每任务 50000 FE**，
对应作者公开问题类默认值。论文正文第 5 页写每任务 100000 FE。保留这一区别，不能据数值接近推断作者实际预算。
主实验从空目录可直接启动，中断后复用已完成的同配置结果。查看 `benchmark_results/de-100k/status.json` 和
各编码的 `progress.json`。详见[移植说明](scripts/paper_benchmark/README-benchmark.rst)。

当前 [示例提示词](scripts/llamea_mto/prompts/example.txt) 只展示 RandomSearchMTO 接口。每轮为每个任务独立均匀采样并记录最优解。离线命令直接执行示例，每任务 20 FE。历史实验的共享向量示例见对应运行目录中的 example_prompt.txt。
离线示例和在线生成均采用下述 AOCC。
在线生成由模型自行设计搜索策略和是否迁移。旧实验的 IncumbentTransfer 仅用于复评。

历史复评使用 R1 full，组 1、2，种子 42、43，每任务 200 FE。固定算法 BlockDonorDE、MTO_Algorithm、
IncumbentTransfer 的均分应约为 0.948843、0.967522、0.987411。重新生成涉及模型采样。

复评使用 `runs/prompt-mto-v2-final/` 的配置、最佳算法和提示词示例，以及
`scripts/llamea_mto/generated/cerebellum-smoke-verified/best_algorithm.py` 对照。分数为各任务
`(1 + 最佳难度) / (1 + 同预算随机搜索最佳难度)` 的均值。小预算结果不能直接和论文基准比较。
只复评可信代码。更新实验时先核对新结果，再替换固定输入并清理旧输出。

## 研究问题与结果表

- **基准验证**。相同预算下 BLKT-DE 和 MKTDE 相对 DE 是否降低指法难度？表中改善率越高越好，差值单位为百分点。
  `audited` 为已复核的终点，`checkpoint` 包含已核对预算的中间分数，`incomplete` 为未完成。
  `matched_seeds` 仅统计已纳入汇总的完整种子。各编码的 `statistics.csv` 和 `raw_results.csv` 记录新运行的结果。
  若 R1 只补跑 MKTDE，另两个算法的中间值在 `python-r1-first-four/R1_50000.csv`。
- **生成探索**。候选能否满足接口和预算？每次生成在输出目录写入 `candidates.csv`，按尝试编号保留失败项。
  旧提示词对照见 `runs/prompt-mto-v2-final/candidates.csv`。
- **离线复评**。固定候选在相同条件下能否优于两个对照？`python -m scripts.llamea_mto.replay` 覆盖
  `runs/prompt-mto-v2-final/replay.csv`，同时保留终端 JSON 输出。

## 补齐论文 R1 的六种算法

研究问题是同家族多任务算法的改善方向和量级能否复现，以及固定 LLaMEA 优胜算法在更完整的对照下是否仍领先。
主分析为全长 R1 第 1–8 组的同家族改善率。另报告第 5–8 组未见曲目，后者用于探索泛化。
在项目根目录执行以下命令，使用已安装的 .venv-benchmark 和现有 PFMT 数据，无需 MATLAB 或模型服务。

```bash
.venv-benchmark/bin/python -m scripts.paper_benchmark.complete_r1
```

新增 AT-MFEA、MFEA-AKT、MFEA-DGD、MFMP、MTEA-AD、MTES-KG。复用
`benchmark_results/aocc-r1/baselines.csv` 的 GA、DE、CMA-ES、BLKT-DE、MKTDE
及 `benchmark_results/paired-r1/{aocc,gain}-01…05.csv` 的固定离线复评结果。
每任务初始种群 50，种子 0–31，PCG64。每组严格 100000 FE，每任务 50000 FE。
全部 1536 个新增作业用 16 个单线程进程执行，相同命令可跳过已完成的同版本作业。
对照和评估器版本见 `scripts/paper_benchmark/SOURCE_MAP.json` 和输出的 manifest.json。

结果在 `benchmark_results/full-r1/` 下。

- `progress.csv` 记录完成数、失败数和已完成子集的平均最终难度（越低越好）。各行进度不齐时不能据此排名。
- `R1/case*/算法/seed*/` 保存轨迹、最优向量、预算和结果。检查 `incumbent_audit.json` 的 success 和 3072 个核验结果，容差 1e-9，核验调用不参与优化。
- `raw_results.csv` 保存新增方法逐任务结果。`comparison.csv` 汇总 11 种论文算法和 10 个冻结候选。
  AOCC、相对 DE 改善率和同家族改善率越高越好。transfer 对 GA 家族以 GA 为分母，DE 家族以 DE 为分母，MTES-KG 以 CMA-ES 为分母。
  先跨种子取平均难度，再对任务改善率取中位数。paper_pct 仅引自原文表 II 的 R1，diff_pp 为复现减论文的百分点差。
  low/high 为固定曲目、按种子配对重采样 10000 次的 95% 区间，抽样种子 42。该区间未校正事后挑选最佳 run 的偏差。
- `aocc05_vs_paper.csv` 单列事后选出的 AOCC-05 与每种基准的配对比较。AOCC 差取 AOCC-05 减对方，
  direct_gain_pct 直接以对方为分母，两项均为正时表示 AOCC-05 在两项汇总指标上领先。
  胜平负按各任务实例的跨种子平均最终难度判断，越低者胜。
- 正式命令自动生成表格。中途可用 `.venv-benchmark/bin/python -m scripts.paper_benchmark.r1_report` 按完整配对种子重算，
  incomplete 表示新增算法尚未完成独立审计，不能据此下最终结论。

移植保留 MToP 的默认参数和多因子双任务初始化。所有迁移、探针和重复评估都计入预算。
原码允许按代越过预算，这里按任务截断，单个任务耗尽后另一任务继续。MFEA-DGD 保留原码探针覆盖和重复评估，
按真实调用次序计 AOCC，梯度尺度为零时跳过梯度位移。MFEA-AKT 保留父代索引继承。
MFMP 在全平局时沿用上一槽参数，避免零除。MTEA-AD 用矩阵求逆引理计算同一高斯密度，保留下溢并列。
MTES-KG 保留源程序第一任务残留的外部样本槽。随机数流、数值线性代数和终止规则可能影响结果。
论文未指定 MToP 版本和组内汇总细节。复现结果应与论文分列，不能宣称与 MATLAB 逐轨迹一致。

## R1 配对反馈实验

检验 AOCC 反馈是否提高未见曲目的全程搜索效率，以及改善率反馈是否提高最终解质量。
以第 5–8 组未见曲目为主要验证集，第 3–8 组和全部组用于补充分析。搜索结果只用于选优。

从项目根目录执行以下命令。需要已配置的两个虚拟环境、Cerebellum 的本地转发
`127.0.0.1:18000/v1`、环境变量 `VLLM_API_KEY` 和下节的 R1 基准输入。

```bash
.venv-llamea/bin/python -m scripts.llamea_mto.paired
```

首次执行生成共享的 DE 训练参照 `runs/paired-r1/de.json`（使用 .venv-benchmark），
并行启动 5 对搜索，最后自动复评。已有同名搜索目录会跳过，防止覆盖进行中的结果。
搜索种子 1001–1005，同一对的第 g 次请求从 g=0 开始使用种子 1000 × 搜索种子 + g。
Qwen3.8-27B 关闭 Thinking，温度 0.7，输出上限 4096 tokens。相同采样种子仍可能产生不同代码。
每个 run 按 LLaMEA (1+1) 计 100 代，含初始化和 99 次演化。失败占一代，无分数，不补跑。

两组使用相同的随机搜索示例、计算量约束和 R1 全长第 1、2 组，评估种子 42、43，
每任务 1000 FE。每个有效候选均记录两项指标，只有目标说明、反馈和选优依据随组别变化。

- aocc 最小化 1 − 平均 MTO-AOCC，见下节。
- gain 对各任务先跨种子平均最终最优难度，再计算 100 × (1 − 候选均值 / 同预算 DE 均值)。
  取四个任务实例改善率的中位数，单位 %，正值表示优于 DE。最小化其相反数。

`runs/paired-r1/progress.csv` 每约 20 秒更新尝试次数、有效数及当前优胜者的两项得分，均越高越好。
running 表示搜索中，incomplete 表示未完成，complete 表示已保存优胜者。
每个 run 的 `candidates.csv` 在结束时标明各代成败与损失，loss 越小越好。
`manifest.json`、提示词、`api_calls.jsonl` 和演化日志保存配置、请求与失败信息。
冻结代码通过 `best_algorithm.py` 链接到 `scripts/llamea_mto/generated/`。

搜索完成后，可单独离线复评全部 10 份冻结代码，无需模型。

```bash
.venv-llamea/bin/python -m scripts.llamea_mto.paired_test
```

复用 `benchmark_results/aocc-r1/baselines.csv` 中五种对照，缺失时由原轨迹重建。
按下节正式协议，每任务 50000 FE，种子 0–31。`benchmark_results/paired-r1/`
下每个 run 保存 512 条带 PFMT 核验误差的记录。`comparison.csv` 标记 pending、failed 或 ok，
报告各范围内平均 AOCC 和相对 DE 的中位改善率，均越高越好。全部完成后汇总每组 5 次搜索的
均值、样本标准差和同种子配对差 gain_minus_aocc，改善率之差单位为百分点。
n 为该行汇总的算法数或配对数。32 个测试种子用于估计每个算法的表现。
独立搜索只有 5 对，结论以效应大小和波动为主，无法据此证明跨任务迁移机制有效。

## R1 搜索与独立复评

研究问题是生成算法能否同时提高早期搜索效率和最终解质量。LLaMEA 在 R1 全长第 1、2 组、种子 42 和 43
上做 (1+1) 搜索，每候选每任务 1000 FE。模型为 Cerebellum 上的 qwen3.8-27b，关闭 Thinking，
输出上限 4096 tokens。第一轮 `runs/aocc-r1` 使用随机搜索示例，第二轮 `runs/aocc-r1-scalable`
补充了正式评估规模和计算量约束。各自保存六次尝试的提示词、API 用量、代码及失败信息。
候选表的 mean_AOCC 越高越好，seed_SD 为跨种子样本标准差，未通过接口检查的候选无分数。
在线采样可能产生不同代码。固定复评命令读取第二轮的 best_algorithm.py，不调用模型。

时间轴按两个任务合计的目标函数调用数计数。每次调用后，对每个已访问任务计算
`1 - log1p(历史最优值 - 最优值) / log1p(最差值 - 最优值)`，未访问任务得 0。
用动态规划逐手计算 R1 可行指法的极值，保留前一事件和当前事件的指法状态。极值只供评估器使用。
对时间、任务、组和种子等权平均得到 MTO-AOCC，传给 LLaMEA 的最小化损失是 1 − MTO-AOCC。
保留新最优解的时刻即可精确积分。AOCC 是本项目指标，非论文表 II。

固定比较需要已有 R1 预算敏感性和 DE 家族实验的 R1 审计结果。使用种子 0–31，
每任务 50000 FE。GA、DE、CMA-ES 和 BLKT-DE 取历史轨迹的相同预算前缀，
MKTDE 取完整轨迹。前缀按原有批次调用顺序计时，终点分数与检查点核对。
生成算法重新运行，返回向量用原 PFMT 在预算外核验。所有算法按 16 个任务实例等权统计。
第 3–8 组没参与搜索，其中第 3、4 组与训练组共享曲目。第 5–8 组的曲目全部未参与搜索。
报告三个范围的 AOCC、按各任务 32 次平均难度得到的平均排名（越小越好）、
相对 DE 的中位改善率和生成算法相对各行算法的最终胜平负。相对 DE 改善率不能单独证明知识迁移。
low 和 high 为生成算法减去该行算法的平均 AOCC 差的 95% 配对 Bootstrap 区间，
以种子为单位重采样 10000 次，随机种子 42，保持曲目固定。该区间不衡量重复模型搜索的差异。

## 论文表 II 的汇总口径

R1 预算敏感性对照 读取 512 条 DE 和 BLKT-DE 轨迹，核对两个任务的调用数及终点与已审计结果的一致性。
主分析取每任务 50000 次的检查点，
对应官方 R1 问题类的总预算 100000。两个算法均不依赖剩余预算调整搜索参数。
中间检查点只有分数，没有独立复核向量。两种预算共享轨迹，不能视为独立重复。
先对每个任务的 32 次最优值取均值，再计算
`100 × (1 − MTO / DE)`。主结果取 16 个任务实例的改善率中位数。
每个预算下另两行检查汇总口径的影响，分别为组内两个改善率取均值、组内两个目标值先相加再算改善率，
最后都取 8 组中位数。论文写的是 8 个任务，未给出明确的组内汇总步骤。

固定 8 组，用随机种子 42 对 32 个运行编号有放回抽样 10000 次，所有算法和任务共用每次抽样。
末两列为 95% 百分位区间，仅反映本地运行的种子波动。它不包含论文估计的不确定性，也不能用于判定两实现等价。

## 首次准备

本机已有两个环境。重建时需保留 `pfmt/` 的 wheel 和 `scripts/third_party/` 的固定源码版本。

```bash
uv venv --python 3.10 .venv-benchmark
uv pip install --python .venv-benchmark/bin/python -r requirements-benchmark.lock --index-strategy unsafe-best-match
uv venv --python 3.12 .venv-llamea
uv pip install --python .venv-llamea/bin/python -r requirements-llamea.lock
```

仅生成需要设置环境变量 `VLLM_API_KEY`，并保持服务隧道开启。可用 `CEREBELLUM_BASE_URL` 覆盖默认地址。

```bash
ssh -N -T -o ExitOnForwardFailure=yes -J USERNAME@ssh.liacs.nl -L 127.0.0.1:18000:127.0.0.1:8000 USERNAME@cerebellum
```

## 迁移约束 × 反馈指标的 HPO 消融

研究问题是显式迁移机制能否改善新曲目表现，收益是否依赖搜索反馈，以及同一算法关闭迁移后是否退化。
沿用 .venv-llamea、VLLM_API_KEY 和 Cerebellum 隧道。用 `.venv-llamea/bin/python -m scripts.llamea_mto.ablation` 搜索及复评。
默认最多并发 16 次独立搜索，对应 Cerebellum 的 16 个请求槽。可用 `--concurrency 8` 调低。每次搜索内部按代串行，4 组 HPO 配置在本地计算。运行锁防止重复启动调度器。
使用 `.venv-llamea/bin/python -m scripts.llamea_mto.ablation --replay` 离线复评冻结的 best_algorithm.py、params.json 与 summary.json。

STO 禁止跨任务信息，Free 自由选择，MTO 要求显式迁移且 transfer=0 时独立搜索。
每种约束分别使用 aocc 和 gain，共六组。共用独立采样的随机搜索示例。
分组表示提示词约束。需审阅生成的代码确认实际遵守情况，参数非零本身不能证明发生了有效迁移。
Qwen3.8-27B 关闭思考，温度 0.7。各组 5 次配对搜索，种子 1001–1005，每次含初始化共 100 个候选，失败占用名额。
每个候选由模型提出 1–3 个数值参数，按搜索种子用 ConfigSpace 抽 4 组组合，MTO 第一组将 transfer 置零。
R1 全长任务组 1、2，种子 42、43，每任务 1000 FE，每个完整候选共 32000 FE。

- aocc 最大化全局 FE 轴上的平均 MTO-AOCC，损失为 1 减去该值。
- gain 最大化相对 DE 的最终改善率中位数，损失为中位数的相反数。各任务分别对种子平均最终难度，再计算 100 × (1 − 候选均值 / DE 均值)，最后跨任务取中位数。正值代表优于 DE。

调参、反馈与选优均只用本组指标，平局取首个配置。两项得分均留档。
沿用既有配对实验的 df73a9d8 DE，种群 50，种子与每任务预算匹配。训练输入 runs/paired-r1/de.json 缺失时由 .venv-benchmark 自动生成。
复评使用 benchmark_results/paper/raw_results.csv 的 R1 DE，核验 256 个终值，排除训练任务。
模型生成不可保证逐字复现。训练分数不能用于泛化结论。

输出在 runs/transfer-hpo/。各运行 candidates.csv 记录搜索成绩，summary.json 记录有效候选的调参数据。
comparison.csv 包含 30 次搜索及 10 次关闭迁移的复评，报告 R1 新曲目组 5–8 的平均 AOCC（无量纲）与 DE 改善率（%），均越高越好。
使用种子 0–31，每任务 50000 FE，核验返回向量。后缀 -off 仅将同一 MTO 算法的 transfer 设为零，若选中值已是零则两次相同。
contrasts.csv 给出 5 次配对搜索的差值均值和样本标准差，AOCC 用原尺度，改善率差值用百分点。正值有利于前者。
每种反馈比较 Free − STO、MTO − Free 和 MTO − off，每种约束及 off 再比较 gain − aocc。小样本仅作探索。
blocked、pending 或 failed 不计作成功。已有搜索目录会跳过以保护原始生成记录。

离线接口检查用 `.venv-llamea/bin/python -m unittest scripts.llamea_mto.tests.test_hpo`。
`runs/transfer-hpo/offline_check.csv` 使用固定响应和上述训练数据、配置种子 1001，核验六组的参数解析、评分和择优。不能作为模型搜索成绩。

## 冻结 HPO 获胜算法的论文对照

研究问题是同预算下六组搜索的最终难度能否超过论文基准，以及搜索阶段观察到的优势在新曲目上能否保持。
预先固定全部 30 个获胜算法，按反馈和迁移约束各汇总 5 次搜索。R1 的第 1、2 组参与搜索。第 3、4 组有重叠曲目。
全长 R1–R5 各 8 组、每组 2 个任务，PCG64 或 NumPy 全局随机源种子 0–31。
依照官方问题定义使用每组 100000 FE、每任务 50000 FE。论文正文写每任务 100000 FE，预算口径有差异。
训练只有每任务 1000 FE，此处不重新调参。比较包含预算和曲目变化，不能单独归因于过拟合。

环境同原论文 benchmark。准备 runs/transfer-hpo/ 的 best_algorithm.py、params.json 和 summary.json、
benchmark_results/paper/ 的 raw_results.csv、es_check/verified.csv 及 benchmark_results/aocc05/winner.csv。
在项目根目录执行 `.venv-benchmark/bin/python -m scripts.llamea_mto.paper_hpo`。离线运行，无需 LLM。
80 个单线程进程使用冻结 AOCC-05 的评估器，每批 4 个种子。复用已保存轨迹，每个终值均用官方实现重新计算，允许绝对误差 1e-9。
结果目录为 benchmark_results/hpo-paper/。manifest.json 保存参数与执行代码哈希，progress.json 记录核验和失败批次，
scores.csv 记录分任务终值、AOCC 及审计误差。仅重建报告使用 `.venv-benchmark/bin/python -m scripts.llamea_mto.paper_hpo_report`。
报告仅纳入所有算法完成的编码，进度不足或有失败时不可视为全量结果。

两项适配在内存中进行，原代码不变。hpo-gain-sto-01 在预算耗尽时禁止额外重启，原版曾超预算。
hpo-gain-mto-02 的 default_rng 明确传入评估种子以消除运行间漂移。带 unmodified 的列剔除所在组的适配算法。
只为非零迁移的 hpo-gain-mto-03 另跑同代码关闭迁移的对照。其余九个 MTO 的最优配置已经为零，关闭后直接复用。

- methods.csv 逐算法报告 all（8 组）及 unseen（新曲目第 5–8 组）。表 II 的 published_pct 为论文原值，replica_pct 为同家族复现值。对照采用 d436dec8 规则复核，未确认作者具体版本。
- 每个任务先跨种子平均最终难度，再计算 100 × (1 − 本算法 / 参照) 并跨任务取中位数，单位 %，越大越好。列名为参照算法。DE_current_pct 另用训练反馈版本 df73a9d8 的同预算 DE。论文表题写 8 个任务，沿用本项目 16 个任务实例的主口径，并在 8pair 列提供先合计组内难度再跨组取中位数的敏感性结果。
- matched_search_STO_pct 的分母是同反馈同搜索种子的 STO 获胜者，比较的是搜索约束。same_code_off_pct 的分母是同一算法关闭迁移后的成绩。rank_vs_11 为 1 加严格优于本算法的基准数再跨任务平均，越低越好。
- groups.csv 先算各次搜索的效果再取 5 次算术平均。low/high 为固定任务下按搜索编号重采样 10000 次的 95% 区间，种子 42。独立搜索次数少，探索性结果未校正多重比较。comparison.png 和 comparison.pdf 统一用复现 DE 为参照，不能跨不同分母直接比较论文百分比。
- paired.csv 按种子编号配对重采样 10000 次（随机种子 42），报告各次搜索获胜者相对指定参照的中位改善率、95% 区间及逐任务胜平负。固定任务与代码，区间未校正事后挑选最佳算法的偏差。
- [论文 11 种算法相对 DE 的改善率](benchmark_results/hpo-paper/baselines_vs_DE.csv) 由同一报告命令生成。R1–R5 列为全量复现的任务改善率中位数（%，越大越好），最后按五种编码等权平均排序。该平均值为补充统计。

## R1–R5 联合反馈搜索

问题是同时使用全部编码的反馈时，显式迁移、自由设计和独立搜索能否稳定超过同预算 DE 与 MTEA-AD。
只运行联合反馈。所有 8 对任务均参与搜索，评估单位始终为一对任务，编码间不传递运行状态。
六组为 STO、Free、MTO 分别搭配 AOCC 或相对 DE 改善率。默认搜索种子 1001–1005，
每次 100 个候选（含初始化，失败占用名额），每候选 4 组 HPO，MTO 第一组关闭迁移。
相同候选的每组参数都应用到所有 40 对任务，按联合分数选出一组参数。
Qwen3.8-27B 关闭思考，温度 0.7，输出上限 4096 tokens。示例是独立均匀采样的随机搜索。

- 搜索使用全长问题和种子 42、43，每任务 10000 FE，每对 20000 FE，每个完整候选 640 万 FE。
- AOCC 以每对任务的全局 FE 为时间轴，在编码、任务和种子间等权平均。gain 按编码和任务先分别跨种子平均最终难度，再计算 100 × (1 − 候选均值 / DE 均值)，在 80 个实例上取中位数。两者越高越好。
- 反馈包含一个联合损失和各编码上的同指标分项。HPO、反馈和选优共用本组指标。每对任务每个种子的算法执行最长 300 秒，单个 HPO 配置整体上限 10800 秒。
- 搜索后冻结代码和参数，每任务 50000 FE，种子 0–31。每个非零迁移的 MTO 获胜算法再关闭迁移复评。所有曲目都已用于搜索，因此新种子检验重复性和预算变化，不代表对新曲目的泛化。

2026-12-24 单次重跑记录。AOCC-Free-05 连续失败后更换搜索种子，保留原提示词、HPO、任务和评估种子。下方联合命令已使用替换种子。

| AOCC-Free-05 | 搜索种子 | 候选数 | 有效候选数（越多越好） | 统计用途 |
|---|---:|---:|---:|---|
| 中止 | 1005 | 36 | 0 | 额外尝试，计入资源消耗 |
| 从头重跑 | 1006 | 预算 100 | 见 progress.csv | 作为探索性替换 |

替换发生在观察失败后，可能引入选择偏差。报告预算时单列原 36 次失败及中断的评估。AOCC-Free 组均值包含替换结果，和同搜索种子 STO 的配对改善率仅使用前 4 次，methods.csv 第五次该列留空。32 个复评种子保持一致。

使用已配置的 .venv-llamea 和 .venv-benchmark，设置 VLLM_API_KEY 并保持 Cerebellum 服务可用。
从项目根目录运行 `.venv-llamea/bin/python -m scripts.llamea_mto.joint`。首次生成 DE 数据需要 PFMT 的 CPU 解码器。
默认并行运行 30 个独立搜索，使用 `--concurrency 16` 可调低。Cerebellum 的 vLLM 仍按服务端上限 16 并发执行，超出的请求在服务端排队。每次搜索最多 4 个单线程评估进程，全部搜索合计最多 120 个。Linux 调度器通过工作目录识别并等待已有搜索进程，避免重复执行。
已有完整结果会跳过，中断后同一命令可读取本地 LLaMEA 检查点恢复，要求配置及提示词一致。模型采样及中断恢复可能导致轨迹差异。
仅用已完成的 30 份固定输入离线复评可运行 `.venv-llamea/bin/python -m scripts.llamea_mto.joint --replay`。

| 路径 | 用途 |
|---|---|
| benchmark_results/representation-search/de.csv、de-ALL.json | 按 d436dec8 严格替换规则生成的 DE 对照，种群 50，复算误差不超过 1e-9 |
| runs/joint/progress.csv | 每分钟更新 30 次搜索完成代数、有效候选、最优代及两个训练指标。pending、running、failed 不代表已完成 |
| runs/joint/joint-*/ | 各次搜索的配置、提示词、API 日志、candidates.csv、summary.json、params.json 与最优代码链接 |
| scripts/llamea_mto/generated/joint-*/ | 生成的候选及获胜算法源码 |
| benchmark_results/joint-paper/ | 独立 32 种子复评，joint.csv 给出联合 AOCC 和改善率，methods.csv、groups.csv、paired.csv、comparison.png 按编码列出。pairs_5_8 为子集诊断，仍是已见曲目。失败批次见 progress.json |

离线验证用 `.venv-llamea/bin/python -m unittest scripts.llamea_mto.tests.test_joint`，固定示例每任务 10 FE，覆盖全部 40 对和两个搜索种子，结果在 benchmark_results/representation-search/offline_check.csv，仅检查实现。

### 联合反馈并行与离线计时

同一对中的两个任务必须由同一算法实例共同优化，保持迁移和全局 AOCC 时钟。默认 `--pair-workers 0` 沿用每个搜索 4 路参数并行。
设置 `--pair-workers 8` 后，8 个进程各负责一个 case，在内部依次运行全部 5 种编码、2 个种子和 4 组 HPO 参数。
合并记录时恢复编码、case、种子顺序，每组参数在全部 40 对任务上打一次分，再统一选参。两个并行维度不会叠乘。
例如 `.venv-llamea/bin/python -m scripts.llamea_mto.joint --concurrency 15 --pair-workers 8` 最多使用 120 个评估进程。
该选项在新启动的搜索或从检查点恢复时生效。已挂起进程在内存中保留旧调度逻辑，直接继续运行不会切换并行方式。
R3 按每个音符事件的连续选择序号查找等价手指排列，沿用官方事件下标和 float32 输入。

离线测量使用 joint-gain-free-02 首个 DE_MTO 及其 4 组原参数，不调用模型。两种并行方式使用同一解码器。
输入为全长 R1–R5 全部 8 对任务、搜索种子 42 和 43。给定 CPU 负载下的单候选耗时不等于 30 次搜索的总体吞吐量。
以下输出都在 benchmark_results/representation-search/。seconds_lower 单位为秒，越小越好。exact_match 必须为 True。
- `.venv-benchmark/bin/python -m scripts.llamea_mto.feedback_speed` 保存 feedback_speed.csv。每任务 200 FE，按相同预算重算 DE，正反顺序各一次，比对全部配置的两项得分、所选参数及其逐任务记录。
- `.venv-benchmark/bin/python -m scripts.llamea_mto.feedback_speed --full` 保存 feedback_full.csv。每任务 10000 FE，8 路 case 并行，对照存档结果。
- `.venv-benchmark/bin/python -m scripts.llamea_mto.feedback_speed --control` 保存 feedback_control.csv。相同完整预算，4 路配置并行，对照存档结果。

联合搜索当前采用 `.venv-llamea/bin/python -m scripts.llamea_mto.joint --concurrency 30 --pair-workers 8 --cpu-limit 120`。
30 个搜索分别推进。每个候选最多同时评估 8 个 case，同一调度器通过本地文件锁共享 120 个 CPU 评估槽，等待槽位不计入单次评估超时。
CPU 上限只适用于任务并行模式，服务端模型并发保持 16。中断后请在原环境使用同一命令，从可信本地检查点恢复。
恢复时核对历史 ID，若初始化完成但检查点尚未更新，从已落盘的首代补回父代。已经收到且种子匹配的待评估模型回复直接复用，重新评估该候选，不复用部分 FE。已有完整代数不重复计入。重启不会保证后续随机演化轨迹逐字一致。

联合搜索的探索性中期比较可运行 `.venv-llamea/bin/python -m scripts.llamea_mto.interim`。
读取 progress.csv 与各次 log.jsonl，生成 runs/joint/interim.csv。equal 固定前 60 次尝试（含失败），latest 使用读取时已完成的尝试数。每次按原反馈选优，同时报告该候选的 AOCC 和相对 DE 改善率（%，越大越好）。终端依次打印组名、两项跨 5 次搜索的中位数、改善率为正的次数和各次改善率。评估种子 42、43，40 对任务，每任务 10000 FE。transfer 为所选配置值，不能单独证明迁移效果。此表仅供探索，含上文的替换搜索。
