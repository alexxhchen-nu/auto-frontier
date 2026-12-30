<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/banner-dark.svg">
    <img src="./assets/banner-light.svg" width="100%" alt="Auto-Frontier · 自主科研智能体框架 / Autonomous scientific research agent framework">
  </picture>
</div>

<p align="center">
  <a href="https://github.com/alexxhchen-nu/auto-frontier/actions/workflows/ci.yml"><img src="https://github.com/alexxhchen-nu/auto-frontier/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/version-0.3.0-blue" alt="version 0.3.0">
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/dependencies-0-success" alt="zero runtime dependencies">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="MIT">
</p>

<p align="center">
  <a href="#what-it-is">它⁠是⁠什⁠么</a>&nbsp;·
  <a href="#architecture">核⁠心⁠架⁠构</a>&nbsp;·
  <a href="#benchmark">基⁠准⁠测⁠试</a>&nbsp;·
  <a href="#quickstart">快⁠速⁠开⁠始</a>&nbsp;·
  <a href="#layout">项⁠目⁠结⁠构</a>&nbsp;·
  <a href="#license">许⁠可⁠证</a>
  <br>
  <a href="#what-it-is">W⁠h⁠a⁠t⁠ ⁠i⁠t⁠ ⁠i⁠s</a>&nbsp;·
  <a href="#architecture">Architecture</a>&nbsp;·
  <a href="#benchmark">Benchmark</a>&nbsp;·
  <a href="#quickstart">Quickstart</a>&nbsp;·
  <a href="#layout">Layout</a>&nbsp;·
  <a href="#license">License</a>
</p>

<a id="what-it-is"></a>
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/section-01-what-it-is-dark.svg">
    <img src="./assets/section-01-what-it-is-light.svg" width="100%" alt="01 · 它是什么 / What it is">
  </picture>
</div>

> **一句话 · In one sentence**
> 它是一个"自动做实验的研究助理"：给它一道有标准答案的题，它会反复提出改进方案、用一套它看不到的考题盲测打分，变好就留下、变差就撤回，直到达标或预算用完。
> An "automatic lab assistant": give it a problem with a scoring rule, and it keeps proposing improvements, grades each one on a hidden exam it never sees, keeps what helps, undoes what doesn't, and stops when the goal is met or the budget runs out.

**Auto-Frontier**（`v0.3.0`）是一个零依赖的纯 Python 自主科研框架。每一轮它会：提出一个候选改动 → 先跑单元测试和安全检查 → 在公开集与隐藏的分布外私有集上分别打分 → 只有真正变好、且没有"只会刷公开题"时才晋级，否则回滚。所有实验都记录到 Git + JSONL + SQLite，可复现。可在 Windows 本机原生运行，也可把每轮评测放到远程 Google Colab（CPU 或 GPU）。

**Auto-Frontier** (`v0.3.0`) is a zero-dependency, pure-Python autonomous research framework. Each round it proposes a candidate change → runs unit tests and an AST safety gate → scores it on a public split and a hidden out-of-distribution private split → promotes it only if it genuinely improves without overfitting the public split, otherwise rolls back. Every experiment is traced to Git + JSONL + SQLite. Runs natively on Windows and can offload per-round scoring to remote Google Colab (CPU or GPU).

<a id="architecture"></a>
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/section-02-core-architecture-dark.svg">
    <img src="./assets/section-02-core-architecture-light.svg" width="100%" alt="02 · 核心架构 / Core architecture">
  </picture>
</div>

| 模块 · Module | 作用 · Role |
|---|---|
| **`SearchController`**<br>`search_controller.py` | 用 **UCB1** 选择下一个要扩展的节点，**Jaccard 新颖性拒绝采样**（相似度 `>= 0.80` 视为重复）避免原地打转。<br>**UCB1** picks the next node; **Jaccard novelty rejection** (`>= 0.80` = duplicate) avoids going in circles. |
| **`BlindVerifier`**<br>`blind_verifier.py` | 防刷分守门人：先 `pytest` 回归 + AST 安全门，再分别评估公开集与隐藏私有集；公开-私有差距超过容差即拒绝。<br>Anti-reward-hacking gate: `pytest` + AST gate, then public vs hidden private scoring; rejects if the gap exceeds tolerance. |
| **`DualMemory`**<br>`dual_memory.py` | 固定窗口工作记忆（`deque(maxlen=6)`）+ 完整轨迹 **Git SHA + JSONL + SQLite**。<br>Fixed-window working context plus a full **Git SHA + JSONL + SQLite** trace. |
| **`MetaHarness`**<br>`meta_harness.py` | 外层循环：**GUARD 不回退棘轮**（没超过当前最优就回滚）与停止规则 `verifier_passed` / `max_rounds_reached` / `identical_diffs` / `budget_exceeded` / `remote_unavailable`。<br>Outer loop with a **GUARD non-regression ratchet** and five stop rules. |
| **`ParametricProposer`** · 新 new<br>`param_proposer.py` | 离线、0 成本的提议器：在 4 类滤波族（Savitzky-Golay、渐变截止傅里叶、双边、滑动中值）的离散参数空间上变异。`--strategy` 可选 `hybrid`（默认：70% 从当前最优爬山 + 30% UCB1）、`ucb`、`greedy`、`random`。<br>Offline, $0 proposer mutating a discrete space over 4 filter families; `--strategy` picks the parent policy. |
| **`GeminiProposer`** & **`GitWorkspaceManager`**<br>`proposer.py`, `git_workspace.py` | 可选的 LLM 提议器（结构化 JSON），配合确定性 unified-diff、原子回滚和每次晋级的 Git 提交。<br>Optional LLM proposer with deterministic diffs, atomic rollback, and a Git commit per promotion. |
| **`ColabSessionEvaluator`** · 新 new<br>`runners/colab_eval.py` | 整次运行只开 **一个** Colab 会话（`colab new` → 每轮 `colab exec` → 必定 `colab stop`），每轮预算检查、临时错误自动重试、只对成功轮次计费。`--colab-gpu none` 为纯 CPU。<br>ONE reused Colab runtime per run, per-round budget checks, retries, pay-on-success; `--colab-gpu none` = CPU-only. |
| **`ColabRunner`**<br>`runners/colab_runner.py` | 底层 `google-colab-cli` 封装：分配前预算检查、`-s <session>` 会话隔离、保证拆除；GPU 分配被拒时直接停止且不计费。<br>Low-level CLI wrapper: pre-flight budget, session isolation, guaranteed teardown, free stop on allocation refusal. |

<a id="benchmark"></a>
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/section-03-benchmark-dark.svg">
    <img src="./assets/section-03-benchmark-light.svg" width="100%" alt="03 · 基准测试 / Benchmark">
  </picture>
</div>

两个预注册基准，`solver.py` 都只能使用 Python 标准库；公开集 `seed = 42`、隐藏私有集 `seed = 9999`（分布外，从不暴露给提议器或工作记忆），指标为 60 次试验的平均归一化 R²。
Two pre-registered benchmarks, stdlib-only `solver.py`; public `seed = 42`, hidden OOD private `seed = 9999`; metric = mean normalized R² over 60 trials.

| 基准 · Benchmark | 任务 · Task | 推荐目标 · Target | 泛化容差 · Gap tol. | 协议 · Protocol |
|---|---|---|---|---|
| **`spectral_denoise`** | 多谐波 + 瞬态阶跃信号，去高斯噪声与脉冲尖峰 · multi-harmonic + step signal, Gaussian noise + spikes | `0.975` | `0.05` | [protocol.md](benchmarks/spectral_denoise/protocol.md) |
| **`step_recovery`** | 分段常数 + 3–9 个陡峭跳变，需保边滤波 · piecewise-constant jumps, needs edge-preserving filters | `0.94` | `0.08` | [protocol.md](benchmarks/step_recovery/protocol.md) |

**离线参数搜索结果（默认 `hybrid` 策略，10 个种子，每个最多 60 轮）· Offline param-search (default `hybrid`, 10 seeds, max 60 rounds)**

| 基准 · Benchmark | 达标 · Passed | 轮数 · Rounds | 公开 · Public | 私有 · Private | 起点 · Baseline |
|---|---|---|---|---|---|
| `spectral_denoise` @ 0.975 | 10 / 10 | 2–26（平均 mean 11.6） | 0.976–0.980 | 0.950–0.967 | 0.51 |
| `step_recovery` @ 0.94 | 10 / 10 | 11–60（平均 mean 27.5） | 0.941–0.953 | 0.868–0.899 | 0.43 |

**搜索策略对比 · Strategy comparison**（达标数 / 平均轮数 · passed / mean rounds）

| 策略 · Strategy | `spectral_denoise` | `step_recovery` |
|---|---|---|
| `hybrid`（默认 default） | 10/10 · 11.6 | 10/10 · 27.5 |
| `greedy` | 10/10 · 11.5 | 10/10 · 21.2 |
| `ucb` | 9/10 · 18.7 | 9/10 · 37.0 |
| `random`（基线 baseline） | 10/10 · 13.9 | 10/10 · 10.5 |

> 如实记录：在这两个基准上，**纯随机搜索并不输给**有记忆的搜索，`step_recovery` 上甚至更快；纯 UCB1 最弱。参数空间偏小，基准已不足以区分搜索策略。
> Honest note: on these benchmarks **random search is not beaten** by the memory-based strategies (it is fastest on `step_recovery`), and pure UCB1 is weakest. The spaces are small enough that the benchmarks no longer separate strategies.

完整的 4 策略 × 10 种子对比见 [`docs/strategy_comparison.md`](docs/strategy_comparison.md)；开发过程与每项改动的实测数字见 [`WORKLOG.md`](WORKLOG.md)。
Full 4-strategy × 10-seed comparison: [`docs/strategy_comparison.md`](docs/strategy_comparison.md). Change-by-change measurements: [`WORKLOG.md`](WORKLOG.md).

<a id="quickstart"></a>
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/section-04-quickstart-dark.svg">
    <img src="./assets/section-04-quickstart-light.svg" width="100%" alt="04 · 快速开始 / Quickstart">
  </picture>
</div>

适用于 Windows PowerShell / Linux / macOS。前三步完全离线、0 成本。
Works on Windows PowerShell, Linux, and macOS. Steps 1–3 are fully offline and free.

```powershell
git clone https://github.com/alexxhchen-nu/auto-frontier.git
cd auto-frontier
uv sync --extra dev          # 或 or: python -m pip install -e ".[dev]"
uv run pytest

# 1. 离线参数搜索 · Offline parametric search
uv run python scripts/run_benchmark.py --mode param-search --max-rounds 60 --target-score 0.975
uv run python scripts/run_benchmark.py --benchmark step_recovery --mode param-search --max-rounds 60 --target-score 0.94

# 2. 对比搜索策略 · Compare search strategies (writes docs/strategy_comparison.md)
uv run python scripts/compare_strategies.py --seeds 10 --max-rounds 60

# 3. 本地模拟 Colab 评测链路 · Simulate the Colab evaluation path locally
uv run python scripts/run_benchmark.py --mode param-search --eval-backend colab-sim

# 4. 真实 Colab：整次运行复用一个会话（--colab-gpu none 为纯 CPU）· Live Colab, one reused runtime
uv run python scripts/run_benchmark.py --mode param-search --eval-backend colab --colab-gpu none --colab-cost-per-round 0.01 --colab-budget 0.20
uv run python scripts/run_benchmark.py --mode param-search --eval-backend colab --colab-gpu T4 --colab-cost-per-round 0.05 --colab-budget 1.00

# 5. 可选：Gemini 提议器（读取 GEMINI_API_KEY）· Optional: Gemini proposer
uv run python scripts/run_benchmark.py --mode gemini --max-rounds 5 --target-score 0.88
```

| 参数 · Flag | 说明 · Meaning |
|---|---|
| `--benchmark` | `spectral_denoise`（默认 default）或 or `step_recovery` |
| `--mode` | `param-search`（离线 offline）· `dry-heuristic`（两步冒烟 2-step smoke）· `gemini` |
| `--strategy` | `hybrid`（默认 default）· `ucb` · `greedy` · `random` |
| `--eval-backend` | `local`（默认 default）· `colab` / `colab-sim`（复用一个会话 one reused runtime）· `colab-per-round`（每轮新 VM，旧方式 legacy） |
| `--colab-gpu` | `none`（纯 CPU）· `T4` · `L4` · `A100` … |

每次运行会写出 `summary_report.json`（停止原因、轮数、公开/私有分数、花费、Colab 重试与错误原文），以及 JSONL 与 SQLite 轨迹。
Each run writes `summary_report.json` (stop reason, rounds, public/private scores, spend, Colab retries and error text) plus JSONL and SQLite traces.

> 第 4、5 步会分配 Colab 运行时或调用 Gemini API，可能产生费用。
> Steps 4 and 5 allocate a Colab runtime or call the Gemini API and may incur cost.

<a id="layout"></a>
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/section-05-project-layout-dark.svg">
    <img src="./assets/section-05-project-layout-light.svg" width="100%" alt="05 · 项目结构 / Project layout">
  </picture>
</div>

```text
auto-frontier/
├── src/auto_frontier/
│   ├── search_controller.py     # UCB1 + 新颖性筛选 · novelty gate
│   ├── blind_verifier.py        # 盲测守门 · blind verification
│   ├── dual_memory.py           # 工作记忆 + 轨迹 · memory + traces
│   ├── meta_harness.py          # 外层循环 + 停止规则 · outer loop
│   ├── param_proposer.py        # 离线参数搜索提议器 · offline proposer
│   ├── proposer.py              # Gemini 提议器 · Gemini proposer
│   ├── git_workspace.py         # diff / 回滚 / 提交 · diff, rollback, commit
│   └── runners/
│       ├── colab_runner.py      # google-colab-cli 封装 · CLI wrapper
│       └── colab_eval.py        # 远程评测（复用会话）· remote scoring
├── benchmarks/
│   ├── spectral_denoise/        # 协议 · 评估器 · 基线 · protocol, evaluator, baseline
│   └── step_recovery/
├── scripts/                     # run_benchmark.py · compare_strategies.py · verify_colab_l4.py
├── docs/                        # 策略对比结果 · strategy comparison
├── tests/                       # pytest
├── WORKLOG.md                   # 工作日志 · worklog
└── .github/workflows/ci.yml     # Ubuntu/Windows × Py3.11/3.13
```

<a id="license"></a>
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/section-06-license-dark.svg">
    <img src="./assets/section-06-license-light.svg" width="100%" alt="06 · 许可证 / License">
  </picture>
</div>

基于 [MIT 许可证](LICENSE) 发布。
Released under the [MIT License](LICENSE).
