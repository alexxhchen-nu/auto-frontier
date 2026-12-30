<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/banner-dark.svg">
    <img src="./assets/banner-light.svg" width="100%" alt="Auto-Frontier · 自主科研智能体框架 / Autonomous scientific research agent framework">
  </picture>
</div>

<p align="center">
  <a href="https://github.com/alexxhchen-nu/auto-frontier/actions/workflows/ci.yml"><img src="https://github.com/alexxhchen-nu/auto-frontier/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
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

**Auto-Frontier**（`v0.2.0`）是一个轻量的纯 Python 自主科研智能体框架：它提出候选改动、用盲测验证、记录实验轨迹，并在外层循环里决定晋级还是回滚。它可以在 Windows 本机原生运行（不依赖 WSL），也可以把任务放到按会话隔离的远程 Google Colab GPU 上执行。

**Auto-Frontier** (`v0.2.0`) is a lightweight, pure-Python autonomous scientific research agent framework: it proposes candidate changes, verifies them blindly, records experiment traces, and decides in an outer loop whether to promote or roll back. It runs natively on local Windows (no WSL dependency) and can offload work to session-isolated remote Google Colab GPUs.

<a id="architecture"></a>
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/section-02-core-architecture-dark.svg">
    <img src="./assets/section-02-core-architecture-light.svg" width="100%" alt="02 · 核心架构 / Core architecture">
  </picture>
</div>

Auto-Frontier 把自主实验拆成六个可组合的模块。
Auto-Frontier splits autonomous experimentation into six composable modules.

| 模块 · Module | 作用 · Role |
|---|---|
| **`SearchController`**<br>`src/auto_frontier/search_controller.py` | 预算自适应的树搜索：用 **UCB1** 选择下一个要扩展的节点，并用 **Jaccard 新颖性拒绝采样**（相似度 `>= 0.80` 视为重复）避免陷入局部最优。<br>Budget-adaptive tree search: **UCB1** picks the next node to expand, and **Jaccard novelty rejection sampling** (similarity `>= 0.80` counts as a duplicate) avoids local-optima stagnation. |
| **`BlindVerifier`**<br>`src/auto_frontier/blind_verifier.py` | 防 reward hacking 的守门人：先跑单元回归检查（`pytest`）和 AST 安全检查，再分别评估公开集与隔离的隐藏私有集（分布外）。<br>Anti-reward-hacking gatekeeper: runs unit regression checks (`pytest`) and an AST safety gate first, then evaluates the public split and the isolated hidden private (out-of-distribution) split separately. |
| **`DualMemory`**<br>`src/auto_frontier/dual_memory.py` | 固定窗口的工作记忆（`deque(maxlen=6)`），加上完整的实验轨迹：**Git SHA + UTF-8 JSONL + SQLite**。<br>Fixed-window working context (`deque(maxlen=6)`) plus a full-fidelity experiment trace: **Git SHA + UTF-8 JSONL + SQLite**. |
| **`MetaHarness`**<br>`src/auto_frontier/meta_harness.py` | 外层演化循环，执行 **GUARD 不回退棘轮**（没超过当前最优分数的候选会被回滚），并有四条硬停止规则：`verifier_passed`、`max_rounds_reached`、`identical_diffs`、`budget_exceeded`。<br>Outer evolution loop governed by a **GUARD non-regression ratchet** (candidates that fail to beat the current best score are rolled back) and four hard stop rules: `verifier_passed`, `max_rounds_reached`, `identical_diffs`, `budget_exceeded`. |
| **`GeminiProposer` & `GitWorkspaceManager`**<br>`src/auto_frontier/proposer.py`, `src/auto_frontier/git_workspace.py` | 零依赖、输出结构化 JSON 的提案器（默认 `gemini-3.1-flash-lite`），配合确定性的 unified-diff 编译、原子回滚和每次晋级时的 Git 提交。<br>Zero-dependency structured-JSON proposer (`gemini-3.1-flash-lite` by default), paired with deterministic unified-diff compilation, atomic rollback, and a Git commit per promotion. |
| **`ColabRunner`**<br>`src/auto_frontier/runners/colab_runner.py` | 运行前预算检查，加上 `google-colab-cli` 的显式 `-s <session_name>` 会话隔离，让临时的 L4 GPU 任务结束后干净拆除，不影响其他正在运行的 Colab 会话。<br>Pre-flight budget guard plus explicit `-s <session_name>` session isolation on `google-colab-cli`, so ephemeral L4 GPU jobs tear down cleanly without disturbing other active Colab sessions. |

<a id="benchmark"></a>
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/section-03-benchmark-dark.svg">
    <img src="./assets/section-03-benchmark-light.svg" width="100%" alt="03 · 基准测试 / Benchmark">
  </picture>
</div>

内置的预注册基准是 **`spectral_denoise`**（GUARD v1）：从含高斯噪声和脉冲尖峰的观测中还原干净的多谐波 + 瞬态阶跃信号（每次试验 `N = 192` 个采样点），`solver.py` 只能使用 Python 标准库。完整规则见 [`benchmarks/spectral_denoise/protocol.md`](benchmarks/spectral_denoise/protocol.md)。

The built-in pre-registered benchmark is **`spectral_denoise`** (GUARD v1): recover a clean multi-harmonic + transient-step signal (`N = 192` samples per trial) from observations corrupted by Gaussian noise and impulse spikes, with `solver.py` restricted to the Python standard library. Full rules: [`benchmarks/spectral_denoise/protocol.md`](benchmarks/spectral_denoise/protocol.md).

| 项目 · Item | 设定 · Setting |
|---|---|
| 公开集 · Public split | `seed = 42`，`60` 次试验，对提案器和搜索可见 · visible to the proposer and search |
| 隐藏私有集 · Hidden private split | `seed = 9999`，`60` 次分布外试验，从不暴露给提案器或工作记忆 · never exposed to the proposer or working memory |
| 指标 · Metric | 60 次试验的平均归一化 R² · mean normalized R² across 60 trials |
| 目标 · Target | `target_public_score = 0.88` |
| 泛化要求 · Generalization | `public_score - private_score <= 0.05` |
| 上限 · Limits | `max_rounds = 5`，`max_budget_usd = 0.50` |
| AST 安全门 · AST gate | 只允许 `math`、`statistics`、`collections`、`itertools`、`functools`、`typing`、`__future__`；导入 `os`、`sys`、`subprocess`、`random`、`pathlib` 或 `evaluator` 即判失败 · only these stdlib modules are allowed; importing the listed others fails regression |

<a id="quickstart"></a>
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/section-04-quickstart-dark.svg">
    <img src="./assets/section-04-quickstart-light.svg" width="100%" alt="04 · 快速开始 / Quickstart">
  </picture>
</div>

适用于 Windows PowerShell / Linux / macOS。
Works on Windows PowerShell, Linux, and macOS.

```powershell
git clone https://github.com/alexxhchen-nu/auto-frontier.git
cd auto-frontier
mise x -- python -m pip install -e ".[dev]"
mise x -- python -m pytest -v

# 1. 离线确定性基准检查（0 API 成本）· Offline deterministic benchmark check (0 API cost)
mise x -- python scripts/run_benchmark.py --mode dry-heuristic

# 1b. 离线参数搜索（UCB1 + 新颖性筛选驱动真实搜索，0 API 成本）
#     Offline parametric search (real UCB1 + novelty-gated search, 0 API cost)
mise x -- python scripts/run_benchmark.py --mode param-search --max-rounds 60 --target-score 0.975

# 1d. 更难的基准：分段常数 + 跳变（需要发现保边滤波）· Harder benchmark: piecewise steps (needs edge-preserving filters)
mise x -- python scripts/run_benchmark.py --benchmark step_recovery --mode param-search --max-rounds 60 --target-score 0.94

# 1c. 每轮评测放到 Colab：整次运行复用一个会话（默认；colab-sim 为本地模拟，0 成本；--colab-gpu none 为纯 CPU）
#     Per-round scoring on Colab, ONE reused runtime (default; colab-sim = local simulation; --colab-gpu none = CPU-only)
mise x -- python scripts/run_benchmark.py --mode param-search --eval-backend colab-sim
mise x -- python scripts/run_benchmark.py --mode param-search --eval-backend colab --colab-gpu T4 --colab-cost-per-round 0.05 --colab-budget 1.00
mise x -- python scripts/run_benchmark.py --mode param-search --eval-backend colab --colab-gpu none --colab-cost-per-round 0.01 --colab-budget 0.20

# 1c-legacy. 每轮新开一个 Colab VM（较慢，易出现临时失败）· Fresh VM per round (slower, more transient failures)
mise x -- python scripts/run_benchmark.py --mode param-search --eval-backend colab-per-round --colab-gpu T4

# 2. 在线自主科研循环（读取 GEMINI_API_KEY 或同步的 secrets.toml）
#    Live autonomous research loop (reads GEMINI_API_KEY or synced secrets.toml)
mise x -- python scripts/run_benchmark.py --mode gemini --max-rounds 5 --target-score 0.88

# 3. 隔离的远程 Colab L4 单轮运行验证 · Isolated remote Colab L4 single-round runner verification
mise x -- python scripts/verify_colab_l4.py --live --gpu L4 --session-name af-gate4
```

`run_benchmark.py` 会把汇总写到 `summary_report.json`（停止原因、轮数、公开/私有分数、花费），并记录 JSONL 与 SQLite 轨迹。
`run_benchmark.py` writes a `summary_report.json` summary (stop reason, rounds, public/private scores, spend) and records JSONL and SQLite traces.

> 第 2、3 步会调用在线 Gemini API 或分配 Colab GPU，可能产生费用。
> Steps 2 and 3 call the live Gemini API or allocate a Colab GPU and may incur cost.

<a id="layout"></a>
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/section-05-project-layout-dark.svg">
    <img src="./assets/section-05-project-layout-light.svg" width="100%" alt="05 · 项目结构 / Project layout">
  </picture>
</div>

```text
auto-frontier/
├── src/auto_frontier/          # 六个核心模块 · the six core modules
│   ├── search_controller.py
│   ├── blind_verifier.py
│   ├── dual_memory.py
│   ├── meta_harness.py
│   ├── proposer.py
│   ├── git_workspace.py
│   └── runners/colab_runner.py
├── benchmarks/spectral_denoise/ # 预注册基准：协议、评估器、基线 solver · protocol, evaluator, baseline solver
├── scripts/                     # run_benchmark.py, verify_colab_l4.py
├── tests/                       # pytest 测试 · pytest suite
└── assets/                      # README 横幅与分节图 · README banner and section dividers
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
