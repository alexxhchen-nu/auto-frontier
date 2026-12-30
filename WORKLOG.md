# 工作日志 · Worklog

按时间倒序记录 Auto-Frontier 的开发过程：做了什么、为什么、结果如何。数字均来自仓库内可复现的脚本。
Reverse-chronological log of what changed, why, and the measured outcome. All numbers are reproducible from scripts in this repo.

---

## v0.3.0 · 2026-12-27 → 2026-12-30

### 搜索策略对比 · Strategy comparison
- 新增 `--strategy {hybrid,ucb,greedy,random}` 与 `scripts/compare_strategies.py`，在两个基准 × 4 种策略 × 10 个种子上对比。结果见 [`docs/strategy_comparison.md`](docs/strategy_comparison.md)。
- Added `--strategy` and a comparison script; results in `docs/strategy_comparison.md`.
- **结果（10 种子 × 60 轮）**：`spectral_denoise`@0.975 达标数/平均轮数：hybrid 10/10·11.6、greedy 10/10·11.5、ucb 9/10·18.7、random 10/10·13.9；`step_recovery`@0.94：hybrid 10/10·27.5、greedy 10/10·21.2、ucb 9/10·37.0、random 10/10·10.5。
- **结论**：纯随机搜索并不输，`step_recovery` 上最快；纯 UCB1 最弱（印证了改成 hybrid 的理由）；各策略泛化差距几乎一样，防过拟合靠的是盲测守门。现有基准已分不出搜索策略优劣，下一步需要更难、维度更高的任务或会写代码的 LLM 提议器。默认仍为 `hybrid`（两个基准都 10/10）。
- 对比脚本支持断点续跑（一次后台运行中途被中断过）。

### Colab：整次运行复用一个会话 · Colab: one reused runtime (12-29)
- **问题**：每轮新开一个 Colab VM，真实 T4 运行中 7 轮丢了 4 轮（临时失败），且每轮都要等分配。
- **做法**：`colab new` 一次 + 每轮 `colab exec` + 结束必定 `colab stop`；每轮仍做预算检查。评测器在持久内核里每轮重新加载，不会用到旧代码。设为 `--eval-backend colab` 默认；旧方式改名 `colab-per-round`。
- **结果**：真实 T4：7/7 轮成功、0 次重试、75 秒。Colab 纯 CPU（`--colab-gpu none`）：7/7 成功、88 秒，分数与本地完全一致。
- 同时加入临时错误自动重试（最多 2 次，5s/10s 退避），只对成功的尝试计费，错误原文写入 `summary.colab.transient_errors`。

### 真实 Colab GPU 验证 · Live Colab GPU validation (12-29)
- L4 在本账号持续返回 HTTP 503（即使没有其他会话）；T4 可用。
- 分配被拒（503 / 条款未接受）不再扣预算，主循环直接以 `remote_unavailable` 停止，而不是每轮重试。
- 账号上另一个 agent（`zc-funasr`）占用 GPU 时会导致 "precondition failed"；纯 CPU 运行时可绕开这个冲突。

### CI（12-29）
- GitHub Actions：Ubuntu / Windows × Python 3.11 / 3.13，跑全部测试 + 两个基准的完整搜索。0 API / GPU 成本。
- 升级到 Node 24 版本的 action（`checkout@v7`、`setup-uv@v10.4.2`；`setup-uv` 没有浮动的 `v10` 标签，曾导致一次 CI 失败）。

### 搜索改进：从当前最优出发 · Exploit the incumbent (12-29)
- **问题**：候选分数都挤在 0.9 附近，UCB1 的探索项盖过分数差异，经常从差的候选出发。
- **做法**：70% 的时候从已采纳的最优方案爬山，30% 按 UCB1 探索。
- **结果**：`spectral_denoise`@0.975 从 4/5 种子提升到 5/5，平均 9.6 轮（原来达标的平均 21.5 轮）；`step_recovery`@0.94 保持 5/5。
- 被否决的方案：切换滤波族时随机重置该族参数（10 次只过 8 次）。

### 第二个基准 `step_recovery`（12-29）
- 分段常数信号 + 3–9 个陡峭跳变 + 漂移 + 尖峰。全局低通（傅里叶、宽 SG）会在跳变处模糊或振铃，必须找到保边滤波。
- 新增双边滤波、滑动中值滤波。私有集本身更难（连基线都掉 0.097），因此在 `protocol.md` 中预注册泛化容差 0.08。
- 结果（@0.94）：5/5 种子达标，14–56 轮；起点分 0.43。

### 扩大参数空间（12-27）
- 新增带渐变截止的傅里叶低通、通用 Savitzky-Golay（窗口 5–31、阶数 2/4/6）。旧空间天花板约 0.972。
- 结果：`spectral_denoise`@0.975 从 0/5 提升到 5/5 种子。
- 截止频率 14 时公开集 0.977、私有集 0.938 —— 典型的过拟合，正是盲测守门要拦下的情况。

### 关键 bug 修复 · Bug fixes
- **陈旧 `.pyc`**：`solver.py` 在同一秒内被改写且大小不变时，Python 会复用旧字节码，导致评测的是上一个候选、同一种子结果不可复现。改为每次直接编译源码。
- **SQLite 句柄未关闭**：`with sqlite3.connect()` 只提交不关闭，Windows 上轨迹库被锁、临时目录删不掉。改用 `contextlib.closing`。
- Windows 路径断言（`/tmp/...` 在 Windows 上变成 `\tmp\...`）导致的测试失败。

### 离线参数搜索提议器（12-27）
- 新增 `ParametricProposer`（`--mode param-search`）：不调用任何 API，在离散参数空间上做变异，由 UCB1 + Jaccard 新颖性筛选驱动。框架第一次真正"在搜索"，而不是只试几个写死的方案。

---

## v0.2.0 · 2026-12-04 → 2026-12-07
- 四模块架构（`SearchController`、`BlindVerifier`、`DualMemory`、`MetaHarness`）、`GeminiProposer`、GUARD 不回退棘轮、`spectral_denoise` 预注册基准。
- 会话隔离的 `ColabRunner`，Colab L4 单轮探测通过。
- 中英双语 README、浅色/深色 SVG 横幅与分节图（PR #1）。
