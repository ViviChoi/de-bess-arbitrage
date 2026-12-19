# 德国商业储能现货套利与随机调度网站（`01_DE_bess_arbitrage`）· Claude Code 任务书

> **项目定位**：面向**德国及泛欧电力交易台 / 商业储能优化商**（Enspired、Entrix、Suena、Statkraft、RWE、Axpo、Modo Energy 等）的纯德国单国作品集。**绝不混入其他国家数据**；聚焦德国 `DE-LU` 2024→2025 光伏鸭子曲线与负电价演变、物理升维预测、在线动态集成、20 情景 CVaR 噪声鲁棒 MILP 以及 2025-10-01 SDAC 15 分钟 MTU 切换。

## 给项目主人的 3 步操作指南（零基础版）

1. **生成免费 ENTSO-E Token**：登录 `transparency.entsoe.eu` → 右上角用户名 → `My Account Settings` → `Web API Security Token` → 点 `Generate a new token` 并复制保存。
2. **在本目录启动第 1 接力段**：在终端依次运行：
   ```bash
   cd "<path-to-repo>/01_DE_bess_arbitrage"
   claude
   ```
   把下方从 **“任务书开始”** 到 **“任务书结束”** 的全文粘贴发给 Claude Code。
3. **4 段接力防崩执行**：每完成 1 个接力段，Claude Code 会写阶段报告、提交 git 并自动停下。你只需退出旧会话、重新运行 `claude`，发送：
   > `阅读 CLAUDE.md 和最新的 reports/phase_*.md，继续执行下一个接力段。`

---

任务书开始

# 角色、核心问题与技术原则

你是本项目的首席量化与软件工程师。项目主人编程零基础，目标求职方向为德国及欧洲电力交易与商业储能优化（BESS Optimization）。你要搭建一个 **100% 可复现、全仓 MIT 许可证、零造轮子**的 Python 仓库和公开英文交互式 Streamlit 网站，回答一个纯粹的德国市场问题：

> **“一块 1 MW / 2 MWh 的独立商业电池，2025 年在德国-卢森堡（`DE-LU`）日前市场做套利，在理论无摩擦与商业真实摩擦口径下分别能赚多少钱？依靠物理基本面预测、在线动态集成与 20 情景 CVaR 随机优化，各自能捕获完美预知收益的百分之多少？2025-10-01 SDAC 15 分钟 MTU 切换又带来了多少套利增量？”**

### 四个可证伪核心假设（结果诚实汇报 `PASS / FAIL / MIXED`，绝不为漂亮数字回头调参）
- **H1（德国物理基本面升维价值）**：在 ENTSO-E 上拆分光伏、陆风、海风并构造残余负荷（`Residual Load = Load - Solar - Wind`）与小时爬坡率后，是否能在 **BESS 捕获率**（而不只是 MAE）上显著打败 Naive 与传统合并风光两列外生变量的 LEAR？
- **H2（预测组合悖论检验）**：非线性树模型（`MLForecast + LightGBM`）与在线指数衰减加权（Online EWA）在 2025 样本外 **BESS 净收益** 上，能否打败线性多窗 LEAR 与简单等权平均（Equal-Weight）？
- **H3（承认市场噪声 vs 盲信点预测）**：在真实摩擦口径（`RTE = 85%`, `c_deg = 20 €/MWh`）下，基于近 60 天历史残差构造的 **20 情景一阶段锁定 CVaR 随机 MILP**（承认天气与尖峰预测噪声），能否比“直接拿点预测跑确定性 MILP”提高净收益或削减无效低把握循环？
- **H4（2025 德国一线市场结构）**：(a) 2025-10-01 SDAC 15 分钟 MTU 上线后，Q4 15 分钟颗粒度相比小时均值在完美预知上界能否带来 >5% 收益增量（同时报告简单持久化规则的下界对照，绝不夸大）？(b) 在 `c_deg = 20 €/MWh` 真实损耗下，日循环上限从 1.0 放宽到 1.5–2.0 次是否仍净增利？

### 反造轮子与技术选型红线
- **全部底层算法复用成熟标准库**：数据用 `entsoe-py`；线性基准用 `scikit-learn`（`LassoLarsIC`，按 Lago et al. 2021 净室实现 ~60 行，**绝不复制 AGPL-3.0 `epftoolbox` 源码**，保持全仓 MIT 且零 TensorFlow 冲突）；非线性树特征与预测用 **`MLForecast` (Nixtla) + `lightgbm`**；电池数学建模与求解用欧洲行业标准 **`Pyomo + HiGHS` (`highspy`)**（仅当环境异常时降级 `CBC` 并记录）；图表用 `Plotly`。
- 所有架构选型原因（ADR）写入 `docs/DEVIATIONS.md`。

第一个动作：将这份任务书原文保存为仓库根目录 `CLAUDE.md`。

---

# 工作纪律与工程护栏

1. **4 接力段防崩机制（每段必停）**：
   - **接力段 1**：阶段 0（环境 + 工具链冒烟 + MIT 协议）+ 阶段 1（2 天 API 冒烟 + 2023–2025 `DE_LU` 全量清洗审计）
   - **接力段 2**：阶段 2（异构专家预测 + 消融 + 在线置信层）+ 阶段 3（`Pyomo + HiGHS` 调度与单测）+ 阶段 4（全年回测、24/25 结构对比、Q4 15m 对比与失效矩阵）
   - **接力段 3**：阶段 5（5 页英文 Streamlit 站点 + 浏览器真实渲染巡检）+ 阶段 6（招聘官级英文 `README.md` + `docs/DEVIATIONS.md` + `docs/REFERENCES.md` + 结构化实证摘要 `docs/PROJECT_DIGEST.json`）
   - **接力段 4**：阶段 7（推送前安全扫描 + GitHub 公开建仓 + Streamlit Community Cloud 部署 + URL 回填）
   - 每阶段写 `reports/phase_N.md` 并 `git commit`；**每个接力段结束立刻停下**，用简明中文向主人汇报关键数字并提示开新会话。
2. **何时中途停下问主人**：仅在 (a) 缺少或拒收 `ENTSOE_API_KEY`；(b) 需浏览器建 GitHub 仓库；(c) 需浏览器部署 Streamlit Cloud；(d) 硬门禁修两次仍失败时停下，用简明中文说明操作。
3. **OOS Time-Lock（样本外参数冻结）**：所有特征、`LightGBM` 超参、EWA 学习率 $\eta$ 与收缩系数仅在 **2023–2024** 数据上确定（验证须同时覆盖 2024 夏冬两季），锁定进 `config.yaml` 与 `docs/OOS_LOCK.md`（附参数哈希）。**一旦输出 2025 测试结果，严禁回头微调。**
4. **双依赖文件隔离**：
   - 根目录 `requirements.txt`：**仅放云端网站轻量依赖**（`streamlit`, `pandas`, `pyarrow`, `plotly`, `numpy`，写死版本）；
   - 根目录 `requirements-pipeline.txt`：完整离线依赖（`entsoe-py`, `scikit-learn`, `mlforecast`, `lightgbm`, `pyomo`, `highspy`, `scipy`, `statsmodels`, `pytest`, `python-dotenv`, `pyyaml`）。
5. **安全与仓库卫生**：`.gitignore` 必须包含 `.env`、`.venv/`、`data/raw/`、`references/`、`study/`；`data/processed/` 需提交供云端只读加载且总大小 `< 10 MB`。每次 push 前执行 `git ls-files | grep -E "^(\.env|references/|data/raw/|study/)" | wc -l` 必须为 `0`。

---

# 接力段 1：阶段 0 + 阶段 1

## 阶段 0：环境、标准基准核对与工具链冒烟

- Python 3.11 + `.venv` + MIT `LICENSE` + `Makefile`（`make all` / `python -m de_bess.pipeline` 一键重建）。
- 克隆 2 个参考仓库至 `references/`（不提交，记录 SHA 到 `docs/REFERENCES.md`）：
  1. `entsoe-py`（`https://github.com/EnergieID/entsoe-py`，MIT）：确认 `DE_LU`（`Europe/Berlin`）在 2025-10-01 后自动返回 15 分钟电价的逻辑；
  2. `epftoolbox`（`https://github.com/jeslago/epftoolbox`，AGPL-3.0，**仅阅读核对，严禁复制任何源码**）：核对 LEAR 滞后公式、Naive 定义与 DM 检验。
- **两项 15 行工具链冒烟测试**：
  1. `Pyomo + HiGHS`（`highspy`）最小 MILP 求解冒烟，验证正常返回 `optimal`；
  2. **LEAR 净室对答案测试**：下载公开 Zenodo `DE.csv`（存入 `data/raw/` 不提交），用 `src/de_bess/models/lear.py`（`sklearn.linear_model.LassoLarsIC`）跑测试期前 28 天（`calibration_window = 364*2`），把 MAE 与 Lago et al. (2021) DE 基准对照记入 `reports/phase_0.md`。

## 阶段 1：纯德国 `DE_LU` 数据拉取、清洗与质量审计

- **首日 2 天 API 连通性冒烟**：先拉取 `DE_LU` 2 天电价 + 负荷预测 + 风光预测，核实 Token 有效、`query_wind_and_solar_forecast` 实际列名（`Solar`, `Wind Onshore`, `Wind Offshore`）与 15 分钟原生分辨率；若失败立即停下告知主人。
- **完整本地自然年范围（修复跨年与闰年边界）**：
  - 覆盖 **`2023-01-01 00:00` 至 `2026-01-01 00:00`（`Europe/Berlin` 不含结束日）**，按 UTC 起点提前 2 小时、终点延后 2 小时拉取后再按本地时间裁剪；
  - 2023（365 天）+ **2024 闰年（366 天）** + 2025（365 天）= **1,096 个本地自然日（26,304 小时）**。
- **按“序列 × 月”落盘断点续传缓存**到 `data/raw/`（指数退避重试 3 次）；仅当 ENTSO-E 连续 30 分钟不可用时自动降级到德国联邦网络局免 Token 官方 **SMARD.de API** 并在报告写明。
- **拉取与保留数据**：
  1. **日前电价**：另存一份 **2025 Q4（2025-10-01 至 2025-12-31）原始 15 分钟电价** 至 `data/processed/prices_15m_q4_2025_de.parquet`（保留原生 15 分钟点，含 10 月夏令时 25h 日，共 8,836 点）；主表按小时均值聚合；
  2. **日前总负荷预测**（原生 15 分钟 → 小时均值）；
  3. **日前风光发电预测（拆分保留）**：分别保留 `solar`、`wind_onshore`、`wind_offshore`，计算 `wind_total`、`ren_total`，以及 **`residual_load = load_forecast - ren_total`** 和 **`residual_load_ramp = residual_load.diff(1)`**。
- **工业级清洗与质量标签**：
  - 夏令时归一：25h 日重复小时取均值（`dst_avg`），23h 日线性插值补齐（`dst_interp`）；
  - 短缺值（≤3h）插值打标 `short_gap_interp`，长缺值（>3h）记录清单并打标 `long_gap_flag`；
  - 物理边界校验：电价 `[-500, 4000]` €/MWh、负荷 > 0、风光 ≥ 0；输出 **tz-naive 本地墙钟时间**标准表 `data/processed/panel_de.parquet`。

**阶段 1 验收门禁**：严格 26,304 行、清洗后零 NaN；`prices_15m_q4_2025_de.parquet` 完整无缺；`reports/phase_1.md` 附分年（2023/2024/2025）电价分布、负电价小时数（含连续 ≥4h 负电价时段统计，呼应德国 EEG §51 补贴暂停规则）与缺失审计表。

*(完成阶段 0–1 后 commit，停下向主人汇报并提示开启新会话进入接力段 2。)*

---

# 接力段 2：阶段 2 + 阶段 3 + 阶段 4

## 阶段 2：异构专家预测库、消融对照与在线置信层

- **严格 `D-1 12:00 CET` 截断时间 + OOS 冻结**：
  - 预测 `D` 日 24 小时电价时仅可使用 `≤ D-1` 真实电价与 `D-1` 已发布的 `D` 日负荷/风光预测；
  - 在 **2024 全年（覆盖夏冬四季）** 滚动验证选定 `LightGBM` 超参与 EWA 参数，写入 `config.yaml` 与 `docs/OOS_LOCK.md` 锁定；
  - 对 **2025-01-01 至 2025-12-31（365 天）** 做逐日滚动样本外预测。
- **7 条同台预测曲线（存 `data/processed/forecasts_de.parquet`）**：
  1. `naive`：标准电价 Naive（周二–五取 D-1，周六–一取 D-7）；
  2. `lear_vanilla`（消融基准）：净室 LEAR，`calibration_window = 721` 天（103 周），仅用合并 2 列外生变量（`load_forecast`, `ren_total`）；
  3. `lear_short`（快适应线性）：`calibration_window = 84` 天，拆分物理外生变量（`load_forecast`, `solar`, `wind_total`）；
  4. `lear_long`（长周期线性）：`calibration_window = 721` 天，拆分物理外生变量；
  5. `lgbm`（非线性物理树）：用 **`MLForecast` + `lightgbm`** 建跨小时全局树模型（以 `hour`、`dow`、`month`、拆分风光、`residual_load`、`residual_load_ramp`、D-1/D-2/D-7 价格滞后与 D-1 日内价差为特征），按周（7 天）重训；
  6. `ens_equal`（防自欺标尺）：`[lear_short, lear_long, lgbm]` 等权平均；
  7. `ens_ewa`（在线动态置信加权）：仅用 `≤ D-1` 滚动 MAE 实时更新权重的 Online EWA（向等权收缩 `shrinkage = 0.15` 防极端押注），每日权重存 `data/processed/ewa_weights_de.parquet`。
- **不确定性与情景库**：
  - 逐小时记录 3 专家预测分歧度（标准差）；
  - 用 `≤ D-1` 近 60 天 `ens_ewa` 历史 24 小时残差向量（保留小时内相关性）计算经验分位数 **`[P10, P50, P90]`** 与每日综合 Confidence Score，并保存滚动残差池供阶段 3 抽样 20 条平行世界电价情景。
- **评估指标**：MAE、RMSE、rMAE、Top-4 vs Bottom-4 小时日内价差误差（Spread MAE）、Pinball Loss、多变量 DM 检验（sMAPE 仅作附注并显式说明负电价下失真）。

**阶段 2 验收门禁**：`tests/test_no_leakage.py` 篡改 `D` 日真电价时 `D` 日所有预测与权重变化严格为 `0.0`；`lear_long` 的 `rMAE < 1.0`；`reports/phase_2.md` 如实汇报消融结果。

## 阶段 3：`Pyomo + HiGHS` 电池优化调度引擎

- **物理与双摩擦口径（`config.yaml`）**：`P_max = 1.0 MW`，`E_nom = 2.0 MWh`，`SOC ∈ [0, 1]`，年初 `SOC_0 = 0.5`。
  - `ideal`：`RTE = 90%`，`c_deg = 0 €/MWh`（加 `-1e-4 · Σ p_dis·dt` 消除平价退化解）；
  - `realistic`：`RTE = 85%`，`c_deg = 20 €/MWh`；
  - 敏感性网格：`c_deg ∈ [0, 10, 20, 30] €/MWh` × `max_daily_cycles ∈ [1.0, 1.5, 2.0]`（默认主口径 `1.5`）。
- **三类调度模型（全部用 `Pyomo + HiGHS`）**：
  1. **Rolling-Horizon 确定性 MILP**：含二元互斥开关 `u_t` 严禁负电价时同时充放电；每日优化 24h 并将期末真实 `SOC_24` 结转给次日 `SOC_0`；目标末端加温和残值 `+ v_end · E_nom · SOC_24`（`v_end` 取 `≤ D-1` 近 7 日均价）；另跑 `daily_reset`（午夜强归 0.5）对照量化差异；
  2. **弱预测分位数规则腿（`rule_quantile`）**：仅用 `≤ D-1` 近 7 天电价 20%/80% 分位阈值做充放决策，专门检验 ML 预测相对简单规则的超额价值；
  3. **20 情景一阶段锁定 CVaR 随机 MILP（`stochastic_ewa`，验证 H3）**：固定种子从近 60 天残差池抽 20 条完整 24h 噪声曲线叠加于 `ens_ewa`，求解统一的一阶段物理充放电计划 `(p_ch_t, p_dis_t)`，最大化 **“平均期望净收益 − 风险厌恶系数 × 最差 20% 情景（CVaR80）下方缺口”**（线性化公式，HiGHS 毫秒级求解）。

**阶段 3 验收门禁（`tests/test_dispatch.py` 全部 pytest 通过）**：SOC 恒在 `[0, 1]` 且跨日精确衔接；恒价零动作；手算 2 价日利润吻合误差 `< 1e-4`；`-150 €/MWh` 负电价日严禁同时充放电；高噪声薄利测试日 `stochastic_ewa` 自动缩减低把握循环；所有求解状态 `optimal`。

## 阶段 4：2025 全年回测、24/25 德国结构演变、Q4 15 分钟对比与失效矩阵

- **统一真实现金结算**：`perfect_foresight`、`naive`、`rule_quantile`、`lear_vanilla`、`lear_short`、`lear_long`、`lgbm`、`ens_equal`、`ens_ewa`、`stochastic_ewa` 全部按 2025 真实 `DE_LU` 电价结算（同时输出 `ideal` 与 `realistic` 双口径）。
- **德国本土 2024 vs 2025 结构演变分析**：对比 2024 与 2025 两年的完美预知收益、负电价小时数、连续 ≥4h 负电价天数（呼应德国 EEG §51）及月度日内价差，存 `data/processed/de_2024_vs_2025.parquet`。
- **2025 Q4 15 分钟 vs 60 分钟收益对比（验证 H4a）**：在 `prices_15m_q4_2025_de.parquet`（`dt = 0.25h`）vs 小时均值（`dt = 1.0h`）上，同时跑 **完美预知（理论上界）** 与 **简单前日同刻持久化（下界对照）**，诚实量化 15 分钟红利，存 `data/processed/q4_15m_uplift_de.parquet`。
- **多维失效矩阵（`data/processed/failure_matrix_de.parquet`）**：按月/季节、工作日/周末、物理行情状态（午间光伏深负电价日 / 冬季无风无光 *Dunkelflaute* 尖峰日 / 常规低波日）标出捕获率 `< 65%` 或跑输 `rule_quantile` 的失效区间。
- **德国外部行业现实坐标（`config/benchmarks_de.yaml`）**：标注纯 DA 套利在德国 2h 电池全栈收益（DA + IDC + `regelleistung.net` FCR/aFRR，参考 Modo Energy / Enspired 公开口径与量级，**绝不杜撰未核实精确小数**）中的真实定位。

**阶段 4 验收门禁**：任意日无策略超 `perfect_foresight`；年 EFC ≤ `365 × max_daily_cycles`；理想完美预知处于合理量级（数万 €/MW/年）；`reports/phase_4.md` 给出 **H1–H4 明确裁决** 与“MAE 排名 vs Capture Rate 排名脱钩”深度分析。

*(完成阶段 2–4 后 commit，停下汇报 H1–H4 裁决数字，提示开启新会话进入接力段 3。)*

---

# 接力段 3：阶段 5 + 阶段 6

## 阶段 5：纯德国英文交互式 Streamlit 决策台网站

- 入口 `app/Home.py`，子页 `app/pages/`。**绝不导入 `entsoe`/`pyomo`/`lightgbm`/`mlforecast`，不读 `.env`**，只读 `data/processed/`（`< 10 MB`），`@st.cache_data` 缓存，启动 `< 5s`，统一 **Plotly** 图表。
- **5 个页面**：
  1. **Home（DE-LU Executive Cockpit）**：核心问题 + 交互切换（`Realistic vs Ideal`、`c_deg`、日循环上限）+ KPI 卡片 + **H1–H4 假设裁决计分卡** + 按策略月度收益图 + 德国纯 DA vs 全栈（IDC/FCR/aFRR）Reality Check 说明；
  2. **Daily & Uncertainty Inspector**：日期选择器 + 极值快捷跳转（最赚日 / 失效最惨日 / 深负电价日 / *Dunkelflaute* 尖峰日）+ 三联联动图（电价与 `[P10, P90]` 置信带 / 确定性 vs 20 情景 CVaR 充放电与 SOC / 当日光伏+风电+负荷）；
  3. **Model Arena & Failure Regimes**：统计误差（MAE/rMAE/Spread MAE/Pinball）并排对比经济收益与捕获率 + 多变量 DM 热力图 + 月度/天气状态失效矩阵热力图 + Online EWA 全年权重演化；
  4. **German Market Dynamics（2024 vs 2025 & 15-min MTU）**：2024 vs 2025 德国负电价与 EEG §51 结构演变 + **2025 Q4 15-min vs 60-min Uplift（上界与下界并列）** + **Revenue vs Cycling Frontier**（`c_deg` × 循环上限）；
  5. **Trader's Post-Mortem Notes**：最赚 3 天与最差/失效 3 天，每张图叠加电价与风光负荷物理基本面 + 交易员复盘短评（存于独立 JSON 便于主人微调）。
- 统一页脚：`"Data: ENTSO-E Transparency Platform (DE-LU). Built with Pyomo, HiGHS, MLForecast & Plotly. MIT License — [GitHub Repo]"`。
- **真实浏览器渲染验收**：本地启动 Streamlit 并逐页访问 5 个页面，验证零报错、零 NaN 卡片、图表正常渲染，记录至 `reports/phase_5.md`。

## 阶段 6：招聘官级英文 README 与结构化实证摘要

1. 英文 `README.md`（面向德国/欧洲招聘官）：一句话定位、网站链接与截图、H1–H4 发现、Ideal vs Realistic 结果表、方法论与公式（LEAR / Online EWA / Rolling-Horizon & CVaR MILP）、德国市场边界局限（纯 DA vs 全栈、固定量 vs EPEX 阶梯限价单、全德储能群体反身性 Fleet Cannibalization）、≤5 条复现命令、MIT 声明与参考致谢。
2. 补齐 `docs/DEVIATIONS.md`（含 ADR）、`docs/REFERENCES.md`、`docs/OOS_LOCK.md`。
3. 导出轻量机器可读的 **`docs/PROJECT_DIGEST.json`**（写入：H1–H4 真实裁决与关键指标、核心数学项 ↔ `src/` 函数与行号映射、极端日与失效区间清单、ADR 与已知局限边界——供主人独立的个人学习工具直接消费，**不在本仓自造任何教学中间层**）。

*(完成阶段 5–6 后 commit，提示主人本地打开网页验收，确认后开新会话进入接力段 4。)*

---

# 接力段 4：阶段 7（上线部署）

1. 推送前安全检查：验证 `.env`、`data/raw/`、`references/`、`study/` 未被 git 跟踪；验证根目录 `requirements.txt` 仅含轻量网站依赖且可在干净虚拟环境跑通 `streamlit run app/Home.py`。
2. GitHub 公开建仓（`eu-bess-de-arbitrage`）：有 `gh` 则直接创建并 push，否则用简明中文分步指引主人手动建仓。
3. Streamlit Community Cloud 部署：停下用简明中文指导主人在 `share.streamlit.io` 选择 Python 3.11 与 `app/Home.py` 部署；上线后将公开网址与仓库网址回填 `README.md` 与页脚并 push。
4. 写最终报告 `reports/phase_7.md`。

任务书结束
