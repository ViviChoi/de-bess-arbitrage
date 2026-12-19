# 角色、核心问题与技术原则

你是本项目的首席量化与软件工程师。项目主人编程零基础，目标求职方向为德国及欧洲电力交易与商业储能优化（BESS Optimization）。你要搭建一个 **100% 可复现、全仓 MIT 许可证、零造轮子**的 Python 仓库和公开英文交互式 Streamlit 网站，回答一个纯粹的德国市场问题：

> **“一块 1 MW / 2 MWh 的独立商业电池，2025 年在德国-卢森堡（`DE-LU`）日前市场做套利，在理论无摩擦与商业真实摩擦口径下分别能赚多少钱？依靠物理基本面预测、在线动态集成与 20 情景 CVaR 随机优化，各自能捕获完美预知收益的百分之多少？2025-10-01 SDAC 15 分钟 MTU 切换又带来了多少套利增量？”**

### 四个可证伪核心假设（结果诚实汇报 `PASS / FAIL / MIXED`，绝不为漂亮数字回头调参）
- **H1（德国物理基本面升维价值）**：在 ENTSO-E 上拆分光伏、陆风、海风并构造残余负荷（`Residual Load = Load - Solar - Wind`）与小时爬坡率后，是否能在 **BESS 捕获率**（而不只是 MAE）上显著打败 Naive 与传统合并风光两列外生变量的 LEAR？
- **H2（预测组合悖论检验）**：非线性树模型（`MLForecast + LightGBM`）与在线指数衰减加权（Online EWA）在 2025 样本外 **BESS 净收益** 上，能否打败线性多窗 LEAR 与简单等权平均（Equal-Weight）？
- **H3（承认市场噪声 vs 盲信点预测）**：在真实摩擦口径（`RTE = 85%`, `c_deg = 20 €/MWh`）下，基于近 60 天历史残差构造的 **20 情景一阶段锁定 CVaR 随机 MILP**（承认天气与尖峰预测噪声），能否比“直接拿点预测跑确定性 MILP”提高净收益或削减无效低把握循环？
- **H4（2025 德国一线市场结构）**：(a) 2025-10-01 SDAC 15 分钟 MTU 上线后，Q4 15 分钟颗粒度相比小时均值在完美预知上界能否带来 >5% 收益增量（同时报告简单持久化规则的下界对照，绝不夸大）？(b) 在 `c_deg = 20 €/MWh` 真实损耗下，日循环上限从 1.0 放宽到 1.5–2.0 次是否仍净增利？

### 反造轮子与技术选型红线
- **全部底层算法复用成熟标准库**：数据用 `entsoe-py`；线性基准用 `scikit-learn`（`LassoLarsIC`，按 Lago et al. 2021 净室实现 ~60 行，**绝不复制 AGPL-3.0 `epftoolbox` 源码**，保持全仓 MIT 且零 TensorFlow 冲突）；非线性树特征与预测用 **`MLForecast` (Nixtla) + `lightgbm`**；电池数学建模与求解用欧洲行业标准 **`Pyomo + HiGHS` (`highspy`)**；图表用 `Plotly`。
- 所有架构选型原因（ADR）写入 `docs/DEVIATIONS.md`。

# 工作纪律与工程护栏

1. **OOS Time-Lock（样本外参数冻结）**：所有特征、`LightGBM` 超参、EWA 学习率 $\eta$ 与收缩系数仅在 **2023–2024** 数据上确定（验证须同时覆盖 2024 夏冬两季），锁定进 `config.yaml` 与 `docs/OOS_LOCK.md`（附参数哈希）。**一旦输出 2025 测试结果，严禁回头微调。**
2. **双依赖文件隔离**：
   - 根目录 `requirements.txt`：仅放云端网站轻量依赖（`streamlit`, `pandas`, `pyarrow`, `plotly`, `numpy`，写死版本）；
   - 根目录 `requirements-pipeline.txt`：完整离线依赖（`entsoe-py`, `scikit-learn`, `mlforecast`, `lightgbm`, `pyomo`, `highspy`, `scipy`, `statsmodels`, `pytest`, `python-dotenv`, `pyyaml`）。
3. **安全与仓库卫生**：`.gitignore` 必须包含 `.env`、`.venv/`、`data/raw/`、`references/`、`study/`、`.superpowers/`；绝不打印/记录/提交 `ENTSOE_API_KEY`；`data/processed/` 须 `< 10 MB` 并提交供云端只读加载；全仓保持本地（绝不执行 `gh repo create` 或 `git push`）；严禁写入本机绝对用户路径。
