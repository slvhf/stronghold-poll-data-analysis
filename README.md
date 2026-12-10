# 明日方舟《卫戍协议：规程》商店刷新与碰牌机制实证数据与统计检验

本仓库公开《明日方舟》三期「卫戍协议：规程」（`act3autochess-v3_1` & `act3autochess-v3_1_1`）四人终极模拟商店刷新、装备池与碰牌三选一机制研究的**全部清洗后结构化数据、全量发现清单（保留 BV 号与来源）、视频信息提取与清洗流水线代码，以及基于公开清洗表的统计假设检验脚本与结果**（公开清洗表支持第四节所列主检验及专项离线重算；逐帧快照购买 QC 提供原始脚本与结果 JSON，重跑另需原始逐帧快照）。

---

## 一、数据来源、隐私与移除声明（Data Source & Takedown Notice）

1. **不含原始音视频与图像**：本仓库**不分发、不存储**任何 B 站原始视频（`.mp4`）、音频、弹幕或游戏画面截图；仓库中仅包含公开投稿的基础元信息（BV 号、分 P、链接、UP 主昵称、投稿时间、时长）以及经自动 OCR 提取后的**纯文本/数值型商店刷新统计记录**。
2. **数据来源与致谢**：所有样本均源自 Bilibili 公开投稿的三期《卫戍协议：规程》四人终极模拟实战录屏，数据表中完整保留了每条样本对应的 `bvid`、`page`、`url` 与 `uploader`，以便公开溯源与独立复核。
3. **移除请求（Takedown / Opt-out）**：如果您是相关视频的创作者（UP 主），基于**著作权、个人意愿或隐私考量**不希望自己的公开视频元信息或衍生统计样本被本仓库收录，请直接在本仓库提交 [GitHub Issue](https://github.com/slvhf/stronghold-poll-data-analysis/issues) 或通过 GitHub 联系维护者（注明对应 BV 号或 UP 主昵称）。我们将在核实后从维护中的清单、衍生表与后续发布中移除对应记录、更新受影响的统计结果并列明版本说明（注：既有第三方克隆或镜像副本不在维护者控制范围内）。
4. **游戏数据归属**：`data/game_spec/` 中的静态卡池参数仅用于开源统计复现；《明日方舟》及其相关素材之知识产权归鹰角网络（Hypergryph）所有。

---

## 二、样本规模、采集漏斗与时间分布

### 1. 采集与质检漏斗（全三期四人终极模拟）
全流程共在 Bilibili 发现 **`2,110` 条**三期单局/合集/多局录屏分 P 条目（覆盖 **`1,314` 个独立 BV 号、`479` 位 UP 主、总时长 `2,162.7` 小时**，不含一期/二期录播，自动排除单人/绝境/纯剪辑与烧录弹幕版）：

| 漏斗阶段 | 数量 | 说明 |
| --- | ---: | --- |
| 全量发现候选 (`data/discovery/discovered_vods_2110.csv`) | **2,110 条分 P** | 1,314 BV / 479 UP / 2,162.7 小时 |
| ├ 质检淘汰 (`done_rejected`) | 950 条 | 主因：布局校准失败/遮挡 563、无法确认终极四人 143、槽位识别率不足 123、店级/槽数不一致 67、刷新数过少 39、阶数徽标不一致 15 |
| ├ 熔断跳过坏布局主播 (`done_skipped_bad_uploader`) | 127 条 | 同主播多次坏布局/严重遮挡后自动跳过 |
| └ 下载/提取失败 (`failed_dl` / `failed_extract`) | 24 条 | 21 下载失败 + 3 提取失败 |
| **质检通过 (`done_accepted`, `matches_summary.csv`)** | **1,009 条分 P** | 622 BV / 189 UP / 1,004.0 小时；含 `720p` 528 条、`480p` 481 条；原始行 77,785 / 去重转换 77,556 |
| **有效干净刷新视频 (`rolls_raw_clean.parquet`)** | **951 条分 P** | 576 BV / **175 UP** / 954.0 小时（另有 58 条过审视频因全片回合数字 HUD 未能识别被清洗滤除） |
| **多局录播自动切分后 (`split_multimatch_vods`)** | **1,074 个对局段** | 自动将 102 个多局长录播按持续重置切分为作为聚类单元的重建对局段（已修复单帧 OCR 误读导致的虚假 1 刷切片） |
| **核心结构化观测总量** | **71,987 次干净刷新** | **330,177 次干员抽卡** · **68,639 次有效装备抽卡** · **15,867 原始 / 8,437 严格去重有效碰牌三选一** |

### 2. 时间分布（`2026-11-09` 至 `2026-12-09`，共 31 天）
所有样本的 `upload_date` 与分 P 实际投稿时间 `part_date` 均严格覆盖三期开服至采集截止日的 **31 天**：

| 划分口径 | 时段 / 版本 | 发现视频 | 过审视频 | 有效视频 | 切分局段 | 干净刷新 | 刷新占比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **按 `clean_dataset.py` 实际游戏版本 (`patch_era`)** | `v3_1_pre1202`（12-02 改版前） | — | 702 | 657 | 728 | 44,937 | **62.4%** |
| | `v3_1_1_post1202`（12-02 改版后） | — | 307 | 294 | 346 | 27,050 | **37.6%** |
| **按上传自然日 (`upload_date`)** | `11-09 ~ 11-15`（第 1 周） | 593 | 258 | 234 | — | 14,811 | 20.6% |
| | `11-16 ~ 11-22`（第 2 周） | 438 | 258 | 247 | — | 15,486 | 21.5% |
| | `11-23 ~ 11-29`（第 3 周） | 300 | 106 | 97 | — | 7,402 | 10.3% |
| | `11-30 ~ 12-01`（改版前两日） | 125 | 50 | 49 | — | 3,920 | 5.4% |
| | `12-02 ~ 12-09`（2.8.01 改版后） | 654 | 337 | 324 | — | 30,368 | 42.2% |

> 注：`clean_dataset.py` 对 `12-02 ~ 12-09` 补传但局内 OCR 检出改版前专属干员（如 `乌有`、`矩`）的 30 条录播自动修正归入 `v3_1_pre1202`。

---

## 三、仓库目录与文件说明

```text
.
├── README.md
├── LICENSE                                         # 代码 MIT / 数据与文档 CC-BY-4.0
├── requirements.txt
├── data/
│   ├── dataset_mega_v3/                            # 清洗后最终结构化数据集（14.7 MB）
│   │   ├── rolls_raw_clean.parquet                 # 71,987 次干净刷新主表（103 列，含各类混淆源标记）
│   │   ├── card_draws_clean.parquet                # 330,177 次干员卡槽明细表
│   │   ├── all_transitions_clean.parquet           # 77,556 次去重界面转换表（覆盖全部 1,009 过审视频）
│   │   ├── reward_offers_clean.parquet             # 15,867 条碰牌三选一弹窗原始表
│   │   ├── purchases_clean.parquet                 # 34,417 条确认页内干员购买事件表（覆盖 951 有效录像）
│   │   ├── matches_summary.csv                     # 1,009 过审录像元数据与质检汇总（含 BV、UP、日期）
│   │   └── cleaning_report.json                    # 清洗报告与理论基线核对摘要
│   ├── discovery/
│   │   └── discovered_vods_2110.csv                # 全量 2,110 条发现录像清单、来源链接与质检/淘汰状态
│   └── game_spec/
│       ├── v3_1_1_shop_spec.json                   # 商店规格汇总
│       ├── act3autochess-v3_1/                     # 12-02 改版前静态卡池表 (config/bonds/chess/items/bands)
│       └── act3autochess-v3_1_1/                   # 12-02 改版后静态卡池表 (config/bonds/chess/items/bands)
├── scripts/
│   ├── pipeline/                                   # 视频发现、OCR 提取、调度清洗、多视角检测与测试源码
│   │   ├── discover_vods.py                        # Wave 1 发现脚本
│   │   ├── discover_wave2.py                       # Wave 2 补扫与长录播发现
│   │   ├── discover_s3_v31.py                      # 三期改版前全量发现脚本
│   │   ├── extract_shop_rolls.py                   # RapidOCR 商店刷新提取引擎（初版）
│   │   ├── extract_shop_rolls_fast.py              # RapidOCR 商店刷新提取引擎（加速生产版，含补位干员盟约区分）
│   │   ├── extract_rewards_clean_v3.py             # 碰牌三选一弹窗提取脚本
│   │   ├── run_pipeline.py                         # 自适应 480p/720p 多进程调度与主播画像缓存
│   │   ├── recover_abyss_2f.py                     # 离线关键帧模式复核回收脚本
│   │   ├── clean_dataset.py                        # 双版本清洗、混淆源显式分层与质检导出
│   │   ├── theoretical_baseline.py                 # 官方 copyWeighted 理论基线计算器
│   │   ├── analyze_hud_multipov.py                 # 侧边栏头像/多视角同房检测脚本
│   │   └── test_pipeline_and_cleaner.py            # 清洗与提取回归测试
│   ├── analysis/                                   # 正式统计假设检验、V5 全套审计与过往购买/对子卡听源码
│   │   ├── hypothesis_tests_video.py               # 主假设检验引擎（PC1–PC4 + H1–H4 + 25,000 次蒙特卡洛）
│   │   ├── compute_contest_cost.py                 # 官方 732 份 6 本装备池审计 + 1~4 人抢牌刷新成本仿真
│   │   ├── compute_near20_curve.py                 # 1~20 抽累计独立干员种数曲线（无过滤主口径 + 敏感性对照）
│   │   ├── compute_comment_tests.py                # 社区质疑专项检验（早中晚回合、短回合、PRNG 阶位反转、各阶实测表）
│   │   ├── analyze_purchases_fresh_vs_stale.py     # 基于 purchases_clean.parquet 按刚买(dr≤1)/久买(dr≥4)分层、各比未买(k=0)对子卡听检验
│   │   ├── run_pair_hold_analysis.py               # 快照级对子卡听与购买质检完整分析脚本
│   │   ├── audit_p_lt_005.py                       # 旧五份结果选定探索性字段名义 p 值清单与专项核查（含按局聚类离散度与按页配对末槽检验）
│   │   ├── audited_exclusions.py                   # 共享原片核验 6 页非普通刷新 clean_roll_id 清单（供 compute_excl1_6x6 / compute_near20_curve / compute_n_roll_x_prob / check_single_rnd_n10 / analyze_purchases_fresh_vs_stale 及 audit_p_lt_005 规范专项分支〔分阶排一、同页重数、末槽、近20刷〕剔除；audit_p_lt_005 中 378fb93 历史残差诊断块另保原基线口径未追加6页ID剔除）
│   │   ├── compute_excl1_6x6.py                    # 6×6 商店/阶位参考检验矩阵（含整局联合 Bootstrap 与 Holm 校正）
│   │   ├── compute_n_roll_x_prob.py                # 按时间相邻的 10/20 个合格刷新页出 x 次分布（各序列等权、按局聚类 SE，含单回合子表）
│   │   └── check_single_rnd_n10.py                 # 重建单回合 10 合格刷新页分布专项模块（由上脚本自动调用）
│   └── astra_archive/                              # 早期一/二期 Astra 独立验证脚本归档
│       ├── astra_analysis.py
│       ├── astra_mega_cardwave.py
│       ├── astra_mega_verify.py
│       ├── astra_shop_events.py
│       └── astra_shop_pool.py
├── results/                                        # 由 scripts/analysis/* 生成的全部结构化统计结果与审计报告
│   ├── video_stats_bundle.json                     # 全三期主检验完整 JSON
│   ├── statistical_audit_appendix.md               # 全三期主检验摘要附录
│   ├── video_stats_bundle_post1202.json            # 12-02 改版后纯 v3.1.1 子集敏感性检验 JSON
│   ├── statistical_audit_appendix_post1202.md      # 12-02 改版后纯 v3.1.1 摘要附录
│   ├── contest_cost_v311.json                      # 6 本装备池 (732 份) 全空率表 + 1~4 人抢牌成本
│   ├── near20_curve.json                           # 1~20 刷累计种数曲线数据
│   ├── comment_challenge_checks.json               # 全三期社区质疑专项检验结果（注：同页重数含待复核候选，核验后见 v5_canonical_p_audit.json）
│   ├── comment_challenge_checks_post1202.json      # 12-02 改版后社区质疑专项检验结果（同上）
│   ├── purchases_fresh_vs_stale.json               # 公开购买表（34,417 原始行→34,399 对齐非 DIY 购买；按刚买 dr≤1 / 久买 dr≥4 分层，各比未买 k=0）结果
│   ├── pair_hold_purchase_test.json                # 独立逐帧快照 QC 购买检验结果（33,628 次接受购买，需原始 snapshots.jsonl 重跑）
│   ├── v5_canonical_p_audit.json                   # 旧五份结果选定探索性字段名义 p 值清单与 V5 专项核查 JSON（不含阳性对照/top5/同槽诊断/TOST）
│   ├── v5_p_lt_005_report.md                       # 旧五份结果选定探索性字段名义 p 值清单与 V5 专项核查中文报告
│   ├── excl1_matrix_6x6.json                       # 6×6 参考检验矩阵（含整局联合 Bootstrap、Holm 校正与 H4 T6 描述性参考）
│   └── n_roll_x_prob.json                          # 10/20 个合格刷新页出 x 次分布实测与理论（各合格序列等权、按局聚类 SE，含单回合子表）
└── docs/                                           # V5 视频逐字稿与分镜脚本
    └── script_storyboard_v5.md                     # V5 16 幕口播逐字稿与分镜脚本
```

---

## 四、可复现层次与复算命令

所有核心检验与绝大多数专项结果均可直接基于本仓库 `data/` 下的清洗表离线复算（Python 3.10+，无需原始视频）；唯独 `results/pair_hold_purchase_test.json`（逐帧快照级 33,628 次购买质检）依赖未随清洗包分发的逐帧 `*.snapshots.jsonl`，在本仓库中提供原始脚本（`run_pair_hold_analysis.py`）与结果 JSON 供核对。

```bash
pip install -r requirements.txt

# 1. 主假设检验（全三期合并 & 12-02 改版后子集敏感性分析）-> video_stats_bundle*.json, statistical_audit_appendix*.md
python scripts/analysis/hypothesis_tests_video.py --era all
python scripts/analysis/hypothesis_tests_video.py --era post1202

# 2. 官方 6 本装备池 (732 份) 审计与 1~4 人同流派抢牌成本仿真 -> contest_cost_v311.json
python scripts/analysis/compute_contest_cost.py

# 3. 1~20 刷累计独立干员种数曲线 -> near20_curve.json
python scripts/analysis/compute_near20_curve.py

# 4. 社区常见质疑专项检验（全三期 & 12-02 改版后）-> comment_challenge_checks*.json
python scripts/analysis/compute_comment_tests.py --era all --out-path results/comment_challenge_checks.json
python scripts/analysis/compute_comment_tests.py --era post1202 --out-path results/comment_challenge_checks_post1202.json

# 5. 34,417 次公开购买表：按刚买(dr≤1)/久买(dr≥4)分层、各比未买(k=0)对子卡听检验 -> purchases_fresh_vs_stale.json
python scripts/analysis/analyze_purchases_fresh_vs_stale.py

# 6. V5 规范法医审计、6×6 参考检验矩阵、10/20 合格页出 x 次分布 -> v5_canonical_p_audit.json, excl1_matrix_6x6.json, n_roll_x_prob.json
python scripts/analysis/audit_p_lt_005.py
python scripts/analysis/compute_excl1_6x6.py
python scripts/analysis/compute_n_roll_x_prob.py
```

---

## 五、核心统计检验结果速览（全三期 ALL vs 12-02 改版后子集 POST-12.2）

> **统计推断方法与抽样说明**（各模块对应精确方法，并非全库统一单一种方法）：本样本来自公开 B 站投稿录屏的便利抽样（951 期有效分 P 来自 175 位 UP 主），统计区间以自动切分后的重建对局段为工作独立聚类单元（未计同 UP 或同场残余相关；主率差与均值差 H1–H4 取解析聚类稳健 SE 与整局 Bootstrap SE〔主合并 `2,000` 次、分层内 `500` 次〕之较大者构造 Wald 检验、双单侧等效性检验 TOST `±0.25 pp` 与正向半正态贝叶斯因子 `BF₀₁+`, `τ = 0.50 pp`）；社区专项检验（`compute_comment_tests.py`）重抽 `1,000` 次；公开购买分层检验（`analyze_purchases_fresh_vs_stale.py`）重抽 `300` 次；6×6 矩阵联合检验采用 `500` 次整局联合 Bootstrap；10/20 合格页分布（`compute_n_roll_x_prob.py`）的入组门槛为不限回合十刷 `≥15` 页、二十刷 `≥25` 页、重建单回合十刷 `≥14` 页，对各合格序列等权（序列内平均窗口）并按对局段聚类计算 SE；1~20 刷累计曲线（`near20_curve.json`）的 `k` 为合格 `≥20` 页窗口的前 `k` 页；末槽对比（`audit_p_lt_005.py`）采用按页配对、按局聚类 SE；PC4 奇迹采用 Fisher 精确检验；H3 多回合离散度采用块间配对及按局聚类 t 检验；H2 卡对采用 Ban 分层 CMH 渐近检验 + BH-FDR。注：`POST-12.2`（346 局段）包含于 `ALL`（1,074 局段）内，属改版后子集敏感性分析而非独立新样本。

| 检验项 | 全三期合并 (`ALL`, 1,074 局段) | 12-02 改版后子集 (`POST-12.2`, 346 局段) |
| --- | --- | --- |
| **PC1 控 Ban 前后（5 本 3~4 阶，每 5 槽期望张数差）** | 未控 每 5 槽 `+0.0485` 张（单槽 `+0.97 pp`, `p=1.26e-58`）→ 控大盟约缩小至 **`+0.0006` 张 (`p=0.874`, 未检出显著偏离零)** | 未控 每 5 槽 `+0.0504` 张（单槽 `+1.01 pp`, `p=8.54e-17`）→ 控大盟约缩小至 **`+0.0031` 张 (`p=0.660`, 未检出显著偏离零)** |
| **PC3 4 阶装备单人配置上限 6 vs 8（四人池 12 vs 16 份，理论比 0.750）** | 实测比 **`0.761`** (`p = 3.32e-48`) | 实测比 **`0.780`** (`p = 7.63e-17`) |
| **PC4 奇迹 ≥100 末槽同阶（主动/免费/回合始）** | `82.2% / 97.7% / 70.1%` vs 基线 `18.2% / 20.9% / 19.5%` | `84.7% / 99.0% / 67.1%` vs 基线 `19.3% / 20.7% / 17.2%` |
| **H1 短期牌浪：Lag-1 跨槽（同重建回合去趋势）** | `-0.053 pp [-0.103, -0.004]`, `p=0.037`（主力 5 本 `-0.000 pp, p=0.998`）, `TOST=8.92e-15`, `BF₀₁+=59.9×` | `-0.062 pp [-0.149, +0.023]`, `p=0.164`, `TOST=1.02e-05`, `BF₀₁+=26.2×` |
| **H1 短期牌浪：Lag-1~3 合并（同重建回合）** | **`+0.001 pp [-0.023, +0.025]`**, `p=0.941`, `TOST=2.96e-87`, `BF₀₁+=37.4×` | **`+0.022 pp [-0.024, +0.071]`**, `p=0.359`, `TOST=2.98e-21`, `BF₀₁+=8.3×` |
| **H2 同页重复 vs 精确置换** | 全部合格槽（最多 5 槽）`-0.090 pp [-0.163, -0.013]`, `p=0.023`, `TOST=2.83e-05`；仅槽 0–3 `-0.059 pp (p=0.229)` | 全部合格槽（最多 5 槽）**`+0.015 pp [-0.142, +0.184]`**, `p=0.857`, `TOST=2.38e-03`；仅槽 0–3 `+0.106 pp (p=0.260)` |
| **H2 Ban 分层全卡对伴生（BH-FDR 5%，该套 CMH+BH 筛查检出数）** | 受检 `3,493` 对，校正后 **`0` 对显著** (`min q=1.000`) | 受检 `432` 对，校正后 **`0` 对显著** (`min q=0.999`) |
| **H3 每轮个人牌包（同回合 vs 下一回合，步距 1–3）** | **`+0.046 pp [-0.043, +0.134]`**, `p=0.300`, `TOST=2.42e-06`, `BF₀₁+=3.9×` | **`+0.018 pp [-0.141, +0.169]`**, `p=0.823`, `TOST=1.75e-03`, `BF₀₁+=5.3×` |
| **H3 多回合高刷块离散度（跨回合组成波动诊断）** | `63` 块 / `61` 局：`Chi2/df = 1.0770` vs 置换 `1.0094` (`p_paired=0.0021`, `p_mc=0.0028`) | `25` 块 / `23` 局：`Chi2/df = 1.0880` vs 置换 `1.0086` (`p_paired=0.0216`, `p_mc=0.0311`) |
| **H4 碰牌三选一（同回合 vs 异回合，重建回合 + 去覆层）** | **`-0.010 pp [-0.890, +0.822]`**, `p=0.982`（未通过 ±0.25pp TOST） | **`-0.234 pp [-1.662, +1.228]`**, `p=0.755` |
| **H4 碰牌-商店跨源联动（重建回合 + 去覆层）** | `-2.164 pp [-6.221, +2.137]`, `p=0.299` | `-2.453 pp [-8.728, +3.935]`, `p=0.465` |
| **6×6 矩阵「每轮同阶屏蔽 1 名干员」（观测双版本规范化；理论取随机 5+5 Ban 等权独立重抽参考 `K_t`）** | 相对 0 双侧 `0/21` 显正；相对排一参考未校正单侧拒 `5/21`（**Holm 5% 校正 `1/21`：`L5×T2`**）；固定格权重整局联合重抽 SE + 单侧 Wald **`p = 4.48e-10`**（同局入组、两侧按各自机会加权，局权重可不同；差 `+0.0122` vs 参考 `+0.4728 pp`；T6 商店 `+5.13 pp, p_rej=0.924`） | 相对 0 双侧 `0/21` 显正；相对排一参考未校正单侧拒 `5/21`（**Holm 5% 校正 `0/21`**）；固定格权重整局联合重抽 SE + 单侧 Wald **`p = 0.000261`**（差 `-0.0040` vs 参考 `+0.4765 pp`；T6 商店 `+7.58 pp, p_rej=0.955`） |
| **社区质疑：前期 R1–R5 / 短回合 3–5D（Lag-1）** | R1–R5 **`-0.212 pp (p=0.195)`** · 短回合 **`-0.052 pp (p=0.160)`** | R1–R5 **`-0.292 pp (p=0.364)`** · 短回合 **`-0.063 pp (p=0.335)`** |
| **社区质疑：PRNG 高阶反转（`Slots 0..3` 干净槽）** | L5 **`+0.054 pp (p=0.847)`** · L6 `-0.885 pp (p=0.088)` | L5 `+0.692 pp (p=0.163)` · L6 `-0.469 pp (p=0.656)` |
| **公开购买表对子卡听（`34,417` 原始行→`34,399` 对齐购买，T1–T4，按有效回合阶段与 `dr ≤ 1` 分层相对 `k=0` 比较）** | `k=2`：`470/23,771` 卡名×槽机会，**`RR=0.9237` vs 扣池参考 `0.9333`（`-7.63% [-15.77%, +1.52%]`, `p_theo=0.8183`；剔除未知回合阶段敏感性 `RR=0.9220, p_theo=0.8039`）**；`k=1` `-6.42% (p_theo=0.2854)`；`k≥3` 刚买（均 `k=3.89`）`-16.07%` vs 实测 `k` 扣池参考 `-11.87%` (`p_theo=0.4957`)（T5–T6 样本较薄，`k≥3` 刚买 `0/216` 无法推断） | 此公开表未分期列报（全三期汇总） |
| **逐帧快照 QC 对子卡听（`33,628` 次接受购买，买二后 `≤1` 轮且 `≤15` 刷，全阶 `k=2` vs `k=0`）** | `814` 贡献局段（925 次分子命中），**`RR=0.9186 [0.865, 0.976]`** vs 扣池参考 `0.9333`（相对扣池参考 `p_theo=0.6133`；对额外压低 15% 模型单侧 `p≈2×10⁻⁶`，旧导出保留 6 位小数） | `273` 贡献局段（330 次分子命中），**`RR=0.9718 [0.864, 1.083]`** vs 扣池参考 `0.9329`（相对扣池参考 `p_theo=0.4849`；对额外压低 15% 模型单侧 `p=0.000254`） |

### 方法局限与公开前已修复的代码问题
1. **公开前修复的关键 Bug**（详见代码注释与 commit 记录）：
   - **双版本干员 ID 顺移对齐**：`v3_1` 与 `v3_1_1` 之间存在 13 个 `chess_char_*` ID 顺移错位（如 `chess_char_3_20_a` 从 `乌有` 变为 `历阵锐枪芬`）且 `v3_1` 的 `凯瑟琳`（`chess_char_3_22_a`, 1,661 次）此前被静默丢弃；现已在主脚本（`hypothesis_tests_video.py`）中按唯一干员名双版本规范化并按每局实际版本盟约表解 Ban；6×6 矩阵（`compute_excl1_6x6.py`）对观测采用同一双版本规范化，理论列以随机 5+5 Ban 的平均同阶活跃数 `K_t` 作参考（未逐局解 Ban）。
   - **修复回合号 OCR 卡死导致的跨回合塌缩（`assign_true_round_seq`）**：原表中有 `4,774` 行物理不可能的 `(round, shop_level)` 错标（如 75 局 `round == 1` 却处于 4/5/6 本）以及 `3,524` 次 `round_start` 未递增回合号导致 `16,106` 行跨 >300s 塌缩进同一回合；现已按 `round_start`（`dt ≥ 30s`）与大时间间隔启发式重建 `true_round_seq` 并将碰牌按时间戳对齐，同时对早/中/晚回合切片严格过滤物理合理回合。
   - **修复 H4 碰牌混入 `round == 0` 脏数据与「确认购买」按钮覆层**：剔除 487 条无有效回合号的碰牌记录，并过滤点击卡片时被按钮覆层遮挡读成 `'确买'` / `'确购买'` / `'购买'` 的鬼影弹窗（避免同一弹窗在同回合被重复计成 2/3 重合）。
   - **修复 PC2 变量遮蔽 Bug**：早期脚本中 `p_t5_depl` 在 Section F 被单槽耗池概率覆盖为 `0.00286`，现已更名恢复真实卡方 `p` 值（全三期 `0.1546`，改版后 `0.5781`）。
   - **修复 6 本装备池错计 6 件 `shopExcluded` 装备**：将 6 本商店可刷出装备池总份数由 `808` 修正为官方精确的 **`59` 件 / `732` 张**。
   - **修复购买检验退化推断、有效回合阶段分档、6×6 跨格协方差、按局聚类与序列化精度**：在 `analyze_purchases_fresh_vs_stale.py` 中对退化格（T5–T6 `k≥3 fresh` `0/216`）按原因标为 `null / zero_hits_not_inferable`，分离“近邻 `dr`（`true_round_seq`）”与“物理有效观测回合阶段分档（未锚定回合隔离至 `-1`）”，并为 `k≥3` 采用实测曝光加权 `k`；在 `compute_excl1_6x6.py` 中补齐整局联合 Bootstrap 与 Holm 校正；在 `compute_n_roll_x_prob.py`、`check_single_rnd_n10.py` 与 `audit_p_lt_005.py` 中补齐按局聚类 SE、按页配对按局聚类末槽检验并保留 `p` 原始浮点精度；将 `stratified_cluster_ratio_diff` 随机数种子改为跨进程确定性的 `zlib.crc32`。
2. **已知研究边界**：纯录屏观测无法读取全队 4 人的实时手牌/备战席卖回与队友逐张实时买卖，因此不能完全排除高阶/小幅/特定手牌条件触发的弱规则；多回合连 D 离散度（ALL `Chi2/df = 1.0770 vs 1.0094, p_mc=0.0028`；POST `1.0880 vs 1.0086, p_mc=0.0311`）与 POST 六本六阶末槽对比（`8.51%` vs `5.76%`, 按页配对按局聚类 `p_mc=0.0509`、未配对名义双侧 Fisher `p=0.0355`）等残余现象与边界均保留于结果文件与 `results/v5_p_lt_005_report.md` 中供独立核查（锁店、耗池与换阵均属候选解释，当前观测设计无法分解各自贡献）。
