# 明日方舟《卫戍协议：规程》没有牌包/牌浪（统计检验版）· v3.2

> **未复核拒收附表（Unreviewed）**　自动提取后未通过主 QC 门禁且未经人工复核的原始记录，不纳入主样本统计结论；与主数据集 772 个分 P 的交集为 0，开源供社区透明检验与二次利用。

**核心结论**：基于 **912 个终极四人实战对局段、41,308 页普通商店、186,369 个干员槽与 6,299 次三选一碰牌**，近三刷短期牌浪（`−0.017 pp`）与 1~6 本跨回合个人牌包（`+0.019 pp`）均稳稳通过 `±0.25 pp`（及 `±0.15 pp`）等效检验；2,530 对达标干员经 BH 5% 校正后显著正向绑定为 `0` 对；碰牌三选一、无奇迹末槽及买二追三均未检出异常。完整方法学、12 月 2 日前后分期对照与敏感性检验见下方文档。

[分 P 提取与质检总表](data/extraction_qc_v32.csv) · [方法与分期/敏感性说明](docs/AUDIT_AND_SENSITIVITY_NOTES.md) · [完整统计报告](results/REPORT_v32.md) · [机器可读结果](results/metrics_v32.json) · [最终字幕](docs/subtitles/字幕_zh.srt) · [未复核附表](data/unreviewed_qc_rejected/README.md)

## 先看全期结果

全期（`all`）是主样本。12 月 2 日改版后（`post1202`）是其中的子集，两行不可相加。一次分 P 可能含多局，同局也可能跨多个分 P。统计重抽以来源簇为单位。

| 时期 | 分P | 局段 | 来源簇 | 商店页 | 新槽 | 三选一 | 可推主盟约段 | 已核非改店段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全期 | 772 | 912 | 728 | 41,308 | 186,369 | 6,299 | 800 | 631 |
| 改后 | 296 | 355 | 277 | 18,202 | 83,472 | 2,487 | 316 | 261 |

下表的差值按左项减右项计算，单位为百分点（pp）。例如，同页重卡检验比较同一页中两槽为相同干员的比例与固定牌频后随机重排的期望。

| 全期对照 | 差值（pp） | 双侧p | 95%区间（pp） |
| --- | ---: | ---: | ---: |
| H1 近三刷减全块 | -0.017220 | 0.0488542 | [-0.03409, -0.00092] |
| H1 近三刷减互补 | -0.037744 | 0.144779 | [-0.08992, +0.01274] |
| H2 同页重卡减重排 | -0.022262 | 0.329753 | [-0.06759, +0.02234] |
| H3 同轮减下一轮 | +0.019137 | 0.434271 | [-0.02857, +0.06678] |
| H4 弹窗对同轮减异轮 | +0.867087 | 0.241002 | [-0.57851, +2.25834] |
| H4 弹窗与商店同轮减异轮 | -1.505739 | 0.281149 | [-4.22369, +1.27202] |

- **卡对伴生与个人牌包**　全期 2,530 对达到检验门槛，BH 校正后显著正向绑定为 0 对（双侧另有 1 对负向过线）；6×6 矩阵 21 格中显著偏高为 0 格，整局联合检验加权差 `+0.014 pp`（95% 区间 `[-0.090, +0.107] pp`），显著低于排除 1 人理论预测 `+0.514 pp`（`p = 2.6×10⁻²²`）。
- **碰牌三选一**　三选一弹窗之间、弹窗与普通商店之间均未检出显著的同轮重合增幅。
- **末槽与买二追三**　未满百层奇迹下五槽未检出位置差异，六本末槽与前四槽相差 `+0.05 pp`（95% 区间 `[-0.86, +0.97] pp`，`p = 0.908`）；买二追三相对出率 `0.8916`（95% 区间 `[0.833, 0.952]`），未检出超出自然扣池参考 `0.9338` 的额外压低（`p = 0.172`）。详细分期、敏感性及边界分析见[方法与分期/敏感性说明](docs/AUDIT_AND_SENSITIVITY_NOTES.md)。
- **低置信与空槽人工全核（9,602 槽）**　在冻结 `v3.2` 主表不变的前提下，对全部四张核心表中置信度 `<0.85` 的 **5,537 个槽位**与 **4,065 个非沿用/非 DIY 空槽**完成了 100% 逐图人工复核：`<0.85` 尾部实测准确率装备 **99.93%**（1,393/1,394）、普通商店干员 **99.79%**（3,329/3,336）、三选一碰牌 **99.50%**（803/807），合并 **99.78%**；将全部人工纠偏代入复算后，H1/H2/H3 差值变动均 `< 0.0001 pp`、BH 正向仍为 `0` 对、H4 与装备对照结论零翻转。逐槽人工标注已随附开源，详情见[方法与分期/敏感性说明](docs/AUDIT_AND_SENSITIVITY_NOTES.md)。
- **与旧版样本量差异**　早期初筛版本曾纳入 1,100+ 段候选录像；v3.2 经过全库独立终极四人模式门禁（剔除非终极、非四人及模式证据不足时段）、改店/干预隔离与跨分 P 去重后，正式主样本锁定为严格可证的 **912 个终极四人干净局段（41,308 页）**，全部提取与拒收轨迹均可在 [extraction_qc_v32.csv](data/extraction_qc_v32.csv) 与[未复核拒收附表](data/unreviewed_qc_rejected/README.md)中逐 P 查证。

## 文件与连接键

| 文件 | 每行代表什么 | 如何使用 |
| --- | --- | --- |
| [matches_v32.csv](data/matches_v32.csv) | 入样局段 | `video_id` 唯一，`source_id` 为分 P，`cluster_id` 用于聚类。`pages / slots / rewards` 为段内计数 |
| [rolls_v32.parquet](data/rolls_v32.parquet) | 普通商店页 | `clean_roll_id` 连接新槽，`shop_level` 为生成店级，`t_sec` 为观测时间，`snapshot_t_sec` 连接原快照 |
| [draws_v32.parquet](data/draws_v32.parquet) | 新抽且可辨认的干员槽 | 页键加 `slot_idx` 唯一，物理槽从 0 起。`op_id / op_name / tier / op_bonds` 是当期身份、名称、阶位与盟约 |
| [rewards_v32.parquet](data/rewards_v32.parquet) | 去重后的合格三选一 | `source_id + reward_episode` 定位弹窗。`c0_*` 至 `c2_*` 为候选卡，`round_alignment` 区分直读与按时间推断 |
| [extraction_qc_v32.csv](data/extraction_qc_v32.csv) | 提取、复扫、核验及入样记录的并集，每分 P 一行 | 按大小写敏感的 `bvid + page` 关联，缺省 P 取 1。`in_main` 表示最终入样，空字段表示没有对应记录 |
| [mode_intervals_v32.csv](data/mode_intervals_v32.csv) | 模式核验时段或缺片占位 | 分 P 加 `mode_segment` 定位，秒数左闭右开。只用允许读取且通过的时段 |
| [purchase_binding_v32.parquet](data/purchase_binding_v32.parquet) | 购买候选及去向 | `used` 标识全期方案 B 入选，`ts_sec` 是交易时刻。未覆盖来源不可当成零购买 |
| [later_page_evidence_v32.parquet](data/later_page_evidence_v32.parquet) | 逐页百层敏感性证据 | `strict_witness` 是后页证据，`strict_supported` 是据此补充的早期未知页 |
| [manual_audit_equip_v32.csv](data/manual_audit_equip_v32.csv) | 装备 `<0.85` 与空槽全量人工核验表（1,756 行） | `clean_roll_id` 关联 `rolls_v32`，含 `bucket / verdict / final_item_*` 逐页真值 |
| [manual_audit_ops_rewards_v32.csv](data/manual_audit_ops_rewards_v32.csv) | 干员/碰牌 `<0.85` 与空槽全量人工核验表（7,846 行） | `table_source + clean_roll_id + slot_idx / draw_key` 关联主表，含逐槽人工裁定真值 |
| [未复核拒收附表](data/unreviewed_qc_rejected/) | 台账每次拒收一行，原始表每次提取的每刷一行 | `rejection_id` 关联，`source_row` 为原行号。只看当前拒收用 `selected_rejection=True` |

`patch_era` 区分改版前后；注意 `draws_v32.parquet` 与 `rewards_v32.parquet` 中的 `op_id` 已做跨版本规范化（优先对齐 `v3_1_1` 同名干员 ID，旧版独有干员加 `v31:` 前缀），若与旧版 `act3autochess-v3_1/chess.json` 关联请按 `op_name` 匹配，勿按 `op_id` 字面直连。同段内用 `true_round_seq` 和 `observed_refresh_seq` 排序，不要把筛掉的页当作连续刷新。[逐对结果与回归输入](results/tables/) 按时期分目录，`zero_*.parquet` 中一行为局段与干员的组合，`rate` 是外部购买率，`excess` 是实际零出现指示量减理论概率。

## 校验与复算

在仓库根目录使用 Python 3.13 及独立环境运行。校验与复算均只读，无需下载录像。

```sh
python -m pip install -r requirements.txt
python -B scripts/verify_release.py
python -B scripts/reproduce.py
```

[SHA-256 全清单](SHA256SUMS) 覆盖除清单自身外的发布文件，另有[六项冻结哈希与来源摘要](results/manifest_v32.json)。在带有 sha256sum 的环境也可运行 `sha256sum -c SHA256SUMS`。请用 Git 获取原始字节，电子表格软件另存 CSV 会改变哈希。

- 校验脚本检查文件、两期样本量、逐段计数、模式时间、主题覆盖、购买回连、附表隔离及文档统计表。
- 复算脚本从四张主表重算 H1–H4、逐对检验和区间，从发布的回归输入重算双桶零出现斜率。可加 `--era all` 或 `--era post1202`。完整报告另含探索性分组、持有模型和视频模拟，复算脚本不重建原始识别、独立审计反事实或全部模拟。
- [完整报告](results/REPORT_v32.md) 的部分相对链接和末尾命令指向原研究环境，未随数据分发。请按本页运行。旧版流程、发现清单、结果和分镜保留在 [Git 历史](https://github.com/slvhf/stronghold-poll-data-analysis/tree/f639926ac43478f42c62a48233c834c42a1b799f)。[最终字幕与成片修订说明](docs/subtitles/README.md) 已随最终 1080p 成片同步更新。

## 数据来源、许可与移除

感谢在 B 站公开分享实战录屏的创作者。样本保留公开 BV 号、分 P 和投稿昵称以便溯源。录屏选择、界面遮挡、识别与筛选都会影响结果，结论限于所研究版本和可观察样本。仓库不分发音视频、弹幕或截图。

创作者如需移除记录，请通过 [GitHub Issue](https://github.com/slvhf/stronghold-poll-data-analysis/issues) 或联系维护者提供 BV 号或昵称。核实后将从维护中的清单、衍生表与后续发布中移除对应记录，更新受影响结果并说明版本变化。第三方克隆和镜像不受维护者控制。

代码采用 MIT，清洗数据及统计报告采用 CC BY 4.0，详见 [LICENSE](LICENSE)。游戏静态参数仅用于研究复现，原游戏知识产权归鹰角网络等权利人所有。
