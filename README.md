# 明日方舟《卫戍协议：规程》商店刷新与碰牌研究 · v3.2

> **未复核拒收附表（Unreviewed）**　自动提取后未通过主 QC 门禁且未经人工复核的原始记录，不纳入主样本统计结论。与主数据集 772 个分 P 的交集为 0，仅供社区透明度检验与二次利用。

**连续刷店会更容易刷到相同干员吗？** 在四人终极模拟的公开录像里，近三刷的重复率略低于同轮同店级的平均值。换用排除近三刷的对照后，差异的区间跨过零。同轮与下一轮的平均差也很小。现有数据没有给出稳定的正向“牌浪”证据，无法据此证明每一刷都独立。

[分 P 提取与质检总表](data/extraction_qc_v32.csv) · [分期对照和审计说明](docs/AUDIT_AND_SENSITIVITY_NOTES.md) · [完整冻结报告](results/REPORT_v32.md) · [机器可读结果](results/metrics_v32.json) · [未复核附表](data/unreviewed_qc_rejected/README.md)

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

- **卡对伴生**　全期 2,530 对达到检验门槛，BH 校正后没有显著正向组合。双侧检验另有一对过线，方向为负。未达到门槛的组合不能据此判断。
- **碰牌**　三选一弹窗之间、弹窗与普通商店之间均未见稳定的同轮重合增幅。二选一信标没有正式分母，未参与估计。
- **末槽与追三**　HUD 明确未到百层的页面与严格后页对照，均未检出稳定的末槽额外增幅。已有两次购买后，追三即时相对率低于 1，与自然扣池基线的差异未达显著。五阶零出现与外部购买率的正关联在改版后区间跨零，无法据此判断队友抢牌的因果效应。

**阅读冻结版时请注意**　购买回连仍有缺口。独立审计的加回测试、视频候选段措辞和指令切换边界见[审计披露](docs/AUDIT_AND_SENSITIVITY_NOTES.md#独立审计与冻结边界)。报告和 JSON 按冻结字节保留，内嵌早期分镜不代表最终字幕。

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
| [未复核拒收附表](data/unreviewed_qc_rejected/) | 台账每次拒收一行，原始表每次提取的每刷一行 | `rejection_id` 关联，`source_row` 为原行号。只看当前拒收用 `selected_rejection=True` |

`patch_era` 区分改版前后，同名或同 ID 干员应按时期查[静态游戏表](data/game_spec/)。同段内用 `true_round_seq` 和 `observed_refresh_seq` 排序，不要把筛掉的页当作连续刷新。[逐对结果与回归输入](results/tables/) 按时期分目录，`zero_*.parquet` 中一行为局段与干员的组合，`rate` 是外部购买率，`excess` 是实际零出现指示量减理论概率。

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
- [完整报告](results/REPORT_v32.md) 的部分相对链接和末尾命令指向原研究环境，未随数据分发。请按本页运行。旧版流程、发现清单、结果和分镜保留在 [Git 历史](https://github.com/slvhf/stronghold-poll-data-analysis/tree/f639926ac43478f42c62a48233c834c42a1b799f)。[最终字幕与修改清单](docs/subtitles/) 待视频终审后补入。

## 数据来源、许可与移除

感谢在 B 站公开分享实战录屏的创作者。样本保留公开 BV 号、分 P 和投稿昵称以便溯源。录屏选择、界面遮挡、识别与筛选都会影响结果，结论限于所研究版本和可观察样本。仓库不分发音视频、弹幕或截图。

创作者如需移除记录，请通过 [GitHub Issue](https://github.com/slvhf/stronghold-poll-data-analysis/issues) 或联系维护者提供 BV 号或昵称。核实后将从维护中的清单、衍生表与后续发布中移除对应记录，更新受影响结果并说明版本变化。第三方克隆和镜像不受维护者控制。

代码采用 MIT，清洗数据及统计报告采用 CC BY 4.0，详见 [LICENSE](LICENSE)。游戏静态参数仅用于研究复现，原游戏知识产权归鹰角网络等权利人所有。
