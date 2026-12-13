# 未经完整人工复核的拒收附表 / Rejected records without full manual review

> **未复核拒收附表（Unreviewed）**　自动提取后未通过主 QC 门禁且未经人工复核的原始记录，不纳入主样本统计结论。与主数据集 772 个分 P 的交集为 0，仅供社区透明度检验与二次利用。

 这些提取结果未经完整的人工策略与卡槽复核，不参与主统计。选择偏差、模式差异、误识别和同片多次提取都会影响分布，不能据此估计总体刷卡概率、模式占比或识别准确率。

按区分大小写的 BV 号和分 P 对齐，省略分 P 视为第 1 P。主表收录 772 个分 P，与本表交集为零。只要任一局段进入主表，整 P 的全部旧版、复扫和其他局段都从本附表排除，包括经独立模式复核恢复的历史来源。附表只披露有拒收依据的事件，不是所有未入主表的录像清单。

[台账](rejected_qc_ledger.csv) 共 486 个分 P、532 个事件。取 `selected_rejection=True` 得到 464 个当前拒收分 P，其中 427 个原始 QC 失败，37 个原始 QC 通过但有模式反证。共有 83 个当前拒收分 P 有明确模式反证，可能同时存在提取问题。当前拒收中 38 个使用复扫收据。此前失败但后来通过的旧版本仅作历史记录。

- `current_rejection` 表示当前拒收。此前版本的 `replaced_by_reject` 和 `replaced_by_pass` 分别表示由后续拒收或通过结果取代。`latest_accepted` 表示整合复扫准入和明确模式否决后的结果，不表示已进入主统计。
- `qc_accepted`、`mode_verified` 和 `reject_reasons` 逐次保留原收据判断和完整数值阈值。`host` 是初扫来源。`effective_reasons` 给当前拒收另加 Lane 30 的分 P 反证。原判模式未验证不等于已证实非终极。`part_verdict` 和 `mode_segments_json` 记录独立审核结论、原片秒数和证据文件引用。图片路径相对 Lane 30 发布目录，附表不包含原片或图片。模式证据按分 P 关联，不能跨提取版本按行号或段号套用。
- `REJECT_NON_ABYSS` 为非终极，`REJECT_NON_4P` 为非四人，`MIXED_DIFFICULTY` 为混合难度。分 P 有反证不等于每一刷都属于错误模式。`SCAN_INCOMPLETE`、`MISSING_MP4` 和 `NOT_SCANNED` 分别为证据不足、缺原片和不在独立审核范围，均不视为明确反证。
- 为避免重复发布，不附逐次 CSV。台账中 rolls_csv 仅为原件名，rolls_sha256 对应原件。137 次仅有表头，保留台账但无原始行。本目录校验清单仅覆盖实际发布的三个文件。[Parquet](rejected_rolls_raw.parquet) 共 30,972 行，当前拒收 25,442 行。用 `rejection_id` 和从 1 开始的 `source_row` 定位，勿将同一分 P 的不同版本相加。原始列按文本保存，空字符串表示原单元格空白，空值表示该版没有此列。`qc_mode_verified` 是收据判断，与逐行原始列 `mode_verified` 分开。

## 当前拒因 / Current reasons

每个分 P 每种原因只计一次，原因可重叠。 / Each code counts once per current part. Reasons can overlap.

| 原因 / Reason | 分 P / Parts |
|---|---:|
| `calib_failed` | 122 |
| `lane30:MIXED_DIFFICULTY` | 3 |
| `lane30:REJECT_NON_4P` | 41 |
| `lane30:REJECT_NON_ABYSS` | 39 |
| `low_level_slot_consistency` | 98 |
| `low_slot_match_rate` | 117 |
| `low_tier_badge_agree_rate` | 60 |
| `mode_not_verified_abyss_4p` | 201 |
| `round_ocr_unverified` | 21 |
| `too_few_refreshes` | 46 |

## English guide

**For traceability and spot checks only.** These raw outputs have not had a full manual review of strategies and shop slots. They are excluded from the main statistics. Selection bias, mode differences, recognition errors and repeated extractions make them unsuitable for estimating population draw rates, mode prevalence or recognition accuracy.

The case-sensitive BV ID and part number identify a recording. An omitted number means part 1. If any interval contributes to the main dataset, all versions of that part are omitted here, including restored historical recordings. None of the 772 main parts appear in the appendix. This is a record of documented rejections, not a list of every recording absent from the main analysis.

The ledger contains 532 events for 486 parts. Use `selected_rejection=True` for 464 current rejections. Of these, 427 failed extractor QC and 37 passed extractor QC but have contrary mode evidence. There are 83 current parts with contrary evidence, including any that also failed QC. The current records include 38 rescans. Earlier failures marked `replaced_by_reject` or `replaced_by_pass` are historical. The latest admission decision does not imply inclusion in the main statistics.

The original `qc_accepted`, `mode_verified` and `reject_reasons` are preserved. The host identifies the initial collector. Current `effective_reasons` additionally record independent Lane 30 evidence of non-Abyss, non-four-player or mixed difficulty. This part-level finding need not apply to every row. An unverified mode, incomplete scan, missing recording or absent independent scan is not proof of a wrong mode. Segment times use the recording clock. Proof paths refer to the separate Lane 30 release. Do not join different extractions by segment number or row number.

Per-event CSVs are omitted to avoid duplication. The ledger retains their original names and hashes, including 137 header-only events. The Parquet contains 30,972 rows, including 25,442 current rows. Locate cells by `rejection_id` and one-based `source_row`. Blank cells remain empty strings and absent columns are null. The receipt flag `qc_mode_verified` is separate from the original row field `mode_verified`. Avoid counting multiple versions together.

在此目录校验全部文件 / Verify all files in this folder with `sha256sum -c SHA256SUMS`.
