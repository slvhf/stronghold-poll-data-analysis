"""Shared visually audited non-ordinary >=4-same 5-slot clean pages (excluded consistently across modules).

Each entry was verified directly against the original Bilibili video frame:
  - 2 CV empty-slot '[NO INFO]' misclassifications as W x5
  - 3 '人事部记录' special 4-same refreshes
  - 1 single-bond '助力' special 5-same refresh
"""
from __future__ import annotations

AUDITED_NON_ORDINARY_ROLL_IDS: dict[str, str] = {
    "BV1DgkdzwEy4_p05_r0285": "CV empty-slot '[NO INFO]' misclassified as W x5",
    "BV1DgkdzwEy4_p05_r0369": "CV empty-slot '[NO INFO]' misclassified as W x5",
    "BV13XWL6xEuf_p05_r0038": "Verified 人事部记录 special refresh (Miss.Christine x4)",
    "BV1mEsy6NE5U_r0067": "Verified 人事部记录 special refresh (夜莺 x4)",
    "BV1pFsE6pE1u_r0083": "Verified 人事部记录 special refresh (历阵锐枪芬/凯瑟琳 x4)",
    "BV1dxk4ztEjv_r0031": "Verified single-bond 助力 special refresh (淬羽赫默 x5)",
}
