import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence

from clinicqueue.booking_voucher.contracts import RehabSlotEditionVector, RehabSlotReceiptCheck


CLN_FB_ATTENDED = "attended"
CLN_FB_NO_SHOW = "no_show"

_CLN_ATTEND_WORDS = ("attended", "arrived", "checked_in", "check_in", "present", "confirm_ok", "到诊", "到店", "签到", "已到")
_CLN_NOSHOW_WORDS = ("no_show", "noshow", "missed", "absent", "skip", "爽约", "未到", "缺席")


def cln_parse_feedback_outcome(cln_note: str) -> str:
    """把回执反馈备注归类为到诊 / 爽约；无法判定时返回空串（不计入统计）。"""
    cln_text = str(cln_note or "").strip().lower()
    if not cln_text:
        return ""
    for cln_word in _CLN_NOSHOW_WORDS:
        if cln_word in cln_text:
            return CLN_FB_NO_SHOW
    for cln_word in _CLN_ATTEND_WORDS:
        if cln_word in cln_text:
            return CLN_FB_ATTENDED
    return ""


def cln_compute_edition_digest(cln_editions: RehabSlotEditionVector, cln_iids: Sequence[str], cln_outc: str) -> str:
    cln_body = json.dumps(
        {"editions": cln_editions.serialize_cln_editions(), "items": list(cln_iids), "outcome": cln_outc, "pkg": "clinicqueue"},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(cln_body.encode("utf-8")).hexdigest()[:24]


def cln_build_receipt_id(cln_at: str, session_query: str, cln_dig: str) -> str:
    cln_seed = f"{cln_at}|{session_query}|{cln_dig}|BKG"
    return "BKG-" + hashlib.sha256(cln_seed.encode("utf-8")).hexdigest()[:12].upper()


def cln_compare_editions(
    cln_receipt_id: str,
    cln_bound: RehabSlotEditionVector,
    cln_live: RehabSlotEditionVector,
) -> RehabSlotReceiptCheck:
    cln_bm = cln_bound.serialize_cln_editions()
    cln_lm = cln_live.serialize_cln_editions()
    cln_diffs: List[str] = [sl for sl in ("lexicon", "catalog", "restriction", "telemetry") if cln_bm[sl] != cln_lm[sl]]
    if cln_diffs:
        return RehabSlotReceiptCheck(
            cln_receipt_id=cln_receipt_id,
            cln_valid=False,
            cln_block_reason="CLN_STALE_EDITION_MISMATCH",
            cln_mismatched=tuple(cln_diffs),
            cln_bound_ed=cln_bm,
            cln_live_ed=cln_lm,
        )
    return RehabSlotReceiptCheck(
        cln_receipt_id=cln_receipt_id,
        cln_valid=True,
        cln_block_reason="CLN_RECEIPT_VALID",
        cln_mismatched=(),
        cln_bound_ed=cln_bm,
        cln_live_ed=cln_lm,
    )


def cln_atomic_write_json(cln_dst: Path, cln_payload: Dict[str, object]) -> Path:
    cln_dst.parent.mkdir(parents=True, exist_ok=True)
    cln_tmp = cln_dst.with_suffix(cln_dst.suffix + ".tmp")
    cln_tmp.write_text(json.dumps(cln_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(cln_tmp, cln_dst)
    return cln_dst
