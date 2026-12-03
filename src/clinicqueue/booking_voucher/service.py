import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from clinicqueue.therapy_intent.contracts import RehabSlotParsedQuery
from clinicqueue.contraindication_gate.contracts import RehabSlotVisibilitySnapshot
from clinicqueue.diversity_reranker.contracts import RehabSlotRankingPlan
from clinicqueue.booking_voucher.contracts import RehabSlotEditionVector, RehabSlotReceiptCheck, BookingVoucher
from clinicqueue.booking_voucher.queue_audit import (
    CLN_FB_ATTENDED,
    CLN_FB_NO_SHOW,
    cln_atomic_write_json,
    cln_build_receipt_id,
    cln_compare_editions,
    cln_compute_edition_digest,
    cln_parse_feedback_outcome,
)


class RehabSlotStaleReceiptError(RuntimeError):
    def __init__(self, cln_chk: RehabSlotReceiptCheck) -> None:
        super().__init__(cln_chk.cln_block_reason)
        self.cln_check = cln_chk


class RehabSlotAuditService:
    def __init__(self, cln_conn: sqlite3.Connection) -> None:
        self._cln_conn = cln_conn

    def read_cln_editions(self) -> RehabSlotEditionVector:
        cln_rows = self._cln_conn.execute("SELECT cln_domain_slot, cln_generation FROM cln_edition_ledger").fetchall()
        cln_vals = {str(sl): int(gn) for sl, gn in cln_rows}
        return RehabSlotEditionVector(
            cln_lex_g=cln_vals.get("lexicon", 1),
            cln_cat_g=cln_vals.get("catalog", 1),
            cln_res_g=cln_vals.get("restriction", 1),
            cln_tel_g=cln_vals.get("telemetry", 1),
        )

    def issue_cln_receipt(
        self,
        cln_parsed: RehabSlotParsedQuery,
        cln_vis: RehabSlotVisibilitySnapshot,
        cln_plan: RehabSlotRankingPlan,
        cln_cat_gen: int,
        cln_tel_gen: int,
        cln_at: str,
        cln_export: Optional[Path] = None,
    ) -> BookingVoucher:
        cln_editions = RehabSlotEditionVector(
            cln_lex_g=cln_parsed.cln_lex_gen,
            cln_cat_g=cln_cat_gen,
            cln_res_g=cln_vis.cln_rest_gen,
            cln_tel_g=cln_tel_gen,
        )
        cln_iids = tuple(e.slot_id for e in cln_plan.cln_entries)
        cln_dig = cln_compute_edition_digest(cln_editions, cln_iids, cln_plan.cln_outcome_code)
        cln_rid = cln_build_receipt_id(cln_at, cln_parsed.session_query, cln_dig)
        with self._cln_conn:
            self._cln_conn.execute(
                "INSERT OR REPLACE INTO cln_issued_receipts "
                "(cln_receipt_id, cln_issued_at, cln_query_text, cln_outcome_code, cln_editions_json, cln_edition_digest, cln_result_ids_json, cln_feedback_cnt) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT cln_feedback_cnt FROM cln_issued_receipts WHERE cln_receipt_id = ?), 0))",
                (
                    cln_rid,
                    cln_at,
                    cln_parsed.session_query,
                    cln_plan.cln_outcome_code,
                    json.dumps(cln_editions.serialize_cln_editions(), sort_keys=True),
                    cln_dig,
                    json.dumps(list(cln_iids), ensure_ascii=False),
                    cln_rid,
                ),
            )
        cln_slip = BookingVoucher(
            cln_receipt_id=cln_rid,
            cln_issued_at=cln_at,
            cln_query_text=cln_parsed.session_query,
            cln_outcome_code=cln_plan.cln_outcome_code,
            cln_editions=cln_editions,
            cln_edition_digest=cln_dig,
            cln_item_ids=cln_iids,
            cln_feedback_cnt=0,
        )
        if cln_export is not None:
            cln_atomic_write_json(cln_export, cln_slip.serialize_cln_receipt())
        return cln_slip

    def load_cln_receipt(self, cln_receipt_id: str) -> Optional[BookingVoucher]:
        cln_row = self._cln_conn.execute(
            "SELECT cln_receipt_id, cln_issued_at, cln_query_text, cln_outcome_code, cln_editions_json, cln_edition_digest, cln_result_ids_json, cln_feedback_cnt "
            "FROM cln_issued_receipts WHERE cln_receipt_id = ?",
            (cln_receipt_id,),
        ).fetchone()
        if cln_row is None:
            return None
        cln_ed = json.loads(cln_row[4])
        return BookingVoucher(
            cln_receipt_id=cln_row[0],
            cln_issued_at=cln_row[1],
            cln_query_text=cln_row[2],
            cln_outcome_code=cln_row[3],
            cln_editions=RehabSlotEditionVector(
                cln_lex_g=int(cln_ed["lexicon"]),
                cln_cat_g=int(cln_ed["catalog"]),
                cln_res_g=int(cln_ed["restriction"]),
                cln_tel_g=int(cln_ed["telemetry"]),
            ),
            cln_edition_digest=cln_row[5],
            cln_item_ids=tuple(json.loads(cln_row[6])),
            cln_feedback_cnt=int(cln_row[7]),
        )

    def verify_cln_receipt(self, cln_receipt_id: str) -> RehabSlotReceiptCheck:
        cln_slip = self.load_cln_receipt(cln_receipt_id)
        if cln_slip is None:
            return RehabSlotReceiptCheck(cln_receipt_id=cln_receipt_id, cln_valid=False, cln_block_reason="CLN_RECEIPT_NOT_FOUND")
        cln_live = self.read_cln_editions()
        return cln_compare_editions(cln_receipt_id, cln_slip.cln_editions, cln_live)

    def submit_cln_feedback(
        self,
        cln_receipt_id: str,
        cln_note: str,
        cln_at: str,
        cln_slot_id: str = "",
    ) -> Dict[str, Any]:
        cln_chk = self.verify_cln_receipt(cln_receipt_id)
        if not cln_chk.cln_valid:
            raise RehabSlotStaleReceiptError(cln_chk)
        cln_state_key = f"cln_feedback:{cln_receipt_id}"
        cln_prev = self._cln_conn.execute(
            "SELECT cln_state_json FROM cln_runtime_state WHERE cln_state_key = ?",
            (cln_state_key,),
        ).fetchone()
        if cln_prev is not None:
            # 同一回执的重试只生效一次：保留首次结果，不再重复加权。
            cln_first = json.loads(cln_prev[0])
            cln_slip = self.load_cln_receipt(cln_receipt_id)
            return {
                "receipt_id": cln_receipt_id,
                "accepted": True,
                "duplicate": True,
                "outcome": cln_first.get("outcome", ""),
                "affected_slot": cln_first.get("slot_id", ""),
                "feedback_count": cln_slip.cln_feedback_cnt if cln_slip else 1,
                "live_editions": cln_chk.cln_live_ed,
            }

        cln_outcome = cln_parse_feedback_outcome(cln_note)
        cln_slip = self.load_cln_receipt(cln_receipt_id)
        cln_target = str(cln_slot_id).strip()
        if not cln_target and cln_slip is not None and cln_slip.cln_item_ids:
            cln_target = cln_slip.cln_item_ids[0]

        with self._cln_conn:
            if cln_target and cln_outcome:
                self._bump_cln_feedback_stat(cln_target, cln_outcome, cln_at)
            self._cln_conn.execute(
                "UPDATE cln_issued_receipts SET cln_feedback_cnt = cln_feedback_cnt + 1 WHERE cln_receipt_id = ?",
                (cln_receipt_id,),
            )
            self._cln_conn.execute(
                "INSERT INTO cln_runtime_state (cln_state_key, cln_state_json, cln_updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(cln_state_key) DO UPDATE SET cln_state_json=excluded.cln_state_json, cln_updated_at=excluded.cln_updated_at",
                (
                    cln_state_key,
                    json.dumps(
                        {"note": cln_note, "at": cln_at, "outcome": cln_outcome, "slot_id": cln_target},
                        ensure_ascii=False,
                    ),
                    cln_at,
                ),
            )
        cln_upd = self.load_cln_receipt(cln_receipt_id)
        return {
            "receipt_id": cln_receipt_id,
            "accepted": True,
            "duplicate": False,
            "outcome": cln_outcome,
            "affected_slot": cln_target,
            "feedback_count": cln_upd.cln_feedback_cnt if cln_upd else 1,
            "live_editions": cln_chk.cln_live_ed,
        }

    def read_cln_feedback_stats(self) -> Dict[str, Tuple[int, int]]:
        """汇总已确认回执产生的到诊/爽约计数，供后续排序与配额使用。"""
        cln_rows = self._cln_conn.execute(
            "SELECT cln_state_key, cln_state_json FROM cln_runtime_state WHERE cln_state_key LIKE 'cln_fbstat:%'"
        ).fetchall()
        cln_out: Dict[str, Tuple[int, int]] = {}
        for cln_key, cln_doc in cln_rows:
            cln_stat = json.loads(cln_doc)
            cln_sid = str(cln_key)[len("cln_fbstat:"):]
            if cln_sid:
                cln_out[cln_sid] = (int(cln_stat.get("attended", 0)), int(cln_stat.get("no_show", 0)))
        return cln_out

    def _bump_cln_feedback_stat(self, cln_slot_id: str, cln_outcome: str, cln_at: str) -> None:
        cln_key = f"cln_fbstat:{cln_slot_id}"
        cln_row = self._cln_conn.execute(
            "SELECT cln_state_json FROM cln_runtime_state WHERE cln_state_key = ?",
            (cln_key,),
        ).fetchone()
        cln_stat = json.loads(cln_row[0]) if cln_row else {"attended": 0, "no_show": 0}
        if cln_outcome == CLN_FB_ATTENDED:
            cln_stat["attended"] = int(cln_stat.get("attended", 0)) + 1
        elif cln_outcome == CLN_FB_NO_SHOW:
            cln_stat["no_show"] = int(cln_stat.get("no_show", 0)) + 1
        else:
            return
        self._cln_conn.execute(
            "INSERT INTO cln_runtime_state (cln_state_key, cln_state_json, cln_updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(cln_state_key) DO UPDATE SET cln_state_json=excluded.cln_state_json, cln_updated_at=excluded.cln_updated_at",
            (cln_key, json.dumps(cln_stat, sort_keys=True), cln_at),
        )
