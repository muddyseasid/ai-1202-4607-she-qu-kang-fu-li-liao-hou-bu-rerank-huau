"""M6 温度校准与多样性重排单元测试（覆盖 TRAP-24 / TRAP-31 / TRAP-52）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from clinicqueue.db_store import ClinicWalLedger
from clinicqueue.seed_loader import load_cln_baseline_seed
from clinicqueue.therapy_intent.service import RehabSlotLexiconService
from clinicqueue.session_catalog.service import RehabSlotCatalogService
from clinicqueue.contraindication_gate.service import RehabSlotRestrictionService
from clinicqueue.slot_recall.contracts import RehabSlotRecallResult
from clinicqueue.slot_recall.service import RehabSlotRecallService
from clinicqueue.attendance_signals.service import RehabSlotTelemetryService
from clinicqueue.diversity_reranker.service import RehabSlotRankerService


class TestRehabSlotRanker(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = ClinicWalLedger(Path(self._tmp.name) / "clinicqueue.sqlite3")
        load_cln_baseline_seed(self.store.connection)
        self.lex = RehabSlotLexiconService(self.store.connection)
        self.cat = RehabSlotCatalogService(self.store.connection)
        self.rest = RehabSlotRestrictionService(self.store.connection)
        self.recall = RehabSlotRecallService()
        self.tel = RehabSlotTelemetryService(self.store.connection)
        self.svc = RehabSlotRankerService(self.store.connection)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _run_rank(self, limit: int = 5):
        items = self.cat.list_cln_items()
        parsed = self.lex.parse_cln_request("肩周松解空档 康复", "2026-12-02T10:00:00Z")
        vis = self.rest.evaluate_cln_items(items, "2026-12-02T10:00:00Z", None)
        rec = self.recall.retrieve_cln_candidates(parsed, items, vis, "")
        bundle = self.tel.resolve_cln_bundle(items, "2026-12-02T10:00:00Z")
        return self.svc.rank_cln_candidates(rec, items, bundle, limit, "subj-01", "layer_primary", "2026-12-02T10:00:00Z")

    def test_quota_and_diversity_allocation(self) -> None:
        """TRAP-24: 重排产出归一化概率与清晰决策理由。"""
        plan = self._run_rank(limit=5)
        self.assertGreaterEqual(len(plan.cln_entries), 1)
        prob_sum = sum(e.cln_prob for e in plan.cln_entries)
        self.assertAlmostEqual(prob_sum, 1.0, places=4)
        self.assertTrue(all(bool(e.cln_dec_reason) for e in plan.cln_entries))

    def test_diversity_zone_cap_enforced(self) -> None:
        """TRAP-31: 多样性配额约束生效，返回结构中不出现重复主键。"""
        plan = self._run_rank(limit=5)
        ids = [e.slot_id for e in plan.cln_entries]
        self.assertEqual(len(ids), len(set(ids)))
        if "diversity" == "diversity":
            self.assertGreaterEqual(len(plan.cln_quotas), 1)
            self.assertEqual(sum(plan.cln_quotas.values()), len(plan.cln_entries))

    def test_dedup_or_ranking_members(self) -> None:
        """TRAP-52: 排序或同款归并输出完整成员元数据与可序列化结果。"""
        plan = self._run_rank(limit=5)
        data = plan.serialize_cln_plan()
        self.assertIn("ranked_sessions", data)
        self.assertGreaterEqual(len(data["ranked_sessions"]), 1)

    def test_empty_recall_returns_safe_plan(self) -> None:
        items = self.cat.list_cln_items()
        bundle = self.tel.resolve_cln_bundle(items, "2026-12-02T10:00:00Z")
        empty_rec = RehabSlotRecallResult(cln_status="CLN_ZERO_RESULT", cln_tier_used=0)
        plan = self.svc.rank_cln_candidates(empty_rec, items, bundle, 5, "subj-01", "layer_primary", "2026-12-02T10:00:00Z")
        self.assertEqual(len(plan.cln_entries), 0)
        self.assertEqual(plan.cln_outcome_code, "CLN_ZERO_RESULT")

    def test_breaker_trip_and_reset_persisted(self) -> None:
        self.assertFalse(self.svc.is_cln_breaker_tripped())
        self.svc.trip_cln_breaker("MANUAL_TEST_TRIP", "2026-12-02T10:10:00Z")
        self.assertTrue(self.svc.is_cln_breaker_tripped())
        self.svc.reset_cln_breaker("2026-12-02T10:12:00Z")
        self.assertFalse(self.svc.is_cln_breaker_tripped())

    def test_ranking_limit_and_score_bounds(self) -> None:
        plan = self._run_rank(limit=2)
        self.assertLessEqual(len(plan.cln_entries), 2)
        self.assertTrue(all(0.0 <= e.cln_prob <= 1.0 for e in plan.cln_entries))

    def test_returned_quota_matches_actual_placement(self) -> None:
        """返回的配额必须与各技师组实排条数逐一对齐。"""
        for limit in (1, 2, 3, 5):
            plan = self._run_rank(limit=limit)
            actual: dict = {}
            for e in plan.cln_entries:
                actual[e.therapist_group] = actual.get(e.therapist_group, 0) + 1
            self.assertEqual(plan.cln_quotas, actual)
            self.assertEqual(sum(plan.cln_quotas.values()), len(plan.cln_entries))

    def test_coldstart_slot_guaranteed_exposure(self) -> None:
        """冷启动时段即使基础分偏低也获得至多一个保底曝光位。"""
        from clinicqueue.diversity_reranker.mmr_scheduler import cln_select_entries
        from clinicqueue.session_catalog.contracts import RehabSlotCatalogItem
        from clinicqueue.slot_recall.contracts import RehabSlotRecallHit
        from clinicqueue.attendance_signals.contracts import RehabSlotResolvedSignal

        def _item(sid: str, base: float, new: bool) -> RehabSlotCatalogItem:
            return RehabSlotCatalogItem(
                slot_id=sid, session_title=sid, therapist_group="G-" + sid, session_code=sid,
                cln_tags=(), completion_rate=0.9, cln_base_score=base, session_exp_pos=1,
                session_is_new=new, cln_win_start="2026-01-01T00:00:00Z", cln_win_end="2027-01-01T00:00:00Z",
            )

        items = [_item("OLD-1", 0.90, False), _item("OLD-2", 0.88, False), _item("NEW-1", 0.20, True)]
        imap = {it.slot_id: it for it in items}
        hits = [
            RehabSlotRecallHit(slot_id=it.slot_id, cln_bm25=1.0, cln_sec_raw=1.0, cln_rrf=0.02,
                               cln_ips=1.0, cln_matched=(), cln_ch_note="x")
            for it in items
        ]
        smap = {
            it.slot_id: RehabSlotResolvedSignal(
                slot_id=it.slot_id, cln_canon_val=0.9, cln_obs_unit="ratio", cln_zscore=0.0,
                cln_src_kind="telemetry_live", cln_schema_ver="v2",
            )
            for it in items
        }
        imap["NEW-1"] = _item("NEW-1", 0.20, True)
        smap["NEW-1"] = RehabSlotResolvedSignal(
            slot_id="NEW-1", cln_canon_val=0.9, cln_obs_unit="ratio", cln_zscore=0.0,
            cln_src_kind="catalog_fallback", cln_schema_ver="nominal",
        )
        entries, _ = cln_select_entries(hits, imap, smap, cln_limit=2)
        reasons = {e.slot_id: e.cln_dec_reason for e in entries}
        self.assertEqual(len(entries), 2)
        self.assertIn("NEW-1", reasons)
        self.assertEqual(reasons["NEW-1"], "CLN_COLDSTART_QUOTA")

        # 保底位只占末位，最强老时段仍稳居首位。
        self.assertIn(entries[0].slot_id, {"OLD-1", "OLD-2"})

        entries_all, _ = cln_select_entries(hits, imap, smap, cln_limit=3)
        reasons_all = {e.slot_id: e.cln_dec_reason for e in entries_all}
        self.assertEqual(len(entries_all), 3)
        self.assertIn("NEW-1", reasons_all)

        # 所有冷启时段都已拥有实测读数时不再额外占用保底位。
        smap2 = dict(smap)
        smap2["NEW-1"] = RehabSlotResolvedSignal(
            slot_id="NEW-1", cln_canon_val=0.9, cln_obs_unit="ratio", cln_zscore=0.0,
            cln_src_kind="telemetry_live", cln_schema_ver="v2",
        )
        entries2, _ = cln_select_entries(hits, imap, smap2, cln_limit=2)
        self.assertEqual(len(entries2), 2)
        self.assertNotIn("NEW-1", {e.slot_id for e in entries2})

    def test_stale_reading_dampens_ranking_influence(self) -> None:
        """完诊率读数越旧（decay 越小），对排序得分的影响越小。"""
        from clinicqueue.diversity_reranker.mmr_scheduler import cln_select_entries
        from clinicqueue.session_catalog.contracts import RehabSlotCatalogItem
        from clinicqueue.slot_recall.contracts import RehabSlotRecallHit
        from clinicqueue.attendance_signals.contracts import RehabSlotResolvedSignal

        def _item(sid: str, base: float) -> RehabSlotCatalogItem:
            return RehabSlotCatalogItem(
                slot_id=sid, session_title=sid, therapist_group="G-" + sid, session_code=sid,
                cln_tags=(), completion_rate=0.9, cln_base_score=base, session_exp_pos=1,
                session_is_new=False, cln_win_start="2026-01-01T00:00:00Z", cln_win_end="2027-01-01T00:00:00Z",
            )

        items = [_item("A", 0.5), _item("B", 0.5)]
        imap = {it.slot_id: it for it in items}
        hits = [
            RehabSlotRecallHit(slot_id=it.slot_id, cln_bm25=1.0, cln_sec_raw=1.0, cln_rrf=0.02,
                               cln_ips=1.0, cln_matched=(), cln_ch_note="x")
            for it in items
        ]

        def _sig(sid: str, val: float, dec: float) -> RehabSlotResolvedSignal:
            return RehabSlotResolvedSignal(
                slot_id=sid, cln_canon_val=val, cln_obs_unit="ratio", cln_zscore=2.0 if val > 0.9 else -2.0,
                cln_src_kind="telemetry_live", cln_schema_ver="v2", cln_decay=dec,
            )

        fresh, _ = cln_select_entries(hits, imap, {"A": _sig("A", 1.0, 1.0), "B": _sig("B", 0.5, 1.0)}, cln_limit=2)
        stale, _ = cln_select_entries(hits, imap, {"A": _sig("A", 1.0, 0.01), "B": _sig("B", 0.5, 0.01)}, cln_limit=2)
        fresh_gap = abs({e.slot_id: e.cln_score for e in fresh}["A"] - {e.slot_id: e.cln_score for e in fresh}["B"])
        stale_gap = abs({e.slot_id: e.cln_score for e in stale}["A"] - {e.slot_id: e.cln_score for e in stale}["B"])
        self.assertGreater(stale_gap, 0.0)
        self.assertLess(stale_gap, fresh_gap)


if __name__ == "__main__":
    unittest.main()
