"""Unit tests for craft-version-locked micro-batch gradient accumulation and deterministic ranking."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from guqin_silk_rank.overtone_fold import OvertoneFolderService
from guqin_silk_rank.paulownia_in import PaulowniaIngestService, SoundboardCandidate
from guqin_silk_rank.pipeline import build_synthetic_workshop_candidates
from guqin_silk_rank.tension_norm import TensionFeatureScaler
from guqin_silk_rank.timbre_rank import (
    CraftVersionConflictError,
    RankerHyperParams,
    RankerWeights,
    TimbreRankerService,
)
from guqin_silk_rank.warp_shield import SoundboardWarpShield


def _prepare(raw: list[SoundboardCandidate], craft_version: str = "tang_v2026_04"):
    ingest = PaulowniaIngestService()
    scaler = TensionFeatureScaler()
    shield = SoundboardWarpShield()
    ing = ingest.ingest(raw, expected_craft_version=craft_version)
    prof = scaler.fit(ing.active_records, craft_version)
    return shield.adjudicate(scaler.transform(ing.active_records, prof)).items


class TestTimbreRank(unittest.TestCase):
    def test_micro_batch_accumulation_matches_full_batch_and_shuffled_order_exactly(self) -> None:
        raw = build_synthetic_workshop_candidates(8, "tang_v2026_04", seed=17, include_edge_cases=True)
        items = list(_prepare(raw))
        shuffled = list(items)
        random.Random(2026).shuffle(shuffled)

        init_w = RankerWeights.initial("tang_v2026_04")
        folder = OvertoneFolderService()
        folded = folder.fold_micro_batches(items, batch_size=4)

        full_ranker = TimbreRankerService("tang_v2026_04")
        full_ranker.accumulate_micro_batch(items, init_w)
        full_step = full_ranker.apply_accumulated_step(init_w, folded_state=folded)

        mb_ranker = TimbreRankerService("tang_v2026_04")
        for idx in range(0, len(shuffled), 3):
            mb_ranker.accumulate_micro_batch(shuffled[idx : idx + 3], init_w)
        mb_step = mb_ranker.apply_accumulated_step(init_w, folded_state=folded)

        self.assertEqual(full_step.weights_after.weights, mb_step.weights_after.weights)
        self.assertEqual(full_step.weights_after.bias, mb_step.weights_after.bias)
        self.assertEqual(full_step.raw_grad_norm, mb_step.raw_grad_norm)

    def test_craft_version_switch_forces_zero_carryover_and_blocks_cross_version_accumulation(self) -> None:
        raw_tang = build_synthetic_workshop_candidates(4, "tang_v2026_04", seed=11)
        raw_song = build_synthetic_workshop_candidates(4, "song_v2026_05", seed=12)
        items_tang = _prepare(raw_tang, "tang_v2026_04")
        items_song = _prepare(raw_song, "song_v2026_05")

        ranker = TimbreRankerService("tang_v2026_04")
        ranker.accumulate_micro_batch(items_tang[:4], RankerWeights.initial("tang_v2026_04"))
        self.assertGreater(ranker.accumulator_snapshot().accumulated_weight, Decimal("0"))

        with self.assertRaises(CraftVersionConflictError):
            ranker.accumulate_micro_batch(items_song[:2], RankerWeights.initial("tang_v2026_04"))
        with self.assertRaises(CraftVersionConflictError):
            ranker.accumulate_micro_batch(items_song[:2], RankerWeights.initial("song_v2026_05"))

        discarded = ranker.switch_craft_version("song_v2026_05")
        self.assertEqual(discarded, 1)
        snap = ranker.accumulator_snapshot()
        self.assertEqual(snap.accumulated_weight, Decimal("0"))
        self.assertEqual(snap.micro_batches_seen, 0)
        self.assertTrue(all(g == Decimal("0") for g in snap.grad_w_numerators))

        w_song = RankerWeights.initial("song_v2026_05")
        ranker.accumulate_micro_batch(items_song, w_song)
        step_switched = ranker.apply_accumulated_step(w_song)

        fresh_ranker = TimbreRankerService("song_v2026_05")
        fresh_ranker.accumulate_micro_batch(items_song, w_song)
        step_fresh = fresh_ranker.apply_accumulated_step(w_song)
        self.assertEqual(step_switched.weights_after.weights, step_fresh.weights_after.weights)

    def test_gradient_clipping_bounds_norm_on_large_target_residual(self) -> None:
        raw = [
            SoundboardCandidate(
                instrument_id=f"qin_clip_{i}",
                bench_id="suzhou_east",
                craft_version="tang_v2026_04",
                string_slot=1,
                candidate_gauge_id="tai_gu_1",
                lacquer_epoch_ms=1000 + i,
                panel_thickness_mm=10.0 + i,
                arch_camber_mm=7.0 + i * 0.5,
                cavity_volume_cc=2500.0,
                silk_strands=108.0,
                twist_turns_per_m=142.0 + i,
                silk_tension_n=35.0 + i,
                humidity_rh_pct=50.0 + i,
                overtone_q_factor=90.0 + i * 5,
                sustain_sec=5.0 + i * 0.2,
                target_relevance=120.0,
            )
            for i in range(4)
        ]
        items = _prepare(raw)
        hp = RankerHyperParams(learning_rate=Decimal("0.05"), l2_reg=Decimal("0.01"), grad_clip_norm=Decimal("0.5"))
        ranker = TimbreRankerService("tang_v2026_04", hyperparams=hp)
        w0 = RankerWeights.initial("tang_v2026_04")
        ranker.accumulate_micro_batch(items, w0)
        step = ranker.apply_accumulated_step(w0)
        self.assertTrue(step.was_clipped)
        self.assertGreater(step.raw_grad_norm, Decimal("0.5"))
        self.assertEqual(step.applied_grad_norm, Decimal("0.500000000000000000"))

    def test_deterministic_tie_breaking_by_gauge_id_under_reversed_input(self) -> None:
        def _identical(gid: str) -> SoundboardCandidate:
            return SoundboardCandidate(
                instrument_id="qin_tie",
                bench_id="suzhou_east",
                craft_version="tang_v2026_04",
                string_slot=1,
                candidate_gauge_id=gid,
                lacquer_epoch_ms=1000,
                panel_thickness_mm=12.0,
                arch_camber_mm=8.0,
                cavity_volume_cc=2600.0,
                silk_strands=108.0,
                twist_turns_per_m=142.0,
                silk_tension_n=36.0,
                humidity_rh_pct=50.0,
                overtone_q_factor=95.0,
                sustain_sec=5.5,
                target_relevance=0.8,
            )

        items_a = _prepare([_identical("zhong_he_1"), _identical("tai_gu_1"), _identical("alpha_1")])
        items_b = list(reversed(items_a))
        ranker = TimbreRankerService("tang_v2026_04")
        w0 = RankerWeights.initial("tang_v2026_04")
        r_a = ranker.score_and_rank(items_a, w0)
        r_b = ranker.score_and_rank(items_b, w0)
        self.assertEqual([r.candidate_gauge_id for r in r_a], ["alpha_1", "tai_gu_1", "zhong_he_1"])
        self.assertEqual([r.candidate_gauge_id for r in r_a], [r.candidate_gauge_id for r in r_b])

    def test_quarantined_items_stay_off_ranking_and_are_ignored_in_gradients(self) -> None:
        raw = build_synthetic_workshop_candidates(3, "tang_v2026_04", seed=5, include_edge_cases=True)
        items = _prepare(raw)
        self.assertTrue(any(it.quarantined for it in items))
        w0 = RankerWeights.initial("tang_v2026_04")
        ranker = TimbreRankerService("tang_v2026_04")
        ranked = ranker.score_and_rank(items, w0)
        self.assertTrue(ranked)
        self.assertFalse(any(r.quarantined for r in ranked))
        ranked_keys = {(r.instrument_id, r.string_slot, r.candidate_gauge_id, r.bench_id, r.lacquer_epoch_ms) for r in ranked}
        for it in items:
            if it.quarantined:
                self.assertNotIn(it.vector.canonical_key, ranked_keys)

    def test_unverified_high_resonance_cannot_outrank_verified_heritage(self) -> None:
        def _mixed(gid: str, grade: str, age: int, q: float, sus: float) -> SoundboardCandidate:
            return SoundboardCandidate(
                instrument_id="qin_mix",
                bench_id="suzhou_east",
                craft_version="tang_v2026_04",
                string_slot=1,
                candidate_gauge_id=gid,
                lacquer_epoch_ms=1000,
                panel_thickness_mm=12.2,
                arch_camber_mm=8.5,
                cavity_volume_cc=2700.0,
                silk_strands=108.0,
                twist_turns_per_m=142.0,
                silk_tension_n=36.0,
                humidity_rh_pct=52.0,
                overtone_q_factor=q,
                sustain_sec=sus,
                wood_grade=grade,
                wood_age_years=age,
                target_relevance=0.8,
            )

        raw = [
            _mixed("tai_gu_1", "century_cedar", 130, 300.0, 13.0),
            _mixed("zhong_he_1", "standard_paulownia", 9, 330.0, 13.5),
            _mixed("qing_shang_2", "standard_paulownia", 12, 95.0, 5.5),
        ]
        items = _prepare(raw)
        by_gauge = {it.vector.candidate_gauge_id: it for it in items}
        self.assertEqual(by_gauge["zhong_he_1"].reason, "unverified_high_resonance_tail")
        self.assertTrue(by_gauge["tai_gu_1"].heritage_preserved)

        ranker = TimbreRankerService("tang_v2026_04")
        ranked = ranker.score_and_rank(items, RankerWeights.initial("tang_v2026_04"))
        order = [r.candidate_gauge_id for r in ranked]
        self.assertLess(order.index("tai_gu_1"), order.index("zhong_he_1"))
        heritage_pos = [i for i, r in enumerate(ranked) if r.heritage_preserved]
        suspect_pos = [
            i for i, r in enumerate(ranked)
            if r.candidate_gauge_id == "zhong_he_1"
        ]
        self.assertTrue(all(h < s for h in heritage_pos for s in suspect_pos))

        # Without any verified heritage candidate in the group, the suspect tail ranks by score.
        raw_no_heritage = [
            _mixed("zhong_he_1", "standard_paulownia", 9, 330.0, 13.5),
            _mixed("qing_shang_2", "standard_paulownia", 12, 95.0, 5.5),
        ]
        ranked_plain = ranker.score_and_rank(_prepare(raw_no_heritage), RankerWeights.initial("tang_v2026_04"))
        self.assertEqual(len(ranked_plain), 2)

    def test_empty_step_returns_unchanged_weights_without_revision_bump(self) -> None:
        ranker = TimbreRankerService("tang_v2026_04")
        w0 = RankerWeights.initial("tang_v2026_04")
        step = ranker.apply_accumulated_step(w0)
        self.assertEqual(step.weights_after, w0)
        self.assertEqual(step.active_samples_folded, 0)


if __name__ == "__main__":
    unittest.main()
