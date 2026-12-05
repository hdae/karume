/**
 * The judgement of the draft-parity check: the drafts of the cases together match the torch
 * drafter's in at least {@link MATCH_FLOOR} of the positions, and no case's drafts are stuck (at
 * least {@link distinctFloorOf} distinct ids).
 *
 * MUST: the floor is the check's, not a measurement — it MUST NOT be moved to what a run measured
 * (the regular E2B drafter's check, `e2e_gemma4_drafter_test.ts`, holds the same floor).
 *
 * The rate of a target that routes experts (a graph with `expert_linear` — 26B A4B sends each row
 * to 8 of 128 experts) is recorded as a measurement and not judged. Where torch's last picked and
 * first unpicked router probabilities are closer than f32 summation-order noise, the runtime picks
 * another expert; every later row attends to that row, so the target's K/V the drafter reads leave
 * torch's, and drafts whose top two candidates are close swap. The torch drafter fed the runtime's
 * K/V gives the runtime's drafts, so such a rate measures the router's near ties, not the port. The
 * distinct floor still holds for such a target, the floor itself stays where it is for every other
 * target, and 26B's drafter is checked against the floor on the model cut after 12 layers
 * (`e2e_gemma4_26b_cut_drafter_test.ts`).
 *
 * MUST: zero module side effects (no execution at import, no global mutable state — CLAUDE.md).
 */

import type { DrafterGolden } from "./golden.ts";

/** The least share of matching drafts over the cases together (the denominator: cases × cycles × k). */
export const MATCH_FLOOR = 0.99;

/**
 * The distinct-draft floor of a case where the torch drafter's own drafts are varied enough: a stuck
 * drafter exit emits a handful of ids and could still match a degenerate continuation.
 */
export const DISTINCT_FLOOR = 32;

/**
 * The distinct-draft floor of one golden: {@link DISTINCT_FLOOR}, or the torch drafter's own
 * distinct count where its golden repeats itself — 12B's short-en continuation cycles through 14 ids
 * and its torch drafts hold 21, so 32 would reject the reference itself.
 */
export const distinctFloorOf = (golden: Pick<DrafterGolden, "draft">): number =>
  Math.min(DISTINCT_FLOOR, new Set(golden.draft).size);

/** What the judgement reads of one case. */
export type JudgedCase = {
  readonly total: number;
  readonly drafts: number;
  readonly distinct: number;
  readonly distinctFloor: number;
};

/** Whether a case's drafts reach its distinct floor. */
export const distinctHolds = (counts: Pick<JudgedCase, "distinct" | "distinctFloor">): boolean =>
  counts.distinct >= counts.distinctFloor;

export type DraftParityJudgement = {
  /** Matching drafts over the cases. */
  readonly matched: number;
  /** Drafts compared over the cases. */
  readonly drafts: number;
  /** matched ÷ drafts (0 when nothing was compared). */
  readonly rate: number;
  /** Whether {@link rate} reaches {@link MATCH_FLOOR} over at least one compared draft. */
  readonly rateHolds: boolean;
  /** Whether the rate is judged: false for a target that routes experts (a measurement then). */
  readonly rateJudged: boolean;
  /** The positions (in the order given) of the cases under their distinct floor. */
  readonly distinctShort: readonly number[];
  /**
   * At least one case, the rate holds (when it is judged) and every case reaches its distinct
   * floor.
   */
  readonly holds: boolean;
};

/** What the judgement reads of the target (an opened `DraftPair` carries it). */
export type JudgedTarget = {
  /** Whether the target graph routes rows to experts (it has `expert_linear` nodes). */
  readonly routedExperts: boolean;
};

/** Judges the cases of one run together. No case is no pass. */
export const judgeDraftParity = (
  cases: readonly JudgedCase[],
  target: JudgedTarget,
): DraftParityJudgement => {
  const matched = cases.reduce((sum, counts) => sum + counts.total, 0);
  const drafts = cases.reduce((sum, counts) => sum + counts.drafts, 0);
  const rate = drafts > 0 ? matched / drafts : 0;
  const rateHolds = drafts > 0 && rate >= MATCH_FLOOR;
  const rateJudged = !target.routedExperts;
  const distinctShort = cases.flatMap((counts, index) => (distinctHolds(counts) ? [] : [index]));
  return {
    matched,
    drafts,
    rate,
    rateHolds,
    rateJudged,
    distinctShort,
    holds: cases.length > 0 && (rateHolds || !rateJudged) && distinctShort.length === 0,
  };
};
