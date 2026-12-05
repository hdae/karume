/**
 * `@karume/gemma4-drafter-check` (private) — the draft-parity check of the Gemma 4 MTP drafter: its
 * drafts, teacher-forced along the golden continuation, against the torch drafter's. One
 * implementation shared by the QAT mirror e2e (`packages/e2e/tests/e2e_gemma4_qat_mirror_test.ts`)
 * and the workbench's `gemma4-draft-parity` entry. The caller opens the containers, acquires the
 * device and reads the golden files; this package holds what is the same in both.
 */

export {
  DRAFTER_CASES,
  type DrafterCase,
  type DrafterGolden,
  drafterGoldenPath,
  parseDrafterGolden,
} from "./src/golden.ts";
export {
  type DraftComponent,
  type DraftPair,
  type DraftPairOptions,
  type DraftTarget,
  openDraftPair,
} from "./src/pair.ts";
export {
  type DraftCaseCounts,
  type DraftCaseOptions,
  type DraftCaseProgress,
  type DraftMismatch,
  type DraftState,
  runDraftCase,
} from "./src/case.ts";
export {
  DISTINCT_FLOOR,
  distinctFloorOf,
  distinctHolds,
  type DraftParityJudgement,
  type JudgedCase,
  type JudgedTarget,
  judgeDraftParity,
  MATCH_FLOOR,
} from "./src/judgement.ts";
