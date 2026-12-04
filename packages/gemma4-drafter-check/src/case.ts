/**
 * One case of the draft-parity check: the prompt prefilled on the target in chunks, then per cycle
 * the target teacher-forced one golden token further and the drafter's k draft tokens taken from the
 * hidden of the row that produced the last committed token, every draft compared with the torch
 * drafter's at the same cycle and step. One generation context (and the drafter's borrowing context)
 * at a time; the borrower is disposed before the lender, whatever ends the case.
 *
 * The loop counts and does not judge (the floors are `./judgement.ts`).
 *
 * MUST: zero module side effects (no execution at import, no global mutable state — CLAUDE.md).
 */

import type { GenerationContext, Tensor } from "@karume/runtime";
import { ropeInputs } from "@karume/models/gemma";

import {
  GEMMA4_PER_LAYER_INPUTS,
  GEMMA4_SOFT_EMBEDS,
  GEMMA4_SOFT_MASK,
} from "../../models/src/gemma/admission.ts";
import {
  draftOnce,
  GEMMA4_DRAFT_STEPS,
  openDrafterContext,
} from "../../models/src/gemma/speculative.ts";
import { planPrefillChunks } from "../../models/src/generation/greedy.ts";

import type { DrafterGolden } from "./golden.ts";
import { distinctFloorOf } from "./judgement.ts";
import type { DraftPair } from "./pair.ts";

/** Graph inputs of the product (`gemma4/export_product.py`) the loop feeds besides RoPE. */
const INPUT_IDS = "input_ids";
const LAST_ROW = "last_row";

/** Where a case has got to: `cycle` of `cycles` done (0 once the prompt is prefilled). */
export type DraftCaseProgress = {
  readonly cycle: number;
  readonly cycles: number;
};

/** One compared draft that differs from the torch drafter's. */
export type DraftMismatch = {
  /** The cycle, 0-based. */
  readonly cycle: number;
  /** The step within the cycle's draft, 0-based. */
  readonly step: number;
  /** The torch drafter's token id. */
  readonly golden: number;
  /** This run's token id. */
  readonly drafted: number;
};

/** What one case counted. */
export type DraftCaseCounts = {
  /** The prompt's length T. */
  readonly promptLength: number;
  /** The capacity the generation context was created with: max(chunk length, T + cycles). */
  readonly capacity: number;
  readonly cycles: number;
  /** Per draft step, the cycles whose draft equals the torch drafter's. */
  readonly perStep: readonly number[];
  /** The matches over every step. */
  readonly total: number;
  /** The drafts compared: cycles × steps. */
  readonly drafts: number;
  /** Every compared draft that differs, in (cycle, step) order: `drafts - total` of them. */
  readonly mismatches: readonly DraftMismatch[];
  /** The distinct ids among the drafts. */
  readonly distinct: number;
  /** The least distinct count the case must reach ({@link distinctFloorOf}). */
  readonly distinctFloor: number;
  /** The wall time from creating the context to releasing it. */
  readonly milliseconds: number;
  /**
   * Present only when the case was run with {@link DraftCaseOptions.keepHidden}: cycles × hidden size
   * values, row c a copy of the hidden the drafter was given at cycle c.
   */
  readonly hidden?: Float32Array<ArrayBuffer>;
};

export type DraftCaseOptions = {
  /** Checked before the context is created, before every prefill chunk and before every cycle. */
  readonly signal?: AbortSignal;
  /** Told once the prompt is prefilled and after every cycle. */
  readonly onProgress?: (progress: DraftCaseProgress) => void;
  /** Keep a copy of the hidden handed to the drafter at every cycle ({@link DraftCaseCounts.hidden}). */
  readonly keepHidden?: boolean;
};

/** One target run; returns the hidden of the selected row (`last_row`). */
const runTarget = async (
  pair: DraftPair,
  context: GenerationContext,
  ids: Int32Array<ArrayBuffer>,
  positions: Int32Array<ArrayBuffer>,
  queryLength: number,
): Promise<Float32Array<ArrayBuffer>> => {
  const inputs: Record<string, Tensor> = {
    [INPUT_IDS]: { dtype: "i32", shape: [1, ids.length], data: ids },
    ...ropeInputs(pair.config.rope, positions),
    [LAST_ROW]: { dtype: "i32", shape: [1], data: Int32Array.of(queryLength - 1) },
  };
  if (pair.ple !== undefined) inputs[GEMMA4_PER_LAYER_INPUTS] = await pair.ple.gather([...ids]);
  // A graph with soft inputs takes them on every run: these rows hold no image.
  if (pair.softInputs) {
    inputs[GEMMA4_SOFT_EMBEDS] = {
      dtype: "f32",
      shape: [1, ids.length, pair.hiddenSize],
      data: new Float32Array(ids.length * pair.hiddenSize),
    };
    inputs[GEMMA4_SOFT_MASK] = {
      dtype: "bool",
      shape: [1, ids.length, 1],
      data: new Uint32Array(ids.length),
    };
  }
  const outputs = await pair.target.run(inputs, undefined, { context, queryLength });
  const hidden = outputs[pair.hiddenOutput];
  if (hidden === undefined || !(hidden.data instanceof Float32Array)) {
    throw new Error(`the target's hidden exit '${pair.hiddenOutput}' is not an f32 output`);
  }
  return hidden.data;
};

/** Runs one golden through `pair` and counts. Rejects with the signal's reason once it is aborted. */
export const runDraftCase = async (
  pair: DraftPair,
  golden: DrafterGolden,
  options: DraftCaseOptions = {},
): Promise<DraftCaseCounts> => {
  const { signal, onProgress, keepHidden } = options;
  const { chunkLength } = pair.config;
  const capacity = Math.max(chunkLength, golden.prompt.length + golden.cycles);
  const perStep = Array.from({ length: GEMMA4_DRAFT_STEPS }, () => 0);
  const distinct = new Set<number>();
  const mismatches: DraftMismatch[] = [];
  // A copy per cycle: the target's output buffer is not the caller's to hold on to.
  const kept =
    keepHidden === true
      ? new Float32Array(new ArrayBuffer(golden.cycles * pair.hiddenSize * 4))
      : undefined;
  signal?.throwIfAborted();
  const started = performance.now();
  const context = await pair.target.createGenerationContext({
    bindings: { [pair.capacitySymbol]: capacity },
    chunkLength,
  });
  try {
    const borrowed = await openDrafterContext(pair.drafter, context);
    try {
      let hidden: Float32Array<ArrayBuffer> | undefined;
      for (const chunk of planPrefillChunks(golden.prompt.length, chunkLength)) {
        signal?.throwIfAborted();
        const ids = new Int32Array(new ArrayBuffer(chunkLength * 4));
        const positions = new Int32Array(new ArrayBuffer(chunkLength * 4));
        for (let row = 0; row < chunk.queryLength; row += 1) {
          ids[row] = golden.prompt[chunk.position + row];
          positions[row] = chunk.position + row;
        }
        hidden = await runTarget(pair, context, ids, positions, chunk.queryLength);
      }
      onProgress?.({ cycle: 0, cycles: golden.cycles });
      for (let cycle = 0; cycle < golden.cycles; cycle += 1) {
        signal?.throwIfAborted();
        const position = golden.prompt.length + cycle;
        if (cycle > 0) {
          hidden = await runTarget(
            pair,
            context,
            Int32Array.of(golden.tokens[cycle - 1]),
            Int32Array.of(position - 1),
            1,
          );
        }
        if (hidden === undefined) throw new Error("the prompt prefilled no row");
        kept?.set(hidden, cycle * pair.hiddenSize);
        const draft = await draftOnce(pair.drafter, borrowed, {
          token: golden.tokens[cycle],
          hidden,
          position,
        });
        for (let step = 0; step < GEMMA4_DRAFT_STEPS; step += 1) {
          distinct.add(draft[step]);
          const expected = golden.draft[cycle * GEMMA4_DRAFT_STEPS + step];
          if (draft[step] === expected) {
            perStep[step] += 1;
          } else {
            mismatches.push({ cycle, step, golden: expected, drafted: draft[step] });
          }
        }
        onProgress?.({ cycle: cycle + 1, cycles: golden.cycles });
      }
    } finally {
      // MUST: the borrower first (the lender context refuses to dispose while it is borrowed).
      await borrowed.dispose();
    }
  } finally {
    await context.dispose();
  }
  return {
    promptLength: golden.prompt.length,
    capacity,
    cycles: golden.cycles,
    perStep,
    total: perStep.reduce((sum, hits) => sum + hits, 0),
    drafts: golden.cycles * GEMMA4_DRAFT_STEPS,
    mismatches,
    distinct: distinct.size,
    distinctFloor: distinctFloorOf(golden),
    milliseconds: performance.now() - started,
    ...(kept === undefined ? {} : { hidden: kept }),
  };
};
