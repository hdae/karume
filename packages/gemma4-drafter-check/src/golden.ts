/**
 * The torch drafter's goldens of the draft-parity check: where a case's file lies under the
 * test-asset root, and the file read into the three arrays the check compares against, with the
 * shape checks that make a malformed golden fail before a single run.
 *
 * A golden is the recipe output `drafter-golden.<case>.safetensors` of the series
 * `gemma4-<model>-qat-drafter` (`tools/export-recipes/gemma4/export_drafter.py`): `prompt` I32 `[T]`,
 * `tokens` I32 `[N + k]` (the golden continuation, the committed token of cycle c at index c) and
 * `draft` I32 `[N, k]` (the torch drafter's k draft tokens per cycle), k = {@link GEMMA4_DRAFT_STEPS}.
 *
 * MUST: zero module side effects (no execution at import, no global mutable state — CLAUDE.md).
 */

import { parseSafetensors, type SafetensorsFile } from "@karume/runtime";

import { GEMMA4_DRAFT_STEPS } from "../../models/src/gemma/speculative.ts";

/** The golden cases of the drafter series (`gemma4/export_drafter.py` GOLDEN_CASES), in run order. */
export const DRAFTER_CASES = ["short-en", "readme-recipes", "readme-exporter"] as const;
export type DrafterCase = (typeof DRAFTER_CASES)[number];

/**
 * The path of one case's golden relative to the test-asset root (`outputs/test-assets/`):
 * `goldens/gemma4-<model>-qat-drafter/drafter-golden.<case>.safetensors`.
 */
export const drafterGoldenPath = (model: string, name: DrafterCase): string =>
  `goldens/gemma4-${model}-qat-drafter/drafter-golden.${name}.safetensors`;

/** One golden as the check reads it. */
export type DrafterGolden = {
  /** The prompt's ids `[T]`. */
  readonly prompt: Int32Array<ArrayBuffer>;
  /** The golden continuation `[cycles + k]`: the token committed before cycle c is `tokens[c]`. */
  readonly tokens: Int32Array<ArrayBuffer>;
  /** The torch drafter's drafts `[cycles, k]`, row-major. */
  readonly draft: Int32Array<ArrayBuffer>;
  /** The number of draft cycles (`draft`'s first dimension). */
  readonly cycles: number;
};

const bufferOf = (bytes: Uint8Array<ArrayBuffer>): ArrayBuffer =>
  bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
    ? bytes.buffer
    : bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);

const i32Of = (file: SafetensorsFile, name: string, where: string): Int32Array<ArrayBuffer> => {
  const view = file.tensors.get(name);
  if (view === undefined) throw new Error(`${where}: the golden has no '${name}'`);
  if (view.dtype !== "I32") throw new Error(`${where}: golden '${name}' is ${view.dtype}, not I32`);
  return new Int32Array(file.buffer, view.byteOffset, view.byteLength / 4);
};

/**
 * Reads a golden file's bytes. Throws naming `where` (the case, or its path) when a tensor is
 * missing or not I32, when the prompt is empty, when `draft` is not `[cycles, k]` with at least one
 * cycle, and when `tokens` is not `cycles + k` long.
 */
export const parseDrafterGolden = (
  bytes: Uint8Array<ArrayBuffer>,
  where: string,
): DrafterGolden => {
  const file = parseSafetensors(bufferOf(bytes));
  const prompt = i32Of(file, "prompt", where);
  const tokens = i32Of(file, "tokens", where);
  const draft = i32Of(file, "draft", where);
  const shape = file.tensors.get("draft")?.shape ?? [];
  const [cycles, steps] = shape;
  if (shape.length !== 2 || cycles === undefined || steps === undefined) {
    throw new Error(
      `${where}: golden 'draft' has shape [${shape.join(", ")}], not [cycles, steps]`,
    );
  }
  if (steps !== GEMMA4_DRAFT_STEPS) {
    throw new Error(
      `${where}: golden 'draft' has ${steps} steps per cycle (the drafter takes ${GEMMA4_DRAFT_STEPS})`,
    );
  }
  if (cycles < 1) throw new Error(`${where}: golden 'draft' has no cycle`);
  if (cycles + GEMMA4_DRAFT_STEPS !== tokens.length) {
    throw new Error(
      `${where}: golden 'tokens' holds ${tokens.length} ids, not cycles + steps = ${cycles + GEMMA4_DRAFT_STEPS}`,
    );
  }
  if (prompt.length === 0) throw new Error(`${where}: golden 'prompt' is empty`);
  return { prompt, tokens, draft, cycles };
};
