/**
 * The request, the reference quant, the `data` and the summary of the Gemma 4 draft-parity check
 * (`gemma4-draft-parity`): the q4_0 QAT line's MTP drafter, teacher-forced along the torch drafter's
 * golden continuation, against the torch drafter's drafts — the counts, the floors and the verdict
 * of `@karume/gemma4-drafter-check`, the code case ⑤ of the QAT mirror e2e runs. Pure, so `vp test`
 * covers it.
 *
 * SPEC: docs/spec/workbench.md#the-gemma-4-draft-paritys-record
 */

import type { Manifest } from "@karume/hub";
import {
  DRAFTER_CASES,
  type DraftCaseCounts,
  type DrafterCase,
  distinctHolds,
  judgeDraftParity,
  MATCH_FLOOR,
} from "@karume/gemma4-drafter-check";
import type { MountName } from "@karume/local-distributions/mounts";
import type { SessionOptions } from "@karume/runtime";
import type { EntryResult } from "@karume/sweep-app-support/record";

import type { DistributionFacts, TestAssetFacts } from "../entry.ts";
import { MODELS_VERSION } from "../session-ab/data.ts";

/** The format of the entry's `data`. */
export const DRAFT_PARITY_FORMAT = "karume-gemma4-draft-parity/5";

/** The mount of the q4_0 QAT line, whose models carry the MTP drafters. */
export const MOUNT = "gemma4-qat" satisfies MountName;

/** The models the entry reads, the default first (26B A4B: the one a 12 GB GPU cannot hold). */
export const MODELS = ["26b", "12b", "e4b", "e2b"] as const;
export type DraftParityModel = (typeof MODELS)[number];

/** How the target's full state slots are stored: f32 (the e2e's) or f16 (a 16 GB card may need it). */
export const FULL_STATE_STORAGES = ["f32", "f16"] as const;
export type FullStateStorage = (typeof FULL_STATE_STORAGES)[number];

/** The manifest's roles of the two containers the check opens. */
export const TARGET_ROLE = "model";
export const DRAFTER_ROLE = "drafter";

/**
 * The model's reference quant: the manifest's default quant, which must declare an empty session
 * (the reference summation order the e2e runs) and both roles. Anything else is an error that names
 * the manifest (`manifestPath`).
 */
export const referenceQuant = (manifest: Manifest, model: string, manifestPath: string): string => {
  const entry = Object.hasOwn(manifest.models, model) ? manifest.models[model] : undefined;
  if (entry === undefined) throw new Error(`${manifestPath} has no model '${model}'`);
  const name = entry.defaultQuant;
  const quant = Object.hasOwn(entry.quants, name) ? entry.quants[name] : undefined;
  if (quant === undefined) {
    throw new Error(`${manifestPath}: ${model}'s default quant '${name}' is not declared`);
  }
  if (Object.keys(quant.session).length > 0) {
    throw new Error(
      `${manifestPath}: ${model}'s default quant '${name}' declares the session ${JSON.stringify(quant.session)} — the draft-parity check runs the reference quant, whose session is empty`,
    );
  }
  for (const role of [TARGET_ROLE, DRAFTER_ROLE]) {
    if (!Object.hasOwn(quant.weights, role)) {
      throw new Error(
        `${manifestPath}: ${model}'s default quant '${name}' names no '${role}' weights`,
      );
    }
  }
  return name;
};

/** The options both Sessions are built with (the drafter's add the borrowed table). */
export const sessionOptionsOf = (storage: FullStateStorage): SessionOptions =>
  storage === "f16" ? { fullStateStorage: "f16" } : {};

/** What one run checks. */
export type DraftParityRequest = {
  readonly mount: typeof MOUNT;
  readonly model: DraftParityModel;
  /** The reference quant (the manifest's default). */
  readonly quant: string;
  /** The cases, in the order they ran. */
  readonly cases: readonly DrafterCase[];
  readonly fullStateStorage: FullStateStorage;
  /** The target Session's options (the drafter's add the borrowed table). */
  readonly session: SessionOptions;
  /** Whether each case's hidden states handed to the drafter are recorded. */
  readonly recordHidden: boolean;
  /** Whether the case's target state slots the drafter reads are recorded (one case only). */
  readonly recordStates: boolean;
};

/** Whether a request is the e2e's configuration: all three cases, f32 full states. */
export const isE2eConfiguration = (request: DraftParityRequest): boolean =>
  request.fullStateStorage === "f32" && DRAFTER_CASES.every((name) => request.cases.includes(name));

/** A golden as the record carries it: the test-asset file's facts and the sha256 of its bytes. */
export type GoldenFacts = TestAssetFacts & { readonly sha256: string };

/** A case's hidden states as the record carries them. */
export type RecordedHidden = {
  readonly dtype: "f32";
  /** [cycles, hidden size]. */
  readonly shape: readonly [number, number];
  /** The rows' little-endian f32 bytes, row = cycle, in base64 (standard alphabet, padded). */
  readonly base64: string;
};

/** One state slot the drafter reads, as the record carries it. */
export type RecordedState = {
  /** The slot's name in the graphs. */
  readonly name: string;
  /** The slot's storage on the GPU; the bytes are as stored. */
  readonly dtype: "f32" | "f16";
  /** Whether the slot belongs to a sliding-window layer. */
  readonly sliding: boolean;
  /** The logical rows kept, [start, end). */
  readonly rows: readonly [number, number];
  /** [heads, end - start, depth]. */
  readonly shape: readonly [number, number, number];
  /** The rows' raw little-endian bytes, head-major, then row, then depth, in base64. */
  readonly base64: string;
};

/** One case in the data. */
export type DraftParityCase = Omit<DraftCaseCounts, "hidden" | "states"> & {
  readonly name: DrafterCase;
  readonly golden: GoldenFacts;
  /** Whether the drafts reach the case's distinct floor. */
  readonly distinctHolds: boolean;
  /** Row c: the hidden the drafter was given at cycle c; present only when the run asked for it. */
  readonly hidden?: RecordedHidden;
  /** The target's state slots the drafter reads, every row a cycle read; present only when asked. */
  readonly states?: readonly RecordedState[];
};

/** The `data` of a run. */
export type DraftParityData = {
  readonly format: typeof DRAFT_PARITY_FORMAT;
  readonly request: DraftParityRequest;
  /** Whether the run is the e2e's configuration (all three cases, f32 full states). */
  readonly e2eConfiguration: boolean;
  readonly distribution: DistributionFacts;
  /** The sha256 of each container's part 0 (its two documents name every block's sha256). */
  readonly containers: { readonly model: string; readonly drafter: string };
  readonly modelsVersion: string;
  /** Whether the target graph routes rows to experts (the pair's `routedExperts`). */
  readonly routedExperts: boolean;
  readonly cases: readonly DraftParityCase[];
  /** The cases together. */
  readonly total: {
    readonly matched: number;
    readonly drafts: number;
    readonly rate: number;
    readonly floor: number;
    /** Whether the rate is held to the floor (not for a target that routes experts). */
    readonly rateJudged: boolean;
  };
};

/** Bytes per `btoa` call: a multiple of 3, so the pieces join with no padding between them. */
const BASE64_CHUNK = 3 * 8192;

/** `bytes` in base64, a chunk at a time (no per-byte concatenation). */
const base64OfBytes = (bytes: Uint8Array<ArrayBuffer>): string => {
  const pieces: string[] = [];
  for (let offset = 0; offset < bytes.length; offset += BASE64_CHUNK) {
    pieces.push(btoa(String.fromCharCode(...bytes.subarray(offset, offset + BASE64_CHUNK))));
  }
  return pieces.join("");
};

/** `values` as little-endian f32 bytes in base64. */
const base64OfF32 = (values: Float32Array<ArrayBuffer>): string => {
  // The bit patterns as integers, written little-endian whatever the platform's order.
  const bits = new Uint32Array(values.buffer, values.byteOffset, values.length);
  const view = new DataView(new ArrayBuffer(values.length * 4));
  bits.forEach((word, index) => view.setUint32(index * 4, word, true));
  return base64OfBytes(new Uint8Array(view.buffer));
};

/** A case's kept hidden states (cycles rows) as the record carries them. */
const recordedHidden = (hidden: Float32Array<ArrayBuffer>, cycles: number): RecordedHidden => {
  if (hidden.length % cycles !== 0) {
    throw new Error(`${hidden.length} hidden values do not split into ${cycles} cycles`);
  }
  return { dtype: "f32", shape: [cycles, hidden.length / cycles], base64: base64OfF32(hidden) };
};

/** The data of a finished run. */
export const draftParityData = (input: {
  readonly request: DraftParityRequest;
  readonly distribution: DistributionFacts;
  readonly containers: DraftParityData["containers"];
  readonly routedExperts: boolean;
  readonly cases: readonly (DraftCaseCounts & {
    readonly name: DrafterCase;
    readonly golden: GoldenFacts;
  })[];
}): DraftParityData => {
  const { routedExperts } = input;
  const { matched, drafts, rate, rateJudged } = judgeDraftParity(input.cases, { routedExperts });
  return {
    format: DRAFT_PARITY_FORMAT,
    request: input.request,
    e2eConfiguration: isE2eConfiguration(input.request),
    distribution: input.distribution,
    containers: input.containers,
    modelsVersion: MODELS_VERSION,
    routedExperts,
    cases: input.cases.map(({ hidden, states, ...counts }) => ({
      ...counts,
      distinctHolds: distinctHolds(counts),
      ...(hidden === undefined ? {} : { hidden: recordedHidden(hidden, counts.cycles) }),
      ...(states === undefined
        ? {}
        : {
            states: states.map(({ bytes, ...slot }) => ({
              ...slot,
              base64: base64OfBytes(bytes),
            })),
          }),
    })),
    total: { matched, drafts, rate, floor: MATCH_FLOOR, rateJudged },
  };
};

const percent = (value: number, digits: number): string => `${(value * 100).toFixed(digits)}%`;

/** The rate's standing: held to the floor, or a measurement for a target that routes experts. */
const floorClause = (data: DraftParityData): string =>
  data.total.rateJudged
    ? `floor ${percent(MATCH_FLOOR, 0)}`
    : `a measurement, not held to the ${percent(MATCH_FLOOR, 0)} floor: the target routes experts`;

const firstLine = (data: DraftParityData): string => {
  const { request } = data;
  const what = `${request.model} / ${request.quant}`;
  const shape = `${request.cases.length} of ${DRAFTER_CASES.length} cases, ${request.fullStateStorage} full states`;
  const which = data.e2eConfiguration ? "the e2e's configuration" : "not the e2e's configuration";
  return `${what}: ${which} (${shape}) — drafts against the torch drafter's goldens, ${floorClause(data)}`;
};

const caseLine = (result: DraftParityCase): string =>
  `${result.name}: T=${result.promptLength} · capacity ${result.capacity} · match ${result.total}/${result.drafts}` +
  ` (per step ${result.perStep.map((hits) => percent(hits / result.cycles, 1)).join(" / ")})` +
  ` · distinct ${result.distinct} (floor ${result.distinctFloor}${result.distinctHolds ? "" : ", under it"})` +
  ` · ${result.milliseconds.toFixed(0)} ms`;

/** The mismatches the summary lists of a case. */
const LISTED_MISMATCHES = 8;

/** A case's mismatches, when it has any: the cycles they fall in and the first few. */
const mismatchLines = (result: DraftParityCase): readonly string[] => {
  const { mismatches } = result;
  if (mismatches.length === 0) return [];
  const cycles = [...new Set(mismatches.map(({ cycle }) => cycle))];
  const listed = mismatches
    .slice(0, LISTED_MISMATCHES)
    .map(({ cycle, step, golden, drafted }) => `${cycle}.${step} ${golden}→${drafted}`);
  return [
    `${result.name}: mismatches in ${cycles.length} of ${result.cycles} cycles` +
      ` (first ${cycles[0]}, last ${cycles.at(-1)}) · ${listed.join(", ")}`,
  ];
};

/** The cases' recorded hidden states, when the run recorded them: their shape per case. */
const hiddenLines = (data: DraftParityData): readonly string[] => {
  const recorded = data.cases.flatMap(({ name, hidden }) =>
    hidden === undefined ? [] : [`${name} [${hidden.shape.join(", ")}]`],
  );
  return recorded.length === 0 ? [] : [`hidden states recorded: ${recorded.join(" · ")}`];
};

/** The cases' recorded state slots, when the run recorded them: each slot's shape and dtype. */
const stateLines = (data: DraftParityData): readonly string[] => {
  const recorded = data.cases.flatMap(({ name, states }) =>
    states === undefined
      ? []
      : [
          `${name}: ${states.map((slot) => `${slot.name} [${slot.shape.join(", ")}] ${slot.dtype}`).join(" · ")}`,
        ],
  );
  return recorded.length === 0 ? [] : [`state slots recorded: ${recorded.join(" · ")}`];
};

/** The result of a run: `pass` when the judgement holds over the cases that ran. */
export const draftParityResult = (data: DraftParityData): EntryResult => {
  const judgement = judgeDraftParity(data.cases, data);
  const { matched, drafts, rate } = data.total;
  const reasons = [
    ...(judgement.rateHolds || !judgement.rateJudged
      ? []
      : [`under the ${percent(MATCH_FLOOR, 0)} floor`]),
    ...judgement.distinctShort.map(
      (index) => `${data.cases[index]?.name ?? index} under its distinct floor`,
    ),
  ];
  return {
    verdict: judgement.holds ? "pass" : "fail",
    summary: [
      firstLine(data),
      ...data.cases.flatMap((result) => [caseLine(result), ...mismatchLines(result)]),
      ...hiddenLines(data),
      ...stateLines(data),
      `total: ${matched}/${drafts} = ${percent(rate, 2)}${judgement.rateJudged ? "" : ` (${floorClause(data)})`} · ${judgement.holds ? "pass" : `fail (${reasons.join("; ")})`}`,
    ],
    data,
  };
};
