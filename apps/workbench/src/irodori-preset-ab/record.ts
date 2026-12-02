/**
 * The request, the per-case verdict, the `data` and the summary of an Irodori preset A/B
 * (`irodori-preset-ab`): the practical preset's step-1 latent against its reference partner's on the
 * device at hand. The distance is a measurement; the verdict reads only what holds on any device —
 * the practical preset repeats itself bit for bit, differs from the reference in at least one bit,
 * stays finite, and its `dit` runs take the integer route while the reference's do not. No band and
 * no other machine's distance is embedded. Pure, so `vp test` covers it.
 *
 * SPEC: docs/spec/workbench.md#the-irodori-preset-abs-record
 */

import type { MountName } from "@karume/local-distributions/mounts";
import type { EntryResult } from "@karume/sweep-app-support/record";

import type { DistributionFacts } from "../entry.ts";
import { MODELS_VERSION } from "../session-ab/data.ts";

import { type AbCase, CASES, type CaseName, DURATION_SECONDS, SEED } from "./cases.ts";
import { maxAbs, nonFiniteCount, relRms, sameBits } from "./compare.ts";
import type { Step1Observation } from "./observe.ts";
import type { RouteCounts } from "./route.ts";

/** The format of the entry's `data`. */
export const PRESET_AB_FORMAT = "karume-irodori-preset-ab/1";

/**
 * The practical preset: int8 weights with `linearCompute: "a8"` (the one the repository's self A/B
 * check of Irodori runs on every model, the MeanFlow model's included, whose default preset is `i8`).
 */
export const PRACTICAL_PRESET = "i8-a8";

/** The models the entry reads, the default first. */
export const MODELS = ["v4.1-small", "v4-large", "v4.1-small-mf"] as const;
export type IrodoriModel = (typeof MODELS)[number];

/** The mount that holds each model's mirror. */
export const MODEL_MOUNTS = {
  "v4.1-small": "irodori-v4.1",
  "v4-large": "irodori-v4-large",
  "v4.1-small-mf": "irodori-v4.1-mf",
} as const satisfies Readonly<Record<IrodoriModel, MountName>>;

/** The `case` parameter's choices, the default first. */
export const CASE_CHOICES = ["both", "no-ref", "caption"] as const;
export type CaseChoice = (typeof CASE_CHOICES)[number];

/** The cases a choice runs, in the order of {@link CASES}. */
export const casesOf = (choice: CaseChoice): readonly AbCase[] =>
  CASES.filter(({ name }) => choice === "both" || name === choice);

/** What one run observes. */
export type PresetAbRequest = {
  readonly mount: MountName;
  readonly model: IrodoriModel;
  readonly cases: readonly CaseName[];
  readonly practical: string;
  /** The reference partner, read from the manifest. */
  readonly reference: string;
  readonly seed: number;
  readonly durationSeconds: number;
};

/** The parts of a case's verdict; it passes only when every one holds. */
export type CaseChecks = {
  /** The two practical observations are bit-identical. */
  readonly practicalRepeats: boolean;
  /** The practical latent differs from the reference latent in at least one bit. */
  readonly differsFromReference: boolean;
  /** No latent of the case holds a NaN or an infinity. */
  readonly finite: boolean;
  /** Every practical `dit` run dispatched at least one integer GEMM and no float linear. */
  readonly practicalIntegerRoute: boolean;
  /** No reference `dit` run dispatched an integer GEMM. */
  readonly referenceWithoutIntegerGemm: boolean;
};

/** One case in the data. */
export type CaseResult = {
  readonly name: CaseName;
  /** The step-1 latent's shape, `[frames, latentDim]`. */
  readonly latentShape: readonly number[];
  /** ‖p − r‖₂ / ‖r‖₂ of the first practical latent against the reference; `null` when not finite. */
  readonly relRms: number | null;
  /** max |p − r| of the same two latents; `null` when not finite. */
  readonly maxAbs: number | null;
  /** Whether the two practical latents are bit-identical. */
  readonly practicalBitIdentical: boolean;
  /** Whether the first practical latent and the reference latent are bit-identical. */
  readonly referenceBitIdentical: boolean;
  /** The NaN and infinity elements of each latent: the two practical ones in order, the reference's. */
  readonly nonFinite: {
    readonly practical: readonly [number, number];
    readonly reference: number;
  };
  /** The route of every `dit` run up to the capture, per observation. */
  readonly dit: {
    readonly practical: readonly [readonly RouteCounts[], readonly RouteCounts[]];
    readonly reference: readonly RouteCounts[];
  };
  readonly checks: CaseChecks;
  readonly verdict: "pass" | "fail";
};

const finiteOrNull = (value: number): number | null => (Number.isFinite(value) ? value : null);

const sameShape = (left: readonly number[], right: readonly number[]): boolean =>
  left.length === right.length && left.every((size, index) => size === right[index]);

/**
 * The result of one case from its three observations. Latents of different shapes are an error:
 * they are not the same observation.
 */
export const caseResult = (
  name: CaseName,
  observations: {
    readonly practical: readonly [Step1Observation, Step1Observation];
    readonly reference: Step1Observation;
  },
): CaseResult => {
  const [first, second] = observations.practical;
  const { reference } = observations;
  for (const other of [second, reference]) {
    if (!sameShape(first.shape, other.shape)) {
      throw new Error(
        `Case ${name}: the latents' shapes differ ([${first.shape.join(", ")}] and [${other.shape.join(", ")}])`,
      );
    }
  }
  const nonFinite = {
    practical: [nonFiniteCount(first.latent), nonFiniteCount(second.latent)] as const,
    reference: nonFiniteCount(reference.latent),
  };
  const practicalBitIdentical = sameBits(first.latent, second.latent);
  const referenceBitIdentical = sameBits(first.latent, reference.latent);
  const practicalRuns = [...first.dit, ...second.dit];
  const checks: CaseChecks = {
    practicalRepeats: practicalBitIdentical,
    differsFromReference: !referenceBitIdentical,
    finite: nonFinite.practical[0] + nonFinite.practical[1] + nonFinite.reference === 0,
    practicalIntegerRoute:
      practicalRuns.length > 0 &&
      practicalRuns.every(({ integerGemm, floatLinear }) => integerGemm > 0 && floatLinear === 0),
    referenceWithoutIntegerGemm:
      reference.dit.length > 0 && reference.dit.every(({ integerGemm }) => integerGemm === 0),
  };
  return {
    name,
    latentShape: [...first.shape],
    relRms: finiteOrNull(relRms(first.latent, reference.latent)),
    maxAbs: finiteOrNull(maxAbs(first.latent, reference.latent)),
    practicalBitIdentical,
    referenceBitIdentical,
    nonFinite,
    dit: { practical: [first.dit, second.dit], reference: reference.dit },
    checks,
    verdict: Object.values(checks).every(Boolean) ? "pass" : "fail",
  };
};

/** The `data` of a run. */
export type PresetAbData = {
  readonly format: typeof PRESET_AB_FORMAT;
  readonly request: PresetAbRequest;
  readonly distribution: DistributionFacts;
  readonly modelsVersion: string;
  /** In the order they ran. */
  readonly cases: readonly CaseResult[];
};

/** The data of a finished run. */
export const presetAbData = (input: {
  readonly request: PresetAbRequest;
  readonly distribution: DistributionFacts;
  readonly cases: readonly CaseResult[];
}): PresetAbData => ({
  format: PRESET_AB_FORMAT,
  request: input.request,
  distribution: input.distribution,
  modelsVersion: MODELS_VERSION,
  cases: input.cases,
});

/** The request of one run. */
export const presetAbRequest = (input: {
  readonly model: IrodoriModel;
  readonly cases: readonly AbCase[];
  readonly reference: string;
}): PresetAbRequest => ({
  mount: MODEL_MOUNTS[input.model],
  model: input.model,
  cases: input.cases.map(({ name }) => name),
  practical: PRACTICAL_PRESET,
  reference: input.reference,
  seed: SEED,
  durationSeconds: DURATION_SECONDS,
});

const scientific = (value: number | null): string =>
  value === null ? "not finite" : value.toExponential(4);

const yesNo = (value: boolean): string => (value ? "yes" : "no");

/** The runs of one observation grouped by their counts: `3 runs × 245 integer GEMM, …`. */
const routeText = (runs: readonly RouteCounts[]): string => {
  const groups = new Map<string, number>();
  for (const { integerGemm, quantizeRows, floatLinear } of runs) {
    const text = `${integerGemm} integer GEMM, ${quantizeRows} quantize_rows, ${floatLinear} float linear`;
    groups.set(text, (groups.get(text) ?? 0) + 1);
  }
  return [...groups]
    .map(([text, count]) => `${count} ${count === 1 ? "run" : "runs"} × ${text}`)
    .join(" + ");
};

const caseLine = (request: PresetAbRequest, result: CaseResult): string => {
  const { checks } = result;
  const [first, second] = result.dit.practical;
  return (
    `${result.name}: relRMS ${scientific(result.relRms)} · max abs ${scientific(result.maxAbs)} · ${result.verdict}` +
    ` (${request.practical} repeats bit for bit: ${yesNo(checks.practicalRepeats)};` +
    ` differs from ${request.reference}: ${yesNo(checks.differsFromReference)};` +
    ` non-finite values: ${result.nonFinite.practical[0]}, ${result.nonFinite.practical[1]}, ${result.nonFinite.reference};` +
    ` ${request.practical} dit integer route: ${yesNo(checks.practicalIntegerRoute)}, ${routeText(first)} then ${routeText(second)};` +
    ` ${request.reference} dit without integer GEMM: ${yesNo(checks.referenceWithoutIntegerGemm)}, ${routeText(result.dit.reference)})`
  );
};

/** The result of a run: `pass` when every case passes, the summary lines and the data. */
export const presetAbResult = (data: PresetAbData): EntryResult => {
  const { request, cases } = data;
  const verdict = cases.length > 0 && cases.every((result) => result.verdict === "pass");
  const shape = cases[0]?.latentShape.join(", ") ?? "";
  return {
    verdict: verdict ? "pass" : "fail",
    summary: [
      `${request.model}: ${request.practical} against ${request.reference} at the step-1 latent [${shape}], seed ${request.seed}, ${request.durationSeconds} s`,
      ...cases.map((result) => caseLine(request, result)),
    ],
    data,
  };
};
