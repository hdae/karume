/**
 * Builds a Gemma 4 pipeline for a workbench entry on the entry's GPU, from the reference
 * `openDistribution` gave it: `gemma.Pipeline` for the `gemma4` and `gemma4-qat` mounts,
 * `gemma4QatMobile.Pipeline` for `gemma4-qat-mobile`. The workbench's Gemma entries build every
 * pipeline through it (the session A/B's arms and probes, the decode bench's arms), so they load a
 * model the same way. The Playground's chat page keeps a builder of its own.
 *
 * No image embedder: the workbench's measurements run none. The MTP drafter is built only when a
 * load asks for it ({@link GemmaLoad.drafter} — the decode bench's drafter arm).
 */

import {
  entryPointOf,
  type ExpertCacheSlots,
  type GemmaMount,
  isQatModel,
} from "@karume/gemma4-app-support/settings";
import { type FromPretrainedOptions, Pipeline, type RunPhase } from "@karume/models/gemma";
import * as gemma4QatMobile from "@karume/models/gemma4-qat-mobile";
import type { GpuContext, SessionDiagnostics } from "@karume/runtime";

import type { OpenedDistribution } from "../entry.ts";

/** What a family's `fromPretrained` takes as its first argument. */
export type PretrainedRef = OpenedDistribution["ref"];

/** The model a build loads, and the load options that change what is built. */
export type GemmaLoad = {
  readonly mount: GemmaMount;
  readonly model: string;
  readonly quant: string;
  /**
   * Store the full-layer KV in f16 (`session.fullStateStorage` of `fromPretrained`); absent = f32.
   */
  readonly fullStateStorage?: "f16";
  /**
   * Build the model's MTP drafter too (`speculative` of `fromPretrained`, at the drafter's own
   * draft count): `gemma.Pipeline` only — `gemma4QatMobile.Pipeline` has no drafter, so such a
   * load is refused before any read. Absent = no drafter.
   */
  readonly drafter?: true;
  /**
   * Keep only `slots` experts of each routed layer on the GPU (`expertCache` of `fromPretrained` —
   * a mixture-of-experts model only), one count for every layer or one per layer; absent = every
   * expert resident. `hostBytes` holds that many bytes of experts in RAM in front of the
   * distribution (`Number.MAX_SAFE_INTEGER` = every expert); absent = every miss reads the
   * distribution. `depth` decodes by self-speculation over the cache; absent = one run per decode
   * token.
   */
  readonly expertCache?: {
    readonly slots: ExpertCacheSlots;
    readonly hostBytes?: number;
    readonly depth?: number;
  };
};

/**
 * Where `onRunDiagnostics` goes. Passing it changes the decode path: the pipeline builds its on-GPU
 * greedy selection only without it, so with it a temperature-0 generation reads the whole logits
 * row back.
 */
export type DiagnosticsSink = (diagnostics: SessionDiagnostics, phase: RunPhase) => void;

/**
 * The explicit Session options a build may pass: settings the pipeline resolves over the preset's
 * (its `session`), and the experimental fusion rules.
 */
export type GemmaSessionOptions = Pick<
  NonNullable<FromPretrainedOptions["session"]>,
  "integerGemv" | "packedStaticQuantize" | "numerics"
> &
  Pick<FromPretrainedOptions, "fusionRules">;

/** The pipeline options a build may pass as they are. */
export type GemmaPipelineOptions = Pick<FromPretrainedOptions, "pleResidency" | "decodeAhead">;

export type GemmaBuildInput = {
  readonly ref: PretrainedRef;
  readonly gpu: GpuContext;
  readonly load: GemmaLoad;
  /** Aborts the fetch (the construction after it cannot be interrupted). */
  readonly signal: AbortSignal;
  readonly onRunDiagnostics?: DiagnosticsSink;
  readonly onProgress?: FromPretrainedOptions["onProgress"];
  readonly sessionOptions?: GemmaSessionOptions;
  readonly pipelineOptions?: GemmaPipelineOptions;
};

/** The two entry points' `fromPretrained`, injectable so a test sees the options a build passes. */
export type GemmaEntryPoints<Regular, Mobile> = {
  readonly regular: (ref: PretrainedRef, options: FromPretrainedOptions) => Promise<Regular>;
  readonly mobile: (
    ref: PretrainedRef,
    options: gemma4QatMobile.FromPretrainedOptions,
  ) => Promise<Mobile>;
};

export type GemmaPipeline = Pipeline | gemma4QatMobile.Pipeline;

const ENTRY_POINTS: GemmaEntryPoints<Pipeline, gemma4QatMobile.Pipeline> = {
  regular: (ref, options) => Pipeline.fromPretrained(ref, options),
  mobile: (ref, options) => gemma4QatMobile.Pipeline.fromPretrained(ref, options),
};

/**
 * Builds through `entryPoints`: the options every build passes to both entry points, plus the
 * model (and on `gemma.Pipeline` the drafter a load asks for). A mobile model other than `e2b` /
 * `e4b`, and a mobile load with the drafter, are refused here, before any read.
 */
export const buildGemmaPipelineWith = async <Regular, Mobile>(
  entryPoints: GemmaEntryPoints<Regular, Mobile>,
  input: GemmaBuildInput,
): Promise<Regular | Mobile> => {
  const { ref, gpu, load, signal, onRunDiagnostics, onProgress, sessionOptions, pipelineOptions } =
    input;
  const { fusionRules, ...settings } = sessionOptions ?? {};
  const session = {
    ...settings,
    ...(load.fullStateStorage === undefined ? {} : { fullStateStorage: load.fullStateStorage }),
  };
  const common = {
    ...(Object.keys(session).length === 0 ? {} : { session }),
    ...(fusionRules === undefined ? {} : { fusionRules }),
    ...pipelineOptions,
    gpu,
    quant: load.quant,
    // Both entry points take it; the pipeline itself refuses a graph without experts.
    ...(load.expertCache === undefined ? {} : { expertCache: load.expertCache }),
    signal,
    ...(onRunDiagnostics === undefined ? {} : { onRunDiagnostics }),
    ...(onProgress === undefined ? {} : { onProgress }),
  };
  if (entryPointOf(load.mount) === "gemma.Pipeline") {
    return await entryPoints.regular(ref, {
      ...common,
      model: load.model,
      // `k` left out: the drafter's own draft count (the graph's exits).
      ...(load.drafter === true ? { speculative: {} } : {}),
    });
  }
  if (load.drafter === true) {
    throw new Error("gemma4QatMobile.Pipeline has no MTP drafter (its line ships none)");
  }
  const { model } = load;
  if (!isQatModel(model)) {
    throw new Error(`gemma4QatMobile.Pipeline accepts the models e2b and e4b, not '${model}'`);
  }
  return await entryPoints.mobile(ref, { ...common, model });
};

/** Builds the pipeline `input` names with the two families' own `fromPretrained`. */
export const buildGemmaPipeline = (input: GemmaBuildInput): Promise<GemmaPipeline> =>
  buildGemmaPipelineWith(ENTRY_POINTS, input);
