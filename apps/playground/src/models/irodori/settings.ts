/**
 * The Irodori-TTS page's form: the four distributions, the knobs, the numbers the page reads from the
 * manifest's `pipelineConfig`, and the pure step from the form to a generation request. The pipeline
 * validates every request itself (seed range, codec tile, reference length and rate — a
 * `ModelInputError`); the form only parses what it must turn into numbers.
 */

import type { LinearCompute, Manifest } from "@karume/hub";
import type { SessionSettingChoices } from "@karume/models";
import type { GenerateRequest } from "@karume/models/irodori";

import type { Choice } from "@/components/choice-select";

import { DEFAULT_CAPTION, DEFAULT_TEXT } from "./samples";

/**
 * The four distributions (separate repos upstream, so separate mounts); v4.1 is the default. The
 * MeanFlow model (`irodori-v4.1-mf`, ADR 0150) is v4.1-small's MeanFlow student, and v4-large
 * (`irodori-v4-large`) has a T5Gemma 2 text encoder, other dimensions and its own preset list: the
 * step count, presets, sampler and token limits of each come from its manifest, and whether its
 * tokenizer asset carries the rare-token split table from that asset (`split-table.ts`).
 */
export type IrodoriMount = "irodori-v4.1" | "irodori-v4.1-mf" | "irodori-v4" | "irodori-v4-large";

export const DEFAULT_MOUNT: IrodoriMount = "irodori-v4.1";

export const MODEL_CHOICES: readonly Choice<IrodoriMount>[] = [
  { value: "irodori-v4.1", label: "v4.1-small (default) — retrained duration predictor" },
  { value: "irodori-v4.1-mf", label: "v4.1-small-mf — MeanFlow student of v4.1-small" },
  { value: "irodori-v4", label: "v4-small" },
  { value: "irodori-v4-large", label: "v4-large — T5Gemma 2 text encoder" },
];

/**
 * `session.linearCompute` of `fromPretrained` (the linears of `dit` / `dit_context` only): `preset`
 * leaves it to the preset's `session` declaration. `"f16"` is not offered: it needs a device with
 * `shader-f16`, which this page does not request, so a load given it would run f16 compute as
 * `"f32"` (the runtime's device switch, told once), not the value chosen.
 */
export type LinearChoice = "preset" | "f32" | "a8";

export const LINEAR_CHOICES: readonly Choice<LinearChoice>[] = [
  { value: "preset", label: "The preset's declaration" },
  { value: "f32", label: "f32 — dequantized weights, f32 math" },
  { value: "a8", label: "a8 — per-token int8 activations, integer dot product" },
];

/** Voice design (a caption) or voice cloning (a reference audio) — exclusive, as upstream. */
export type VoiceMode = "caption" | "reference";

export type IrodoriForm = {
  readonly mount: IrodoriMount;
  /** A quant of the mount's manifest; "" until the manifest is known (then its default). */
  readonly quant: string;
  readonly linearCompute: LinearChoice;
  readonly text: string;
  readonly voice: VoiceMode;
  readonly caption: string;
  readonly seed: string;
  /** Empty = the duration predictor decides the length. */
  readonly durationSeconds: string;
  /** Empty = the pipeline's default tile. */
  readonly codecTileFrames: string;
  /**
   * Checked = `splitRareTokens` is omitted, so the model's default holds (on when the tokenizer
   * asset carries upstream's rare-token split table, off otherwise — ADR 0149); unchecked = `false`.
   * MUST NOT turn into an explicit `true`: with an asset that has no table that is a
   * `ModelInputError`, and omitting it already gives the split wherever the table exists.
   */
  readonly splitRareTokens: boolean;
  /**
   * Subscribe to the generation events: per-stage seconds, the step counter and Cancel, at the cost
   * of the host DiT loop. Off = no `onEvent`, so a generation cannot be observed or cancelled once it
   * runs; its DiT loop is resident (the fastest path) unless GPU timing forces the host loop.
   */
  readonly stageEvents: boolean;
};

export const initialForm = (): IrodoriForm => ({
  mount: DEFAULT_MOUNT,
  quant: "",
  linearCompute: "preset",
  text: DEFAULT_TEXT,
  voice: "caption",
  caption: DEFAULT_CAPTION,
  seed: "0",
  durationSeconds: "",
  codecTileFrames: "",
  splitRareTokens: true,
  stageEvents: true,
});

/**
 * The flow parameterization a distribution declares, spelled as upstream spells it (ADR 0150):
 * `rf_velocity` = the rectified-flow Euler sampler with classifier-free guidance (v4 / v4.1, whose
 * manifests carry no such key), `meanflow` = one conditional forward per step and no guidance at run
 * time.
 */
export type IrodoriFlow = "rf_velocity" | "meanflow";

/**
 * The numbers of the model's `pipelineConfig` the page needs before a pipeline exists: the rate to
 * decode a reference audio to, the length bounds, the token limits, the fixed step count and the flow
 * parameterization for the hints. The pipeline owns the full schema; this reads only these fields and
 * fails loudly when one is missing or malformed.
 */
export type IrodoriConfigView = {
  readonly sampleRate: number;
  /** Tokens of the text, BOS included; the pipeline cuts the rest without an error (upstream's). */
  readonly maxTextLen: number;
  /** Tokens of the caption, BOS included; cut the same way. */
  readonly maxCaptionLen: number;
  readonly hopLength: number;
  readonly speakerPatchSize: number;
  readonly speakerRows: number;
  readonly codecHaloFrames: number;
  readonly minSeconds: number;
  readonly maxSeconds: number;
  readonly steps: number;
  /** `pipelineConfig.flowParameterization`; absent = `rf_velocity` (the pipeline's reading). */
  readonly flow: IrodoriFlow;
};

const CONFIG_FIELDS = [
  "sampleRate",
  "maxTextLen",
  "maxCaptionLen",
  "hopLength",
  "speakerPatchSize",
  "speakerRows",
  "codecHaloFrames",
  "minSeconds",
  "maxSeconds",
  "steps",
] as const satisfies readonly (keyof IrodoriConfigView)[];

const FLOW_FIELD = "flowParameterization";

export const readIrodoriConfig = (
  manifest: Manifest,
  model: string = manifest.defaultModel,
): IrodoriConfigView => {
  const entry = manifest.models[model];
  if (entry === undefined) throw new Error(`The manifest has no model '${model}'`);
  const config = entry.pipelineConfig;
  const read = (field: (typeof CONFIG_FIELDS)[number]): number => {
    const value = Object.hasOwn(config, field) ? config[field] : undefined;
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new Error(`pipelineConfig.${field} of model '${model}' is not a finite number`);
    }
    return value;
  };
  const readFlow = (): IrodoriFlow => {
    if (!Object.hasOwn(config, FLOW_FIELD)) return "rf_velocity";
    const value = config[FLOW_FIELD];
    if (value === "rf_velocity" || value === "meanflow") return value;
    throw new Error(
      `pipelineConfig.${FLOW_FIELD} of model '${model}' is ${JSON.stringify(value)}, not "rf_velocity" or "meanflow"`,
    );
  };
  return {
    sampleRate: read("sampleRate"),
    maxTextLen: read("maxTextLen"),
    maxCaptionLen: read("maxCaptionLen"),
    hopLength: read("hopLength"),
    speakerPatchSize: read("speakerPatchSize"),
    speakerRows: read("speakerRows"),
    codecHaloFrames: read("codecHaloFrames"),
    minSeconds: read("minSeconds"),
    maxSeconds: read("maxSeconds"),
    steps: read("steps"),
    flow: readFlow(),
  };
};

/** How the declared flow samples, for the Steps hint. */
export const samplerText = (flow: IrodoriFlow): string =>
  flow === "meanflow"
    ? "MeanFlow: one conditional DiT forward per step, no classifier-free guidance at run time"
    : "rectified-flow Euler steps with classifier-free guidance";

/**
 * What an empty caption means, for the caption hint: the caption condition is zero, and on the
 * rectified flow its guidance term is off too. A MeanFlow model runs no guidance at all; `undefined`
 * (the manifest is not known yet) says only what holds for both.
 */
export const emptyCaptionText = (flow: IrodoriFlow | undefined): string => {
  if (flow === "rf_velocity") return "the caption condition is zero and its guidance is off";
  if (flow === "meanflow") return "the caption condition is zero; this model runs no guidance";
  return "the caption condition is zero";
};

/** What a preset declares that the page shows next to the linear-compute choice. */
export type PresetFacts = {
  /** The `session.linearCompute` of the quant (undefined = the runtime's f32 path). */
  readonly declaredLinearCompute: LinearCompute | undefined;
  /**
   * The weights label of `dit` (`f32`, `i8`, `i4`…). A display label: the storage itself is the
   * container's codec, so the page uses it only for a hint, never to refuse a combination.
   */
  readonly ditWeights: string | undefined;
};

export const readPresetFacts = (
  manifest: Manifest,
  model: string = manifest.defaultModel,
): Readonly<Record<string, PresetFacts>> => {
  const entry = manifest.models[model];
  if (entry === undefined) throw new Error(`The manifest has no model '${model}'`);
  return Object.fromEntries(
    Object.entries(entry.quants).map(([name, quant]) => [
      name,
      {
        declaredLinearCompute: quant.session.linearCompute,
        ditWeights: Object.hasOwn(quant.weights, "dit") ? quant.weights["dit"] : undefined,
      },
    ]),
  );
};

/**
 * The `linearCompute` the DiT Sessions are asked for: the page's override, else the preset's
 * declaration, else `f32` (the runtime's path without a declaration). The record also counts the
 * linear kernels that ran (`linearDispatchesOf`), what the DiT ran rather than what it was asked.
 */
export const resolveLinearCompute = (
  choice: LinearChoice,
  declared: LinearCompute | undefined,
): LinearCompute => (choice === "preset" ? (declared ?? "f32") : choice);

/**
 * Where the per-preset query (`Pipeline.sessionSettingChoices`) stands for the preset the page
 * loads: not asked (no selection known yet — the manifest is not read, or the preset is not one of
 * its presets), asked and not answered yet, answered, or failed.
 */
export type LinearAnswer =
  | { readonly kind: "unasked" }
  | { readonly kind: "pending" }
  | { readonly kind: "ready"; readonly choices: SessionSettingChoices }
  | { readonly kind: "error" };

/** The Linear compute control for one answer of the query and the page's choice. */
export type LinearControl = {
  /** {@link LINEAR_CHOICES}, each explicit value disabled unless the answer accepts it. */
  readonly choices: readonly Choice<LinearChoice>[];
  /**
   * Why each value not offered is disabled (the query's refusal, or the device feature it needs), in
   * the control's order.
   */
  readonly refusals: readonly string[];
  /** The choice the control shows: the page's, or `preset` when the answer refuses it. */
  readonly choice: LinearChoice;
  /** Why the shown choice cannot be loaded now (its verdict is not asked, pending or failed). */
  readonly problem?: string;
};

type ExplicitLinear = Exclude<LinearChoice, "preset">;

/**
 * The query's refusal of `value`, or why the page cannot offer it, or `undefined` when the answer
 * accepts it and it needs no device feature.
 */
const linearRefusal = (
  choices: SessionSettingChoices,
  value: ExplicitLinear,
): string | undefined => {
  const setting = choices.settings.find(({ key }) => key === "linearCompute");
  if (setting === undefined) {
    return `No Session of preset '${choices.quant}' receives linearCompute`;
  }
  const verdict = setting.values.find((entry) => entry.value === value);
  if (verdict === undefined) return `The query gave no verdict for linearCompute "${value}"`;
  if (!verdict.accepted) return verdict.refusal ?? `linearCompute "${value}" is refused`;
  if (verdict.requiresFeatures.length === 0) return undefined;
  return `linearCompute "${value}" needs a device with ${verdict.requiresFeatures.join(", ")}, which this page does not request`;
};

/** Why an explicit choice cannot be loaded while the answer is not ready. */
const unansweredProblem = (
  answer: Exclude<LinearAnswer, { kind: "ready" }>,
  choice: ExplicitLinear,
): string => {
  if (answer.kind === "unasked") {
    return `Whether the preset takes linear compute ${choice} cannot be checked until the preset is known`;
  }
  if (answer.kind === "pending") {
    return `Asking the preset whether it takes linear compute ${choice}…`;
  }
  return `Whether the preset takes linear compute ${choice} is unknown (the query failed); choose the preset's declaration to run`;
};

/**
 * The control's state: "The preset's declaration" is always selectable; an explicit value is
 * selectable only once the answer accepts it, so before the query is asked, while the answer is
 * pending or after the query failed every explicit value is disabled (never assumed to be
 * accepted). A value the answer accepts but whose `requiresFeatures` is not empty is not offered
 * either: the page acquires its device without any optional feature, so a load given it would run
 * on the device switch's path (f16 compute as `"f32"`, with the runtime's warning) instead of the
 * value chosen. A choice that is not offered returns to `preset` (a switch to a preset that refuses
 * it).
 */
export const linearControl = (answer: LinearAnswer, choice: LinearChoice): LinearControl => {
  if (answer.kind !== "ready") {
    return {
      choices: LINEAR_CHOICES.map((entry) =>
        entry.value === "preset" ? entry : { ...entry, disabled: true },
      ),
      refusals: [],
      choice,
      ...(choice === "preset" ? {} : { problem: unansweredProblem(answer, choice) }),
    };
  }
  const refused = new Map<LinearChoice, string>();
  for (const { value } of LINEAR_CHOICES) {
    if (value === "preset") continue;
    const refusal = linearRefusal(answer.choices, value);
    if (refusal !== undefined) refused.set(value, refusal);
  }
  return {
    choices: LINEAR_CHOICES.map((entry) =>
      refused.has(entry.value) ? { ...entry, disabled: true } : entry,
    ),
    refusals: [...refused.values()],
    choice: refused.has(choice) ? "preset" : choice,
  };
};

/**
 * The reference lengths the pipeline documents, for the hints: the minimum (two speaker tokens after
 * patching — `(2 × speakerPatchSize − 1) × hopLength + 1` samples) and the maximum it reads (the rest
 * is cut off — `(speakerRows − 1) × speakerPatchSize × hopLength` samples). The pipeline enforces
 * both; the page only shows them.
 */
export const referenceLimits = (
  config: IrodoriConfigView,
): { readonly minSamples: number; readonly maxSamples: number } => ({
  minSamples: (2 * config.speakerPatchSize - 1) * config.hopLength + 1,
  maxSamples: (config.speakerRows - 1) * config.speakerPatchSize * config.hopLength,
});

/** A form value the page cannot turn into a request (shown next to Run; nothing runs). */
export class FormError extends Error {
  override name = "FormError";
}

/** A decoded reference audio as the request takes it (mono f32 at the distribution's rate). */
export type ReferenceSamples = {
  readonly data: Float32Array<ArrayBuffer>;
  readonly sampleRate: number;
};

/** The request without `onEvent` (the page adds it when stage events are on). */
export type IrodoriRequestParts = Omit<GenerateRequest, "onEvent">;

const parseOptionalNumber = (text: string, what: string): number | undefined => {
  const trimmed = text.trim();
  if (trimmed === "") return undefined;
  const value = Number(trimmed);
  if (!Number.isFinite(value)) throw new FormError(`${what} '${text}' is not a number`);
  return value;
};

const parseOptionalInteger = (text: string, what: string): number | undefined => {
  const value = parseOptionalNumber(text, what);
  if (value !== undefined && !Number.isInteger(value)) {
    throw new FormError(`${what} '${text}' is not an integer`);
  }
  return value;
};

/**
 * The generation request of the form. Only the active voice tab is sent: a caption in caption mode
 * (an empty one = no voice design, the API's zero caption condition), the reference in reference
 * mode. The text is sent as typed (the pipeline normalizes it). `splitRareTokens` is sent only as
 * `false` (the box unchecked); checked leaves it to the model's default. `splitTable` is whether the
 * distribution's tokenizer asset carries the rare-token split table (`undefined` = not known yet):
 * without the table the option is not offered, so it is left out whatever the box says (the model's
 * default is then the unsplit encoding).
 */
export const buildRequest = (
  form: IrodoriForm,
  reference: ReferenceSamples | undefined,
  splitTable?: boolean,
): IrodoriRequestParts => {
  if (form.text.trim() === "") throw new FormError("Enter the text to speak");
  const seed = parseOptionalInteger(form.seed, "Seed");
  if (seed === undefined) throw new FormError("Enter a seed");
  const durationSeconds = parseOptionalNumber(form.durationSeconds, "Duration");
  const codecTileFrames = parseOptionalInteger(form.codecTileFrames, "Codec tile");
  let voice: Pick<GenerateRequest, "caption" | "speaker">;
  if (form.voice === "caption") {
    voice = form.caption.trim() === "" ? {} : { caption: form.caption };
  } else {
    if (reference === undefined) throw new FormError("Choose a reference audio file");
    voice = { speaker: { audio: { data: reference.data, sampleRate: reference.sampleRate } } };
  }
  return {
    text: form.text,
    ...voice,
    seed,
    ...(durationSeconds === undefined ? {} : { durationSeconds }),
    ...(codecTileFrames === undefined ? {} : { codecTileFrames }),
    ...(form.splitRareTokens || splitTable === false ? {} : { splitRareTokens: false }),
  };
};

/**
 * What a pipeline was built for. The page keeps the last pipeline between runs and reuses it while
 * every field is the same object or value (GPU and source are stable objects — a re-acquired GPU or a
 * new source is a new object).
 */
export type PipelineKey<Gpu, Source> = {
  readonly gpu: Gpu;
  readonly source: Source;
  readonly mount: IrodoriMount;
  readonly model: string;
  readonly quant: string;
  readonly linearCompute: LinearChoice;
};

const KEY_FIELDS = [
  "gpu",
  "source",
  "mount",
  "model",
  "quant",
  "linearCompute",
] as const satisfies readonly (keyof PipelineKey<unknown, unknown>)[];

/** The fields in which two keys differ, in {@link KEY_FIELDS} order (empty = the same key). */
export const changedKeyFields = <Gpu, Source>(
  left: PipelineKey<Gpu, Source>,
  right: PipelineKey<Gpu, Source>,
): readonly (keyof PipelineKey<Gpu, Source>)[] =>
  KEY_FIELDS.filter((field) => left[field] !== right[field]);

export const samePipelineKey = <Gpu, Source>(
  left: PipelineKey<Gpu, Source>,
  right: PipelineKey<Gpu, Source>,
): boolean => changedKeyFields(left, right).length === 0;
