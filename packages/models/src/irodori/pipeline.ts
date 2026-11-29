/**
 * `Pipeline` — one surface from text (+ caption + reference speaker) to a **waveform**.
 *
 * It has two exits: {@link Pipeline.generate} (waveform) and
 * {@link Pipeline.generateLatent} (patched latent `[S,32]` — the codec does not run).
 * The latter is the basis of the latent check (`e2e_irodori_latent_test.ts`) and the entry point
 * for uses that need only the embedding.
 *
 * The reference speaker can be given in three ways (`SpeakerInput`) — the reference audio
 * itself (`audio` — stage 0 below) / its DACVAE latent (`latent`) / a ready-made speaker state
 * (`stateOverride`).
 *
 * Pipeline (every NN stage runs on Karume — no torch):
 *
 * 0. Host: truncate the reference audio to 120 s → LUFS −16 normalization → reflect pad →
 *    `codec_encoder` to a latent (only when `audio` is given — `host/reference.ts`)
 * 1. Host: `normalize_text` → prepend BOS → a **packed** token sequence (static scheme — not called
 *    with padding)
 * 2. `backbone` (ModernBERT for v4 / v4.1 Small, the T5Gemma 2 text encoder for v4-Large) twice,
 *    for text and caption (**in the same single session**)
 * 3. `text-proj` → text condition / `caption-proj` (2 outputs) → caption condition + `caption_vec`
 * 4. Host: patch the reference latent → `speaker` → **prepend the mean token** (outside the graph)
 * 5. `duration` → log frames → the host decides S (expm1 → banker's rounding → clamp)
 * 6. Host: right-pad the condition states to Tmax + build the segment mask
 * 6'. Run `dit_context` once per generation (context K/V projection — copies each block's context
 *    K / V into resident tensors, and the Session is closed before `dit` opens. DECIDED: ADR 0114)
 * 7. `dit` runs 40 to 100 forwards in one session (it takes the K / V of 6' as resident inputs. The
 *    CFG combination and Euler are two small GPU-resident graphs — the whole loop is one batch, and
 *    the only trip to the host is the final latent, once) → latent. A MeanFlow distribution
 *    (`flowParameterization: "meanflow"` — ADR 0150) runs one conditional forward per step instead
 *    (4 by default), each also taking the embedding of the step's interval, and no CFG
 * 8. Host: decide the tail-trim position **on z** (`host/trim.ts`)
 * 9. `codec_decoder` runs over the tiles in one session (`codec.ts`) → full-length waveform
 * 10. Host: cut at sample granularity to the shorter of the requested seconds / the tail trim
 *
 * ## MUST: graphs are opened and closed per stage (only `dit` and `codec_decoder` run several times)
 *
 * {@link Pipeline.fromAssets} **opens no Session at all** — it goes as far as opening the
 * containers (`openContainer` = parsing the 2 documents only), and GPU residency is set up and torn
 * down stage by stage inside {@link Pipeline.generate}. `backbone` alone is 1.26GB, so the
 * condition encoders and the DiT are never alive at the same time. For the same reason the codec is
 * opened after the DiT is closed. `dit_context` is also closed **before** `dit` is opened (the
 * weights and output slots of the condition-side linears do not stay during the DiT loop — only the
 * K / V copied into resident tensors remain). Only the DiT step opens, besides `dit`, two small
 * graphs built on the host (`runDitLoopResident` in {@link "./dit-loop.ts"}) at the same time, but
 * they are 5 nodes without weights, so they do not matter for VRAM.
 *
 * MUST: this sequencing is kept **on the public API side too** — `generate` / `generateLatent` go
 * on a serialization chain (concurrent calls wait and run in order), and `dispose` waits for its
 * completion before destroying the GPU. Without the chain, the graphs of two concurrent calls are
 * resident at the same time, and a dispose during generation breaks flush-before-destroy.
 *
 * ## NOTE: `codec_encoder` is not tiled (asymmetric with the decoder)
 *
 * The reference audio goes through in one encode. The encoder's intermediate tensors reach
 * 1.47GB × 2 at 120 s (T = 3000), so **on a machine whose `maxStorageBufferBindingSize` is only
 * the default 128MiB, a long reference fails to allocate** (there is no counterpart of the
 * decoder's {@link DEFAULT_CODEC_TILE_FRAMES}). A reference audio is usually a few seconds to a
 * dozen or so, and a single pass works there. If tiling turns out to be needed, add one more of
 * the same form as the decoder (translation equivariance with a halo).
 *
 * ## MUST: the low-precision knobs apply only to `dit` and `dit_context`
 *
 * The quant's `session` is passed only to the Sessions of `dit` and `dit_context`. The five
 * condition encoders run only once each (the dominant term of synthesis time is the DiT's 40 to
 * 100 forwards), which keeps the comparison axis of the execution knobs on the DiT. `dit_context`
 * is the condition side split out of the DiT, and before the split it ran inside `dit` with the
 * same options — running it with other options moves the numbers.
 *
 * ## MUST: uncond is only "cond's state + an all-False mask over the segment" (ADR 0047 decision 1)
 *
 * A distribution whose `speakerUncondMode` / `cfgGuidanceMode` is unsupported is **rejected by
 * `config.ts` at parse time**, so there is no branch here. A MeanFlow distribution has no uncond at
 * all (its guidance was distilled into the weights), and `config.ts` refuses CFG keys next to it.
 *
 * ## MUST: numerical correctness is not guaranteed here
 *
 * Correctness is guaranteed by the per-graph golden E2E (`packages/e2e/tests/e2e_irodori_test.ts`)
 * and the full-loop latent golden (`pipeline/case.*.safetensors`, written by
 * `tools/export-recipes/irodori/pipeline_ref.py`).
 */

import {
  acquireGpu,
  type GpuContext,
  type SessionDiagnostics,
  type SessionOptions,
  type Tensor,
} from "@karume/runtime";
import { type DistributionSource, type HubRepoRef, loadManifest, type Manifest } from "@karume/hub";

import {
  admitIrodori,
  assetJson,
  assetOpener,
  BACKBONE,
  CAPTION_PROJ,
  CODEC_DECODER,
  CODEC_ENCODER,
  DIT,
  DIT_CONTEXT,
  type DitContextOutput,
  DURATION,
  type IrodoriAdmission,
  irodoriLoad,
  SPEAKER,
  TEXT_PROJ,
  TOKENIZER,
} from "./admission.ts";
import {
  assertSpeakerReference,
  type ConditionState,
  emptyCondition,
  encodeSpeaker,
  rightPad,
} from "./conditioning.ts";
import {
  type DitLoop,
  type DitSampler,
  type LatentStage,
  runDitLoopOnHost,
  runDitLoopResident,
  type UncondVariant,
} from "./dit-loop.ts";
import {
  asF32,
  bool,
  type EmitEvent,
  emitter,
  f32,
  i32,
  outputAt,
  withStageSession,
} from "./stage.ts";
import type { IrodoriPipelineConfig } from "./config.ts";
import { parseIrodoriTextTokenizer } from "./text/asset.ts";
import type { IrodoriTextTokenizer } from "./text/text-tokenizer.ts";
import {
  assertCodecTileFrames,
  type CodecTile,
  decodeTiles,
  DEFAULT_CODEC_TILE_FRAMES,
  planCodecTiles,
} from "./codec.ts";
import { packCaptionIds, packIds } from "./host/pack.ts";
import {
  buildDitMask,
  type IrodoriSegment,
  SEGMENT_ORDER,
  type SegmentLengths,
} from "./host/mask.ts";
import { rowMean } from "./host/pooling.ts";
import { Randn } from "./host/random.ts";
import {
  type SampleBounds,
  sequenceLengthFromLogFrames,
  sequenceLengthFromSeconds,
  type SequencePlan,
} from "./host/round.ts";
import { meanflowIntervals, meanflowSchedule, tSchedule } from "./host/sampler.ts";
import { timestepFrequencies } from "./host/t-embed.ts";
import { findFlatteningPoint, trimmedSampleCount } from "./host/trim.ts";
import { settleAbort } from "../concurrency/abort.ts";
import { createOperationChain } from "../concurrency/serial.ts";
import {
  assertAcquiredGpuCapabilities,
  assertRequiredLimitsBeforeDownload,
  toAcquireGpuOptions,
} from "../session/gpu-features.ts";
import { toManifestSource } from "../hub/repo-ref.ts";
import {
  type SessionSettings,
  sessionSettingsOf,
  withSessionSettingsOf,
} from "../session/options.ts";
import type { SessionSettingChoices } from "../session/setting-choices.ts";
import {
  type FromPretrainedComponentOptions,
  type FromPretrainedHubOptions,
  hubLoadOptions,
  type SessionSettingChoicesFetchOptions,
} from "../hub/load-options.ts";
import { presetChoice, presetSettingChoices } from "../hub/setting-choices.ts";
import {
  type ComponentOpener,
  loadContainerComponents,
  type ModelComponent,
} from "../hub/components.ts";
import { ModelInputError } from "../errors.ts";
import { assertAcceptableSeed } from "../request-gates.ts";

/** Generation result. `data` is the patched latent `[frames × latentDim]` (row-major). */
export type GeneratedLatent = {
  readonly data: Float32Array<ArrayBuffer>;
  /** Number of latent frames S. */
  readonly frames: number;
  readonly latentDim: number;
  /**
   * The random seed actually used. `undefined` for a generation given `initialNoise`, which never
   * draws a random number.
   */
  readonly seed?: number;
  /** How many times `dit` ran (cond + the CFG uncond passes; one per step for MeanFlow). */
  readonly forwards: number;
};

/**
 * Generation result (waveform). `data` is **already cut** mono f32 (can be passed to `encodeWav`
 * as is).
 *
 * Same name as SBV2's `GeneratedAudio` (`sbv2.GeneratedAudio`), a different type: that one has the
 * 2 fields `{ sampleRate, data }`; this one also returns observations from the latent side. The
 * family namespaces keep the two apart.
 */
export type GeneratedAudio = {
  readonly data: Float32Array<ArrayBuffer>;
  readonly sampleRate: number;
  /** Number of generated latent frames S. **The tail trim can make the waveform shorter**. */
  readonly frames: number;
  /** The random seed actually used. `undefined` for a generation given `initialNoise`. */
  readonly seed?: number;
  /** How many times `dit` ran (cond + the CFG uncond passes; one per step for MeanFlow). */
  readonly forwards: number;
};

/**
 * How the reference speaker is given.
 *
 * - `audio` — the reference audio itself (mono f32 + sampling rate). The return value of
 *   `decodeWav` can be passed as is. It is normalized on the host → goes through `codec_encoder`
 *   and then joins the same path as `latent`. **The rate must match the distribution's
 *   `sampleRate`** (there is no resampling — a mismatch fails loudly). The minimum length is
 *   `(2 × speakerPatchSize − 1) × hopLength + 1` samples (the speaker minimum of 2 tokens after
 *   patching — 13,441 samples for the v4 / v4.1 small distributions); a shorter one is a
 *   `ModelInputError` at the entry.
 * - `latent` — the DACVAE latent `[frames × latentDim]` of the reference audio. It goes through the
 *   **regular path** of patch → `speaker` → prepending the mean token. The minimum frame count is
 *   `2 × speakerPatchSize` (8 frames for the same distributions); a shorter one is a
 *   `ModelInputError` at the entry.
 * - `stateOverride` — a speaker state `[rows × speakerDim]` built beforehand. It is used as the
 *   condition as is, **bypassing** the `speaker` graph, `speaker_norm` and the mean-token prepend
 *   (upstream's `speaker_state_override` — the entry point for distributing embeddings).
 */
export type SpeakerInput =
  | { readonly audio: { readonly data: Float32Array<ArrayBuffer>; readonly sampleRate: number } }
  | { readonly latent: Float32Array<ArrayBuffer> }
  | { readonly stateOverride: Float32Array<ArrayBuffer> };

/** One generation request. */
export type GenerateRequest = {
  readonly text: string;
  /**
   * Voice instruction text (Voice Design). Empty / unset gives a zero caption condition + CFG off.
   */
  readonly caption?: string;
  readonly speaker?: SpeakerInput;
  /**
   * Encode the text without the rare long tokens of the v4 Small text tokenizer, which the model
   * often misreads or skips (upstream's `split_rare_tokens` — ADR 0149). The text itself is not
   * rewritten: the tokenizer falls back to shorter, well-trained pieces. **Text only** — the
   * caption is never split.
   *
   * Omitted: on when the distribution's tokenizer asset carries the split table (the v4 / v4.1
   * Small tokenizer from a distribution revision that has it), off otherwise — the same default as
   * upstream, where other tokenizers (the Gemma tokenizer of v4-Large among them) are unaffected.
   * `true` with an asset that has no table is a `ModelInputError` before anything runs; `false`
   * always works and gives the unsplit encoding.
   */
  readonly splitRareTokens?: boolean;
  /** Random seed (default 0 — the same seed gives the same latent). */
  readonly seed?: number;
  /**
   * Direct injection of the initial noise `[frames × latentDim]`. **An entry point for
   * reproduction and verification**, not used in normal generation (it exists so the integration
   * check can feed torch's random sequence as is). Its length must match the decided S, so it is
   * normally used together with `durationSeconds`.
   */
  readonly initialNoise?: Float32Array<ArrayBuffer>;
  /**
   * Direct utterance length (seconds). When given, the `duration` graph **does not run**
   * (upstream's `manual_seconds`).
   */
  readonly durationSeconds?: number;
  /**
   * How many latent frames one codec decode takes (default {@link DEFAULT_CODEC_TILE_FRAMES}).
   * **A performance and memory knob that does not change the output** — the kept spans, with the
   * halo discarded, are bit-identical to a full-length decode (module doc of `codec.ts`).
   * When S is at most this value it collapses to one tile (= a single decode).
   */
  readonly codecTileFrames?: number;
  /**
   * Hook for generation events ({@link GenerateEvent}) — called at the start / end of each
   * step and at the completion of each DiT step.
   *
   * **It is awaited** (the firing order becomes deterministic, and the consumer can thin out /
   * throttle). **Exceptions are not swallowed** (the same convention as `onRunDiagnostics` = fail
   * loudly) — as a by-product, **a throw is the way to abort at stage granularity** (generation
   * rejects, and the Session is released in the `finally` of `withSession`).
   *
   * MUST: when given, the DiT loop runs on the **host path** (the same selection mechanism as
   * `gpuTiming`). The resident path (ADR 0054) bundles all stages into 1 batch + a single fence, so
   * observing midway is structurally impossible, and firing at `enqueue` time would be a lie as
   * "progress". **The cost is wall time only** — it gives up the 1.76× that ADR 0054 brought to
   * the DiT loop (whole generation measured at 7.2 → 8.6 s / S 170, reference environment
   * 2026-08-16). The outputs of the 2 paths are bit-identical (the MUST of `runDitLoopResident`),
   * so **the waveform does not change by a single bit** (the onEvent step of
   * `e2e_irodori_wav_test.ts` checks it with the same sha256).
   *
   * MUST: inside `onEvent`, do not await `generate` / `generateLatent` / `dispose` of the same
   * pipeline (a self-deadlock on the serialization chain — abort by throwing).
   */
  readonly onEvent?: (event: GenerateEvent) => void | Promise<void>;
};

/**
 * The component names that {@link PipelineOptions.onRunDiagnostics} receives.
 * The stage names of the `stage` event ({@link GenerateEvent}) are the same 9 names. The
 * spelling is the weights role name with `_` turned into `-` (`dit_context` → `dit-context`).
 */
export type RunComponent =
  | "backbone"
  | "text-proj"
  | "caption-proj"
  | "speaker"
  | "duration"
  | "dit-context"
  | "dit"
  | "codec-encoder"
  | "codec-decoder";

/** Copy of an intermediate latent returned by `copyLatents()` of `denoise-step`. */
export type LatentSnapshot = {
  readonly data: Float32Array<ArrayBuffer>;
  /** Shape of the latent `[frames, latentDim]`. */
  readonly shape: readonly number[];
};

/**
 * Generation events received by {@link GenerateRequest.onEvent}.
 *
 * NOTE: same shape as anima's `GenerateEvent`, but there is no counterpart of `vae-tile` —
 * the codec decode tiles are **a performance and memory knob** (`codecTileFrames`), and as a step
 * they are covered by the `stage` of `codec-decoder`.
 */
export type GenerateEvent =
  /**
   * **Before** the step's Session is built (`start`) and **after** it is released (`end`) — shows
   * the progress of GB-class loads.
   */
  | {
      readonly kind: "stage";
      readonly component: RunComponent;
      readonly at: "start" | "end";
    }
  | {
      readonly kind: "denoise-step";
      /** Number of completed steps (1-based). **Not the number of forwards inside CFG**. */
      readonly step: number;
      readonly steps: number;
      /** Time `t` consumed by that step (flow-matching schedule — anima's sigma counterpart). */
      readonly t: number;
      /**
       * Copies and returns the intermediate latent only when called (`latentSnapshot` in
       * {@link "./dit-loop.ts"}).
       */
      readonly copyLatents: () => LatentSnapshot;
    };

/**
 * Construction options (shared by {@link Pipeline.fromAssets} /
 * {@link Pipeline.fromPretrained}).
 */
export type PipelineOptions = {
  /**
   * Shares an existing GPU. **The caller keeps ownership**, so {@link Pipeline.dispose} does
   * not destroy it. When omitted, the pipeline calls `acquireGpu` internally and destroys it in
   * `dispose()`.
   */
  readonly gpu?: GpuContext;
  /** Model (a key of the manifest's models). `defaultModel` when omitted. */
  readonly model?: string;
  /** Execution configuration (a key of that model's quants). `defaultQuant` when omitted. */
  readonly quant?: string;
  /**
   * Hook that receives the diagnostics of every run (1 generation = 5 to 7 condition-encoder runs +
   * 1 `dit-context` run + 40 to 100 `dit` runs).
   * For per-op GPU time (`lastRunTiming`), pass `acquireGpu({ gpuTiming: true })` as `gpu`
   * (ADR 0021 — the default does not measure).
   *
   * NOTE: on a device with timing enabled the DiT loop runs on the **host path** (a readback per
   * forward) — the batch the resident path uses is incompatible with timing (`beginBatch` rejects
   * it). The output is the same but the wall time nearly doubles, so do not enable timing except to
   * take a breakdown. The DiT diagnostics arrive per `enqueue`, and on the resident path
   * `lastRun` / `lastRunTiming` are `undefined` (neither an arena nor a timing window is created).
   *
   * Exceptions from the callback are not swallowed (fail loudly — the whole generation fails).
   */
  readonly onRunDiagnostics?: (component: RunComponent, diagnostics: SessionDiagnostics) => void;
  /**
   * Aborts construction. {@link Pipeline.fromAssets} checks it at stage boundaries (entry /
   * between components / tokenizer parsing / before and after acquiring the GPU). At every boundary
   * except the entry it **yields to the event loop once before** checking, so an abort that arrives
   * during synchronous parsing takes effect at the next boundary (the same holds on a path with no
   * await at all, when `options.gpu` is given).
   * {@link Pipeline.fromPretrained} passes the same signal to the fetch layer, so the same
   * knob aborts **both during download and during assembly** (no abort button that goes dead only
   * after the download finishes).
   *
   * The abort exception throws `signal.reason` **as is** (not wrapped — the consumer can identify
   * its own abort with `error === controller.signal.reason`).
   */
  readonly signal?: AbortSignal;
  /**
   * The numerics settings of `dit` / `dit_context` (both get the same values), composed key by key
   * over the quant's `session` declaration: the explicit value, else the declared one, else the
   * runtime default (ADR 0058 addendum 2026-09-26); `numerics` composes per field one level down
   * (the explicit `level` if given, else the declared one; per op kind likewise). The runtime's
   * `SessionOptions` of the same names are the source of truth for their meanings.
   *
   * An invalid value is a `ModelInputError` (ADR 0107), and so is a value the graphs of `dit` /
   * `dit_context` cannot take (`IRODORI_SESSION_ROUTING` in `src/irodori/admission.ts`), refused
   * before the weights are fetched; which values a preset accepts is answered by
   * {@link Pipeline.sessionSettingChoices} without a GPU. `linearCompute: "f16"` runs as requested
   * on a device with shader-f16; a GPU acquired by the pipeline asks for it where the adapter has
   * it, and on a device without it (a shared `gpu` among them) it runs as f32, told once per device
   * — for a shared GPU before the weights are fetched.
   *
   * A setting given as an option of its own beside `session` (refused naming `session.<key>`), a
   * `session` that is not a plain object, and a key of it that is not a setting are refused as a
   * `ModelInputError` before anything is fetched. The object is read once: every later step reads
   * a copy of the settings.
   */
  readonly session?: SessionSettings;
};

/**
 * Additional fetch-layer options that {@link Pipeline.fromPretrained} accepts (passed
 * through to the hub). `signal` is shared with construction, so {@link PipelineOptions}
 * holds it.
 *
 * NOTE: the per-field descriptions, including that `headers` / `fetch` / `caches` / `onRetry` are
 * **for HTTP sources only**, are kept in one place in {@link FromPretrainedHubOptions}.
 */
export type FromPretrainedOptions = PipelineOptions &
  FromPretrainedHubOptions &
  FromPretrainedComponentOptions;

/**
 * The options of {@link Pipeline.sessionSettingChoices}: the preset, and the fetch options of
 * `fromPretrained` (no option of this family changes which Sessions a load opens).
 */
export type SessionSettingChoicesOptions = Pick<FromPretrainedOptions, "model" | "quant"> &
  SessionSettingChoicesFetchOptions;

/**
 * Input for building directly from fetched assets (pass the return value of the hub's
 * `fetchAssets` as is).
 */
export type Assets = {
  readonly manifest: Manifest;
  readonly assets: Readonly<Record<string, Uint8Array<ArrayBuffer>>>;
};

/** Internal state of {@link Pipeline} (not exposed on the public surface). */
export type IrodoriState = {
  readonly gpu: GpuContext;
  readonly ownsGpu: boolean;
  readonly config: IrodoriPipelineConfig;
  /** The text tokenizer the distribution's asset declares (Unigram or Gemma — `text/asset.ts`). */
  readonly tokenizer: IrodoriTextTokenizer;
  readonly backbone: ModelComponent;
  readonly textProj: ModelComponent;
  readonly captionProj: ModelComponent;
  readonly speaker: ModelComponent;
  readonly duration: ModelComponent;
  readonly dit: ModelComponent;
  readonly ditContext: ModelComponent;
  readonly codecEncoder: ModelComponent;
  readonly codecDecoder: ModelComponent;
  /**
   * Name of the symbolic dimension S of `dit` (derived once only, in `admitIrodori` of
   * {@link "./admission.ts"}).
   */
  readonly ditSymbol: string;
  /**
   * Output list of `dit_context` (derived once only, in `admitIrodori` of
   * {@link "./admission.ts"}).
   */
  readonly ditContextOutputs: readonly DitContextOutput[];
  /**
   * Low-precision knobs. Passed **only to the Sessions of `dit` and `dit_context`** (the MUST of
   * the module doc).
   */
  readonly ditSessionOptions: SessionOptions;
  readonly onRunDiagnostics?: (component: RunComponent, diagnostics: SessionDiagnostics) => void;
};

/**
 * Builds the execution state from the material that passed admission + the assets.
 *
 * MUST: asset parsing fails **before the GPU is acquired**. If the order slips, on an environment
 * without a GPU the failure turns into a different exception and the reader never learns "what
 * was wrong". The only steps allowed after acquiring the GPU read GPU capabilities — the switches
 * of a missing feature (shader-f16 — ADR 0028) and the limits (ADR 0089 decision 5 — for a shared
 * GPU `admitIrodori` reads both first).
 * MUST: no Session is opened (the VRAM MUST — module doc).
 */
const buildIrodoriState = async (
  admitted: IrodoriAdmission,
  assets: Assets["assets"],
  open: ComponentOpener,
  options: PipelineOptions = {},
): Promise<IrodoriState> => {
  const { config, quantName, quant, ditSymbol, ditContextOutputs, ditSessionOptions, gpuFeatures } =
    admitted;
  // The supplier is **the same one** admission saw (`open` only looks up the opened components).
  const backbone = open(BACKBONE);
  const textProj = open(TEXT_PROJ);
  const captionProj = open(CAPTION_PROJ);
  const speaker = open(SPEAKER);
  const duration = open(DURATION);
  const dit = open(DIT);
  const ditContext = open(DIT_CONTEXT);
  const codecDecoder = open(CODEC_DECODER);
  const codecEncoder = open(CODEC_ENCODER);

  await settleAbort(options.signal);
  const tokenizer = parseIrodoriTextTokenizer(assetJson(assets, TOKENIZER), TOKENIZER);

  await settleAbort(options.signal);

  // Declared features can be requested only when the device is created (ADR 0028): a device
  // acquired here asks for them where they work, and the switches of a feature it lacks are told
  // right after acquisition (`admitIrodori` of {@link "./admission.ts"} tells a shared GPU's with
  // the same function).
  const gpu = options.gpu ?? (await acquireGpu(toAcquireGpuOptions(gpuFeatures)));
  const ownsGpu = options.gpu === undefined;
  try {
    // MUST: the abort check **after** acquiring the GPU stays inside the try — outside it, the
    // internally acquired device would be left with nobody able to release it (it rides on the
    // same cleanup as the feature check). Yield to a macrotask here too: the await of `acquireGpu`
    // resolves as a microtask continuation, so an abort task queued by a click during the wait
    // has not run yet.
    await settleAbort(options.signal);
    // The switches and limits of the GPU in hand — one helper for every family (the reasons are in
    // its doc).
    assertAcquiredGpuCapabilities(
      ditSessionOptions,
      quant.requiredLimits,
      gpu,
      `irodori.Pipeline: quant '${quantName}'`,
    );
    return {
      gpu,
      ownsGpu,
      config,
      tokenizer,
      backbone,
      textProj,
      captionProj,
      speaker,
      duration,
      dit,
      ditContext,
      codecEncoder,
      codecDecoder,
      ditSymbol,
      ditContextOutputs,
      ditSessionOptions,
      ...(options.onRunDiagnostics === undefined
        ? {}
        : { onRunDiagnostics: options.onRunDiagnostics }),
    };
  } catch (error) {
    // An internally acquired GPU can no longer be released by anyone if construction fails, so
    // return it here.
    if (ownsGpu) gpu.destroy();
    throw error;
  }
};

/**
 * Reads the numbers needed to decide S from `pipelineConfig` (the entry check and stage 5 read the
 * same one).
 */
const sampleBounds = (config: IrodoriPipelineConfig): SampleBounds => ({
  frameRate: config.frameRate,
  minSeconds: config.minSeconds,
  maxSeconds: config.maxSeconds,
  sampleRate: config.sampleRate,
  hopLength: config.hopLength,
});

/**
 * Checks the acceptance sets of the request knobs **before generation starts** (the entry of
 * `generate` / `generateLatent`).
 *
 * MUST: the acceptance sets themselves are not copied here — this only calls the canonical owner of
 * each knob (`assertCodecTileFrames` / `assertAcceptableSeed` / `sequenceLengthFromSeconds` /
 * `assertSpeakerReference`). Copying the conditions means a loosening of only one side goes
 * unnoticed.
 *
 * Why at the entry: these checks originally existed only **after** latent generation
 * (`planCodecTiles` right before decode, `Randn` at stage 7, the seconds request at stage 5, the
 * reference length at stage 4), so a typo such as `codecTileFrames: 10` or `seed: 1.5` failed only
 * after loading 1.26GB of weights and running every DiT step. The caller's typo is not paid for in
 * compute time.
 *
 * NOTE (3 changes in public behaviour): (1) `codecTileFrames` is checked even by
 * {@link Pipeline.generateLatent}, which does not run the codec (an unused value still
 * fails if it is a typo) (2) `seed` is checked even for a generation given `initialNoise`
 * (previously it never went through `Randn`, so an invalid value was silently ignored). (1) and (2)
 * are deliberate changes toward "do not silently accept a knob that has no effect". (3) The checks
 * of the `speaker` reference (`audio` / `latent`) (broken shape, too many rows, rate, length) were
 * moved forward from stage 4 to the entry — both `generate` and `generateLatent` fail before the
 * text / caption stages and the codec encoder run.
 *
 * `splitRareTokens` is resolved by the same {@link resolveSplitRareTokens} that stage 1 uses, so
 * the entry rejects exactly what the generation would.
 *
 * NOTE: `export` is for the tests that pin the acceptance sets without a GPU (not exposed on
 * `mod.ts` / the subpath surface — ADR 0008, same convention as `latentSnapshot`).
 */
export const assertIrodoriRequest = (
  request: GenerateRequest,
  config: IrodoriPipelineConfig,
  tokenizer: Pick<IrodoriTextTokenizer, "hasRareTokenSplit">,
): void => {
  // The default is checked too — the caller is not obliged to pass `codecTileFrames`, so a
  // distribution whose relation between the default tile and `codecHaloFrames` is broken must not
  // be allowed to "pass as long as nothing is given".
  assertCodecTileFrames(
    request.codecTileFrames ?? DEFAULT_CODEC_TILE_FRAMES,
    config.codecHaloFrames,
  );
  if (request.seed !== undefined) assertAcceptableSeed(request.seed);
  // The return value is discarded (stage 5 decides S again with the same function — this only
  // borrows the acceptance set).
  if (request.durationSeconds !== undefined) {
    sequenceLengthFromSeconds(request.durationSeconds, sampleBounds(config));
  }
  // Whether the reference (audio / latent) reaches the speaker minimum — waiting until stage 4 would
  // fail only after the text / caption stages and the codec encoder ran on the GPU.
  assertSpeakerReference(request.speaker, config);
  resolveSplitRareTokens(request.splitRareTokens, tokenizer);
};

/**
 * The rare-token split flag of one request (ADR 0149) — the single place that decides it, used by
 * the entry check and by stage 1.
 *
 * Omitted follows the asset: on when the tokenizer asset carries the split table, off when it does
 * not (upstream splits only the tokenizer its threshold was measured on). An explicit `true`
 * without the table is a `ModelInputError` (ADR 0107 — the caller's knob asks for something the
 * distribution cannot do; silently encoding unsplit would hide it). An explicit `false` always
 * holds.
 *
 * NOTE: `export` is for the GPU-free tests (not exposed on `mod.ts` / the subpath surface).
 */
export const resolveSplitRareTokens = (
  requested: boolean | undefined,
  tokenizer: Pick<IrodoriTextTokenizer, "hasRareTokenSplit">,
): boolean => {
  if (requested === undefined) return tokenizer.hasRareTokenSplit;
  if (typeof requested !== "boolean") {
    throw new ModelInputError(
      `irodori.Pipeline: splitRareTokens must be a boolean (received: ${String(requested)})`,
    );
  }
  if (requested && !tokenizer.hasRareTokenSplit) {
    throw new ModelInputError(
      "irodori.Pipeline: splitRareTokens is true, but this distribution's tokenizer asset carries" +
        " no rare-token split table (it exists only for the v4 Small tokenizer from a revision" +
        " that includes it) — omit the option or pass false",
    );
  }
  return requested;
};

/**
 * The t sequence and the sampler of one generation's DiT loop, from the declared flow
 * parameterization (ADR 0150): for `"meanflow"` upstream's f32 `linspace(1, 0)` and the interval of
 * each step, with no uncond variant at all (the guidance was distilled into the weights); for RF the
 * closed-form schedule, the CFG window and one uncond variant per condition with CFG enabled.
 *
 * NOTE: `export` is for the GPU-free test of the loop material (not exposed on `mod.ts` / the
 * subpath surface — ADR 0008).
 */
export const ditSampler = (
  config: IrodoriPipelineConfig,
  frames: number,
  used: SegmentLengths,
  caps: SegmentLengths,
  maskShape: readonly number[],
): { readonly schedule: Float32Array<ArrayBuffer>; readonly sampler: DitSampler } => {
  if (config.flowParameterization === "meanflow") {
    const schedule = meanflowSchedule(config.steps);
    return { schedule, sampler: { kind: "meanflow", intervals: meanflowIntervals(schedule) } };
  }
  // Conditions with CFG enabled (upstream `has_*_cfg`): the strength is positive and the condition
  // is actually present (text always has at least 1 token — packIds rejects an empty string). The
  // uncond masks are not rebuilt per step; they are built once here.
  const uncondVariants: readonly UncondVariant[] = SEGMENT_ORDER.filter(
    (segment: IrodoriSegment) => config.cfgScales[segment] > 0 && used[segment] > 0,
  ).map((segment) => ({
    segment,
    // MUST: the strength is held as f32 — the host path's `combineCfg` feeds it into the multiply
    // as f64, while the resident path rounds it to f32 before passing it to the GPU, so a value
    // that is not exact in f32 splits the 2 paths by 1 to 2 ulp. `parseCfgScales` accepts only
    // f32-exact values, so on real input this is the identity, but rounding here makes "the host
    // side sees f32" readable locally (the numeric source of truth is `host/sampler.ts`).
    scale: Math.fround(config.cfgScales[segment]),
    mask: {
      dtype: "bool",
      shape: [...maskShape],
      data: buildDitMask(frames, used, caps, segment),
    } satisfies Tensor,
  }));
  return {
    schedule: tSchedule(config.steps, config.initScale),
    sampler: {
      kind: "rf_velocity",
      cfgMinT: config.cfgMinT,
      cfgMaxT: config.cfgMaxT,
      uncondVariants,
    },
  };
};

/** Builds a latent from one text (+ caption / reference speaker). */
const generateLatent = async (
  state: IrodoriState,
  emit: EmitEvent,
  request: GenerateRequest,
): Promise<LatentStage> => {
  const { config } = state;
  // Text only — `packCaptionIds` never splits (the MUST of `host/pack.ts`).
  const splitRareTokens = resolveSplitRareTokens(request.splitRareTokens, state.tokenizer);
  const textIds = packIds(state.tokenizer, request.text, config.maxTextLen, "text", {
    splitRareTokens,
  });
  // Whether a caption exists is decided on the **raw string** (upstream
  // `str(req.caption).strip() != ""`).
  const captionText = request.caption ?? "";
  const captionIds =
    captionText.trim().length === 0
      ? undefined
      : packCaptionIds(state.tokenizer, captionText, config.maxCaptionLen);

  // --- (1) backbone (text / caption run in the same single session) ------
  // One session with 2 runs, so the 1.26GB of weights is not uploaded twice. Diagnostics arrive
  // per run as "backbone".
  const hidden = await withStageSession(
    state,
    emit,
    "backbone",
    state.backbone,
    {},
    async (run) => {
      const text = outputAt(
        state.backbone,
        await run({ input_ids: i32(textIds, [1, textIds.length]) }),
        0,
      );
      if (captionIds === undefined) return { text, caption: undefined };
      const captionHidden = outputAt(
        state.backbone,
        await run({ input_ids: i32(captionIds, [1, captionIds.length]) }),
        0,
      );
      return { text, caption: captionHidden };
    },
  );

  // --- (2) text-proj -----------------------------------------------------
  const textState = await withStageSession(
    state,
    emit,
    "text-proj",
    state.textProj,
    {},
    async (run) => {
      const output = outputAt(state.textProj, await run({ hidden: hidden.text }), 0);
      return { data: asF32(output, "text-proj output"), rows: output.shape[1] };
    },
  );

  // --- (3) caption-proj (2 outputs — the 2nd output is the `caption_norm`-ed sequence) ---
  let captionState: ConditionState = emptyCondition();
  let captionVec: Float32Array<ArrayBuffer> | undefined;
  if (hidden.caption !== undefined) {
    const captionHidden = hidden.caption;
    const encoded = await withStageSession(
      state,
      emit,
      "caption-proj",
      state.captionProj,
      {},
      async (run) => {
        const outputs = await run({ hidden: captionHidden });
        const raw = outputAt(state.captionProj, outputs, 0);
        const normed = outputAt(state.captionProj, outputs, 1);
        return {
          state: { data: asF32(raw, "caption-proj first output"), rows: raw.shape[1] },
          normed: asF32(normed, "caption-proj second output"),
        };
      },
    );
    captionState = encoded.state;
    // `caption_vec` is the row mean of the **`caption_norm`-ed** sequence (taking it from the 1st
    // output gives a different vector).
    captionVec = rowMean(encoded.normed, captionState.rows, config.captionDim);
  }

  // --- (4) speaker -------------------------------------------------------
  const speakerState = await encodeSpeaker(state, emit, request.speaker);
  const hasSpeaker = speakerState.rows > 0;

  // --- (5) deciding S ----------------------------------------------------
  const bounds = sampleBounds(config);
  let plan: SequencePlan;
  if (request.durationSeconds !== undefined) {
    // A manual length does not run the duration graph (upstream's `manual_seconds` path).
    plan = sequenceLengthFromSeconds(request.durationSeconds, bounds);
  } else {
    const logFrames = await withStageSession(
      state,
      emit,
      "duration",
      state.duration,
      {},
      async (run) => {
        const outputs = await run({
          text_state: f32(textState.data, [1, textState.rows, config.textDim]),
          // `speaker_vec` is the **first row** of the speaker state (= the mean token).
          speaker_vec: f32(
            hasSpeaker
              ? speakerState.data.slice(0, config.speakerDim)
              : new Float32Array(config.speakerDim),
            [1, config.speakerDim],
          ),
          has_speaker: bool(hasSpeaker),
          caption_vec: f32(captionVec ?? new Float32Array(config.captionDim), [
            1,
            config.captionDim,
          ]),
          has_caption: bool(captionVec !== undefined),
        });
        return asF32(outputAt(state.duration, outputs, 0), "duration output")[0];
      },
    );
    plan = sequenceLengthFromLogFrames(logFrames, bounds);
  }
  const { frames } = plan;
  if (frames > config.ditSymMax) {
    throw new Error(
      `irodori.Pipeline: the decided latent length ${frames} exceeds the declared maximum of dit ${config.ditSymMax}`,
    );
  }

  // --- (6) right-padding of the conditions and the segment mask (ADR 0047 decisions 1 / 4) ---
  const caps: SegmentLengths = {
    text: config.maxTextLen,
    speaker: config.speakerRows,
    caption: config.maxCaptionLen,
  };
  const used: SegmentLengths = {
    text: textState.rows,
    speaker: speakerState.rows,
    caption: captionState.rows,
  };
  const conditionValues = {
    text_state: rightPad(textState, caps.text, config.textDim, "text condition"),
    speaker_state: rightPad(speakerState, caps.speaker, config.speakerDim, "speaker condition"),
    caption_state: rightPad(captionState, caps.caption, config.captionDim, "caption condition"),
  };
  // Inputs of `dit_context` (used once in (6') — projected to K / V and then passed to `dit`).
  const conditions = {
    text_state: f32(conditionValues.text_state, [1, caps.text, config.textDim]),
    speaker_state: f32(conditionValues.speaker_state, [1, caps.speaker, config.speakerDim]),
    caption_state: f32(conditionValues.caption_state, [1, caps.caption, config.captionDim]),
  };
  const maskShape = [1, 1, 1, frames + caps.text + caps.speaker + caps.caption];
  const condMask: Tensor = {
    dtype: "bool",
    shape: maskShape,
    data: buildDitMask(frames, used, caps),
  };
  const { schedule, sampler } = ditSampler(config, frames, used, caps, maskShape);

  // --- (6') context K/V projection + (7) Euler + CFG independent (both paths in dit-loop.ts) ---
  const noiseLength = frames * config.latentDim;
  const seed = request.seed ?? 0;
  let initial: Float32Array<ArrayBuffer>;
  if (request.initialNoise === undefined) {
    initial = new Randn(seed).normals(noiseLength);
  } else {
    if (request.initialNoise.length !== noiseLength) {
      // The length of an array the caller passed, so the 400 side (ADR 0107). S is not determined
      // uniquely by the request (there is the duration-graph path), so the entry cannot check it
      // and stage 7 stays its owner.
      throw new ModelInputError(
        `irodori.Pipeline: initialNoise length ${request.initialNoise.length} differs from` +
          ` ${frames}×${config.latentDim} (the decided latent length is ${frames})`,
      );
    }
    initial = request.initialNoise;
  }
  const loop: DitLoop = {
    frames,
    initial,
    schedule,
    frequencies: timestepFrequencies(config.timestepEmbedDim),
    conditions,
    condMask,
    sampler,
  };
  // MUST: a device with timing enabled cannot open a batch (ADR 0021 — unresolved timestamps pile
  // up for the whole span). To keep the per-op GPU time hook (`onRunDiagnostics` + `gpuTiming`),
  // only that device falls back to the original host loop. The operations queued are of the same
  // form on both, and the outputs must be the same.
  // Subscribing to generation events (`onEvent`) picks the host path for the same reason — on the
  // resident path, 1 batch + a single fence, the completion of a step cannot be observed from the
  // host at all (the MUST in the doc of `onEvent`).
  const { x, forwards } =
    state.gpu.gpuTimingEnabled || request.onEvent !== undefined
      ? await runDitLoopOnHost(state, emit, loop)
      : await runDitLoopResident(state, loop);

  return {
    latent: {
      data: x,
      frames,
      latentDim: config.latentDim,
      ...(request.initialNoise === undefined ? { seed } : {}),
      forwards,
    },
    plan,
  };
};

/**
 * Turns the latent into a waveform (runs the tiles in order in one session).
 *
 * MUST: builds the waveform for the **full length**. The tail trim and the cut to the requested
 * seconds happen **after** decode, at waveform sample granularity (cutting the latent before
 * decode changes the boundary padding, and the result is not bit-identical to the leading part of
 * a full-length decode — module doc of `codec.ts`).
 */
const decodeWaveform = async (
  state: IrodoriState,
  emit: EmitEvent,
  latent: GeneratedLatent,
  tiles: readonly CodecTile[],
): Promise<Float32Array<ArrayBuffer>> => {
  const { latentDim, hopLength } = state.config;
  return await withStageSession(
    state,
    emit,
    "codec-decoder",
    state.codecDecoder,
    {},
    async (run) =>
      await decodeTiles(latent.data, { latentDim, hopLength, tiles }, async (slice, frames) => {
        const outputs = await run({ latent: f32(slice, [1, frames, latentDim]) });
        return asF32(outputAt(state.codecDecoder, outputs, 0), "codec decoder output");
      }),
  );
};

/** Builds a waveform from one text (latent → tail trim → decode → cut). */
const generateAudio = async (
  state: IrodoriState,
  emit: EmitEvent,
  request: GenerateRequest,
): Promise<GeneratedAudio> => {
  const { config } = state;
  const { latent, plan } = await generateLatent(state, emit, request);
  // The tail trim is decided on z (before decode) — the same order as upstream's `_synthesize`.
  const flattening = findFlatteningPoint(latent.data, latent.frames, config.latentDim);
  const samples = trimmedSampleCount(plan.targetSamples, flattening, config.hopLength);
  const tiles = planCodecTiles(latent.frames, {
    tileFrames: request.codecTileFrames ?? DEFAULT_CODEC_TILE_FRAMES,
    haloFrames: config.codecHaloFrames,
  });
  const waveform = await decodeWaveform(state, emit, latent, tiles);
  const data =
    samples === waveform.length
      ? waveform
      : (waveform.slice(0, samples) as Float32Array<ArrayBuffer>);
  // MUST: do not silently return non-finite values. WAV encoding rounds NaN to 0 and pins ±Inf to
  // full scale, so a silent wrong value would come out as "audio that is silent in places / roaring
  // in places".
  for (const sample of data) {
    if (!Number.isFinite(sample))
      throw new Error("irodori: the waveform contains non-finite values");
  }
  return {
    data,
    sampleRate: config.sampleRate,
    frames: latent.frames,
    ...(latent.seed === undefined ? {} : { seed: latent.seed }),
    forwards: latent.forwards,
  };
};

/**
 * The text → speech pipeline of Irodori-TTS v4 — the rectified-flow models (v4 / v4.1 Small and
 * v4-Large) and the MeanFlow student of v4.1 Small (v4.1 Small MF), whose sampler the distribution
 * declares (ADR 0150). The text tokenizer is the one the distribution's asset declares (the Unigram
 * tokenizer of the Small models or the Gemma tokenizer of v4-Large — `text/asset.ts`).
 *
 * Construction has only two entry points, {@link Pipeline.fromPretrained} (fetch from HF)
 * and {@link Pipeline.fromAssets} (already fetched bytes) — the constructor is private so
 * that a half-built state that bypasses the manifest checks and the asset matching cannot be
 * created (ADR 0008).
 */
export class Pipeline {
  readonly #state: IrodoriState;
  /**
   * The serialization chain of generate / generateLatent and dispose (keeps "one at a time" on the
   * public API side).
   */
  readonly #chain = createOperationChain();
  /**
   * The single dispose. **Being not undefined means "disposed"** (holding a separate boolean would
   * be derived state updated independently).
   */
  #disposal: Promise<void> | undefined;

  private constructor(state: IrodoriState) {
    this.#state = state;
  }

  /**
   * Fetches from a distribution and builds (`loadManifest` → `resolveSelection` → fetch **only the
   * descriptor (part 0) of each component** and run admission → warm the weight parts →
   * `fetchAssets` for the remaining assets → build). Blocks are read in part order at the moment
   * the Session is built (ADR 0109 — `src/hub/components.ts`). To replace a component with the same
   * role from another repository, use {@link FromPretrainedComponentOptions.components} (the roles
   * are `backbone` / `text_proj` / `caption_proj` / `speaker` / `duration` / `dit` /
   * `dit_context` / `codec_decoder` / `codec_encoder`).
   * A string `ref` reads as `{ repo }` (= follows `main`). **`ref` is required** (sources have no
   * default — the MUST of `src/hub/repo-ref.ts`).
   *
   * A local distribution is passed as a **source handle** (`localDirectory` / `denoDirectory` of
   * `@karume/hub/deno`). It skips the spelling check of HF's `owner/name`, and goes through neither
   * the network nor CacheStorage (the HTTP-only knobs of {@link FromPretrainedOptions} have
   * no effect).
   */
  static async fromPretrained(
    ref: string | HubRepoRef | DistributionSource,
    options: FromPretrainedOptions = {},
  ): Promise<Pipeline> {
    // Every later step reads the settings from this copy, never from the caller's `session`.
    const session = sessionSettingsOf(options, "irodori.Pipeline.fromPretrained");
    const source = toManifestSource(
      ref,
      "irodori.Pipeline.fromPretrained",
      'SOURCES["irodori-v4.1-small"] (@karume/models/irodori)',
    );
    const hubOptions = hubLoadOptions(options);
    const loaded = await loadManifest(source, hubOptions);
    // The signal goes to **both** the fetch layer and construction (no window where the abort stops
    // working the moment the download ends).
    const buildOptions: PipelineOptions = {
      ...(options.gpu === undefined ? {} : { gpu: options.gpu }),
      ...presetChoice(options),
      ...(options.onRunDiagnostics === undefined
        ? {}
        : { onRunDiagnostics: options.onRunDiagnostics }),
      ...(options.signal === undefined ? {} : { signal: options.signal }),
      session,
    };
    const { selection, componentKeys, admit } = irodoriLoad(loaded, buildOptions);
    // The family checks run in the admission hook (before the weight parts are fetched —
    // `hub/components.ts`).
    const { admitted, assets, open } = await loadContainerComponents(
      "irodori.Pipeline.fromPretrained",
      loaded,
      selection,
      componentKeys,
      async (open) => {
        const admitted = await admit(open);
        // The `requiredLimits` declared by the distribution are checked here, **before the weight
        // parts are fetched** (ADR 0089 decision 5 — the limits of a shared GPU, or the measured
        // adapter values on the path that acquires its own).
        await assertRequiredLimitsBeforeDownload(
          admitted.quant.requiredLimits,
          buildOptions.gpu,
          `irodori.Pipeline: quant '${admitted.quantName}'`,
        );
        return admitted;
      },
      {
        ...hubOptions,
        ...(options.onProgress === undefined ? {} : { onProgress: options.onProgress }),
        ...(options.components === undefined ? {} : { components: options.components }),
      },
    );
    return new Pipeline(await buildIrodoriState(admitted, assets, open, buildOptions));
  }

  /**
   * Which values of each Session setting the preset `options` names accepts — answered without a
   * GPU, from the manifest and part 0 of the components, with the same admission as
   * {@link Pipeline.fromPretrained} (no weight part is fetched; no adapter is read). Each value's
   * verdict is that of the preset's declaration with that one setting set to it, as
   * `fromPretrained(ref, { quant, session: { [key]: value } })` would judge it on `dit` and
   * `dit_context` ({@link PipelineOptions.session}).
   *
   * SPEC: docs/spec/numerics.md#the-per-preset-query
   */
  static async sessionSettingChoices(
    ref: string | HubRepoRef | DistributionSource,
    options: SessionSettingChoicesOptions = {},
  ): Promise<SessionSettingChoices> {
    return await presetSettingChoices(
      "irodori.Pipeline.sessionSettingChoices",
      ref,
      'SOURCES["irodori-v4.1-small"] (@karume/models/irodori)',
      options,
      (loaded, choice) =>
        irodoriLoad(loaded, {
          ...choice,
          ...(options.signal === undefined ? {} : { signal: options.signal }),
        }),
    );
  }

  /**
   * Builds from an already fetched manifest + assets. The contract checks, the interpretation of
   * the assets and `openContainer` all happen here, and **no Session is opened**. Passing
   * {@link PipelineOptions.signal} allows aborting at step boundaries (the NOTE of
   * `admitIrodori`).
   *
   * Component keys **accept both forms** — the bytes of a single-form `krm` as one entry (`dit`),
   * and the part list of the split form (`dit[0]` / `dit[1]` / … — in index order from part 0). The
   * split form is opened as a part list without concatenating the bytes. A missing index or mixing
   * with a single-form key fails loudly (the receiving implementation is the one in
   * `src/hub/components.ts`).
   */
  static async fromAssets(input: Assets, given: PipelineOptions = {}): Promise<Pipeline> {
    // MUST: the entry abort check comes **before** the containers are opened (the same one as the
    // entry of `admitIrodori`, moved forward). The receiver **opens every component first** in
    // order to return a synchronous supplier, so without this an already aborted call would open
    // 9 containers before failing.
    given.signal?.throwIfAborted();
    // Every later step reads the settings from this copy, never from the caller's `session`.
    const options: PipelineOptions = withSessionSettingsOf(given, "irodori.Pipeline.fromAssets");
    const open = await assetOpener(input.assets);
    const admitted = await admitIrodori(input.manifest, open, options);
    return new Pipeline(await buildIrodoriState(admitted, input.assets, open, options));
  }

  /**
   * Generates one waveform from text (f32 mono that can be passed to `encodeWav` as is).
   *
   * The same seed and the same request give the same waveform (both the random numbers and the
   * host glue are deterministic — `host/random.ts`).
   *
   * Concurrent calls **wait and run in order** (graphs are never resident at the same time —
   * module doc).
   */
  async generate(request: GenerateRequest): Promise<GeneratedAudio> {
    // The disposed check happens at call time (checking inside the chain would also fail
    // generations accepted before the dispose).
    if (this.#disposal !== undefined) {
      throw new Error("irodori.Pipeline: cannot generate after dispose");
    }
    // The request-knob checks also happen at call time (outside the chain) — inside the chain, a
    // typo would fail only after waiting for the preceding generation to settle
    // (`createOperationChain` delays by 1 microtask even on an empty chain).
    assertIrodoriRequest(request, this.#state.config, this.#state.tokenizer);
    return await this.#chain(() => generateAudio(this.#state, emitter(request.onEvent), request));
  }

  /**
   * Generates one latent from text (does not run the codec — the surface for the latent check and
   * for embedding uses).
   *
   * The same seed and the same request give the same latent. It rides on **the same chain** as
   * {@link Pipeline.generate}, so even mixed concurrent calls run in order.
   */
  async generateLatent(request: GenerateRequest): Promise<GeneratedLatent> {
    if (this.#disposal !== undefined) {
      throw new Error("irodori.Pipeline: cannot generate after dispose");
    }
    assertIrodoriRequest(request, this.#state.config, this.#state.tokenizer);
    return await this.#chain(
      async () => (await generateLatent(this.#state, emitter(request.onEvent), request)).latent,
    );
  }

  /**
   * Releases. Destroys **only an internally acquired GPU** (a GpuContext passed in `options.gpu`
   * belongs to the caller and is not touched).
   *
   * MUST: destroys only after in-flight generations complete (flush-before-destroy) — putting the
   * destruction on the chain too decides the order of waiting and destroying in one place. The
   * second and later calls return the same completion (returning earlier would let the caller treat
   * it as "destroyed" and move on).
   */
  dispose(): Promise<void> {
    this.#disposal ??= this.#chain(() => {
      if (this.#state.ownsGpu) this.#state.gpu.destroy();
    });
    return this.#disposal;
  }

  /** Supports `await using` (Explicit Resource Management) — an alias of {@link dispose}. */
  [Symbol.asyncDispose](): Promise<void> {
    return this.dispose();
  }
}
