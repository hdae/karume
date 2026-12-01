/**
 * Maps the **GPU prerequisites** a `Quant` declares (`gpuFeatures` = GPU features that can only be
 * requested at device creation — ADR 0038 §3 / `requiredLimits` = minimum values of device limits
 * that must be met — ADR 0038 §7) → the request to `acquireGpu`, and the check against the
 * counterpart (an acquired `GpuContext` or the adapter's measured values) (**pipeline-independent
 * shared processing** — the feature side is used the same way by the admission and construction of
 * every family (both `fromAssets` and `fromPretrained`), the limits side by every family's
 * `fromPretrained`).
 *
 * The two halves differ in force. A feature is a **request** (DECIDED: ADR 0147 decision 8): a
 * device the family acquires asks for it only where it works (`"available"`), and a device without
 * it runs the settings that need it on the runtime's defined path, told once per device by the
 * runtime's device switches (`applyDeviceSwitches` of `@karume/runtime` — the one table of which
 * value switches; this module keeps none). A declared limit is a **requirement**: a GPU that falls
 * short is refused, since no setting relaxes it.
 *
 * MUST: not exported from the barrel (for the same reason as the co-located `options.ts` — it is an
 * internal mechanism that translates the distribution's declarations into runtime knobs, not a
 * surface the user touches). It sits next to the `session` mapping because both translate **fields
 * of the same `Quant`** into runtime knobs.
 *
 * MUST: the key set of the table **covers** `Required<GpuFeaturesSpec>` — when a feature is added to
 * `GpuFeaturesSpec`, this declaration fails type checking. Every family goes through this one table
 * — if each family read `quant.gpuFeatures?.<field> === true` line by line on its own, then when a
 * field is added **every family would still pass type checking** and silently drop that request
 * (= a device acquired without a feature the distribution asked for where the adapter has it).
 *
 * NOTE: this exhaustive-table shape cannot be reused for `requiredLimits` — features are a total
 * mapping that "knows every field to build the request", whereas limits are a **partial mapping**
 * (it looks only at the limits the distribution wrote and claims nothing about unwritten limits —
 * no field = runs on the WebGPU guaranteed defaults, the semantics of ADR 0089 decision 3).
 * Vocabulary drift itself is pinned on both the hub and the runtime side by
 * `tests/limit_vocabulary_test.ts`.
 */

import type { GpuFeaturesSpec, RequiredLimitsSpec } from "@karume/hub";
import {
  type AcquireGpuOptions,
  applyDeviceSwitches,
  type DeviceFacts,
  deviceSwitches,
  type GpuContext,
  readAdapterLimits,
  type RequiredLimits,
  type SessionOptions,
} from "@karume/runtime";

type GpuFeatureEntry = {
  /** Whether the distribution requests this feature. */
  readonly wanted: (spec: GpuFeaturesSpec) => boolean;
  /**
   * The field added to `acquireGpu` when requesting it: only where it works on the adapter (a
   * request, not a requirement — the module doc).
   */
  readonly acquire: AcquireGpuOptions;
  /** The feature's spelling in diagnostics and in the device's facts (the WebGPU-side name). */
  readonly label: string;
  /** The field added to the declaration when it is required ({@link sessionGpuFeatures}). */
  readonly declare: GpuFeaturesSpec;
};

const FEATURES = {
  shaderF16: {
    // Annotated in place: the exported `GpuFeatureName` reads this table's type, so JSR's
    // public-API check needs every symbol of it explicitly typed.
    wanted: (spec: GpuFeaturesSpec): boolean => spec.shaderF16 === true,
    acquire: { shaderF16: "available" },
    label: "shader-f16",
    declare: { shaderF16: true },
  },
} as const satisfies { readonly [K in keyof Required<GpuFeaturesSpec>]: GpuFeatureEntry };

/**
 * The WebGPU names of the device features settings can require (the labels of {@link FEATURES}).
 */
export type GpuFeatureName = (typeof FEATURES)[keyof typeof FEATURES]["label"];

/**
 * A device with the features a distribution can declare ({@link FEATURES}) but `absent`, and no
 * other fact: the pair {@link needsFeature} compares.
 *
 * MUST: built on each call, not at module scope (no execution at import — the barrel's
 * tree-shaking condition).
 */
const declarableFeatures = (absent?: string): DeviceFacts => ({
  features: Object.values(FEATURES)
    .map((feature) => feature.label)
    .filter((label) => label !== absent),
  wgslLanguageFeatures: [],
  subgroupLanesLinear: false,
  limits: { maxComputeWorkgroupStorageSize: 0 },
});

/**
 * Whether `options` need the feature `label` to run as requested: the runtime's device switches
 * (`deviceSwitches` of `@karume/runtime`) switch more on a device without it than on one with it,
 * every other fact the same. Read from the runtime's derivation, so which value needs which feature
 * is stated once, there (the module doc).
 */
const needsFeature = (label: string, options: SessionOptions): boolean => {
  const keys = (device: DeviceFacts): string =>
    deviceSwitches(options, device)
      .switches.map((entry) => entry.key)
      .join(",");
  return keys(declarableFeatures(label)) !== keys(declarableFeatures());
};

/**
 * The device features the settings `options` need to run as requested (on a device without one
 * the runtime's Session switches them — {@link needsFeature}), by their WebGPU names
 * (`"shader-f16"` for an f16 compute).
 */
export const requiredGpuFeatures = (options: SessionOptions): readonly GpuFeatureName[] =>
  Object.values(FEATURES)
    .filter((feature) => needsFeature(feature.label, options))
    .map((feature) => feature.label);

/**
 * Adds to the features the quant declared the features that the **effective** `SessionOptions`
 * (after explicit settings are composed in — `resolveSessionOptions` in `./options.ts`) require.
 *
 * MUST: every family requests (`acquireGpu`) this return value — including families without an
 * explicit override. Looking only at the quant's declaration (`gpuFeatures`), f16 compute that the
 * declaration does not request (an explicit `linearCompute: "f16"`, or a distribution that wrote it
 * in `session` but left out `gpuFeatures`) would leave shader-f16 unrequested on a device the
 * family acquires, so the f16 compute would run as f32 on an adapter that has the feature.
 * "Requested features = declared ∪ the features the effective settings require" is not written
 * separately per family.
 * NOTE: when nothing is added it returns `spec` as is (the same value as looking at the declaration
 * only — that every quant of the distribution mirror has this shape is checked by
 * `packages/e2e/tests/e2e_session_options_mirror_test.ts`).
 */
export const sessionGpuFeatures = (
  spec: GpuFeaturesSpec | undefined,
  options: SessionOptions,
): GpuFeaturesSpec | undefined => {
  let merged = spec;
  for (const feature of Object.values(FEATURES)) {
    const declared = merged !== undefined && feature.wanted(merged);
    if (!declared && needsFeature(feature.label, options)) {
      merged = { ...merged, ...feature.declare };
    }
  }
  return merged;
};

/**
 * Builds `acquireGpu` options that request only the declared features, each as `"available"` —
 * requested where the adapter has it and its known-answer run passes, otherwise the device is
 * acquired without it (`acquireGpu` decides, and tells a canary miss once) and the settings that
 * need it switch at Session construction — plus, when the effective `SessionOptions` declare the
 * online attention (`attentionScoreStorage: "none"`, ADR 0132 decision 5), `subgroups:
 * "available"`: the kernel's subgroup form is faster and bit-identical to its portable form, so the
 * features are requested when the device can run the 32-lane form (`acquireGpu` decides — ADR 0132
 * addendum of 2026-11-14) and never required (a default preset still declares no `gpuFeatures` —
 * ADR 0128 C1).
 */
export const toAcquireGpuOptions = (
  spec: GpuFeaturesSpec | undefined,
  options?: SessionOptions,
): AcquireGpuOptions => {
  let acquire: AcquireGpuOptions =
    options?.attentionScoreStorage === "none" ? { subgroups: "available" } : {};
  if (spec === undefined) return acquire;
  for (const feature of Object.values(FEATURES)) {
    if (feature.wanted(spec)) acquire = { ...acquire, ...feature.acquire };
  }
  return acquire;
};

/**
 * Matches the `requiredLimits` the distribution declared against the GPU-side limits (ADR 0089
 * decision 5).
 *
 * Only **the limits written in the spec** are checked (a partial mapping — the NOTE of the module
 * doc). Shortfalls are listed **all at once** and rejected (fixing them one at a time would never
 * show the full picture of what the environment lacks).
 *
 * @param limits The counterpart. `GpuContext.limits` for a shared GPU, the measured values of
 *   `readAdapterLimits()` on the self-acquiring path — both come from the same formula of
 *   `planRequiredLimits`, so they are the same measure.
 * @param where Subject of the diagnostic (`"anima.Pipeline: quant 'bf16'"`).
 */
export const assertRequiredLimitsSatisfied = (
  spec: RequiredLimitsSpec | undefined,
  limits: RequiredLimits,
  where: string,
): void => {
  if (spec === undefined) return;
  // Moved onto an index-signature surface by the type annotation (that the key vocabulary agrees
  // between hub and runtime is the check of `tests/limit_vocabulary_test.ts`; here it only looks up
  // by name).
  const declared: Readonly<Record<string, number | undefined>> = spec;
  const granted: Readonly<Record<string, number | undefined>> = limits;
  const shortfalls: string[] = [];
  for (const name of Object.keys(declared)) {
    const required = declared[name];
    if (required === undefined) continue;
    const actual = granted[name];
    if (actual === undefined) {
      // Vocabulary drift (a name hub accepted that the runtime does not have). Skipping it silently
      // goes back to "a declared limit nobody looks at" = a silent ceiling.
      throw new Error(
        `${where}: the required limit '${name}' is not in the runtime's limits` +
          ` (vocabulary drift between hub and runtime — tests/limit_vocabulary_test.ts)`,
      );
    }
    if (actual < required)
      shortfalls.push(`${name}: required ${required} / this GPU has ${actual}`);
  }
  if (shortfalls.length > 0) {
    throw new Error(
      `${where}: this GPU does not meet the required device limits: ${shortfalls.join(", ")}` +
        ` (choose another quant)`,
    );
  }
};

/**
 * The steps of construction once the GPU is in hand (acquired by the family, or the shared
 * `options.gpu`): the declared `requiredLimits` are met ({@link assertRequiredLimitsSatisfied} — a
 * GPU short of one is refused), then the device switches of the effective settings are told, once
 * per device (`applyDeviceSwitches` of `@karume/runtime` — a device without a feature a setting
 * needs runs it on the runtime's defined path, and the Sessions built on the device later stay
 * silent). The refusal comes first, so a refused GPU tells no switch. The one implementation every
 * family's construction calls right after `options.gpu ?? acquireGpu(...)`.
 *
 * MUST: every family goes through this one function rather than writing the two steps itself.
 * Written by hand in each family, one family can drop the limits half for a device it acquired
 * itself, and neither type checking nor the other families notice.
 * MUST: the limits are matched for a device acquired here too, not only for a shared one —
 * `fromAssets` has no check before the GPU (`fromPretrained` checks the adapter values), so without
 * it a shortfall surfaces only at Session construction, and a declaration stricter than the real
 * demand is never compared at all.
 * MUST: the switches are told here for a device acquired here — that is the load's acquisition, so
 * a switch is told when the device is in hand rather than at a Session built later (Anima and
 * Irodori build theirs at the first generation).
 *
 * NOTE: for a shared GPU this repeats what the family's admission already did (that one also runs
 * before the weights are read). The limits are a pure comparison and the switches' warnings are
 * once per device, so repeating them has no effect — the same trade as
 * {@link assertRequiredLimitsBeforeDownload}.
 *
 * @param sessionOptions The effective settings (the quant declaration composed with the explicit
 *   ones), the ones the family's Sessions are given.
 * @param where Subject of the diagnostic (`"anima.Pipeline: quant 'bf16'"`).
 */
export const assertAcquiredGpuCapabilities = (
  sessionOptions: SessionOptions,
  requiredLimits: RequiredLimitsSpec | undefined,
  gpu: GpuContext,
  where: string,
): void => {
  assertRequiredLimitsSatisfied(requiredLimits, gpu.limits, where);
  applyDeviceSwitches(gpu, sessionOptions);
};

/**
 * The limits check **before download**, called from the admission step of `fromPretrained`
 * (ADR 0089 decision 5).
 *
 * With a shared GPU (`options.gpu`) it matches that GPU's `limits`; on the self-acquiring path it
 * reads the adapter once ({@link readAdapterLimits} — creates no device and does not keep the
 * adapter) and matches against that. In an environment without a GPU this becomes a
 * `GpuUnavailableError` and **not a single byte of weights is downloaded** (that is why this step
 * exists — previously it failed after transferring several GiB).
 *
 * MUST: read the adapter once even for a distribution without a declaration
 * (`spec === undefined`). What this buys is **only the early detection of a missing GPU**; without a
 * spec the limits comparison is a no-op at the entry of {@link assertRequiredLimitsSatisfied} (the
 * semantics of ADR 0089 decision 3, "no field = runs on the default spec", do not change by a single
 * character). Not reading it would make only distributions without a declaration receive the
 * missing-GPU failure **after downloading every weight** = the very failure shape this step exists to
 * remove would remain (every family's `#build` always goes through `acquireGpu` when `options.gpu` is
 * absent, so `fromPretrained` never completes in an environment without a GPU).
 *
 * NOTE: the extra cost is a single `requestAdapter` round trip (the adapter is not kept, so the risk
 * of it expiring does not grow — {@link readAdapterLimits}). On the path that receives a shared GPU
 * the adapter is not read at all.
 *
 * NOTE: on the shared-GPU path each family's admission function has already run the same check
 * (that one also guards the `fromAssets` surface). It is compared once more here so that every
 * family's `fromPretrained` can write it as **the same one line** — it is a pure numeric comparison,
 * so checking twice has no side effects.
 */
export const assertRequiredLimitsBeforeDownload = async (
  spec: RequiredLimitsSpec | undefined,
  sharedGpu: GpuContext | undefined,
  where: string,
): Promise<void> => {
  const limits = sharedGpu === undefined ? await readAdapterLimits() : sharedGpu.limits;
  assertRequiredLimitsSatisfied(spec, limits, where);
};
