/**
 * The pure parts of an Irodori preset A/B (`irodori-preset-ab`): the reference partner of the
 * practical preset, read from the manifest, and how two step-1 latents compare. Ported from the
 * repository's self A/B check (`packages/e2e/tests/helpers/ab-gate.ts`) — the workbench imports no
 * test code — with the same rules: the partner is the one preset with the practical preset's
 * weights, an empty `session` and no GPU feature the practical preset does not need; the distance
 * is accumulated in f64; NaN is never read as a distance of 0.
 */

import type { GpuFeaturesSpec, SessionSpec } from "@karume/hub";

/** The part of a manifest the partner is read from (a `Manifest` is assignable to it). */
export type QuantTable = {
  readonly models: Readonly<
    Record<
      string,
      {
        readonly quants: Readonly<
          Record<
            string,
            {
              readonly weights: Readonly<Record<string, string>>;
              readonly session: SessionSpec;
              readonly gpuFeatures?: GpuFeaturesSpec;
            }
          >
        >;
      }
    >
  >;
};

const sameWeights = (
  left: Readonly<Record<string, string>>,
  right: Readonly<Record<string, string>>,
): boolean => {
  const keys = Object.keys(left);
  return (
    keys.length === Object.keys(right).length &&
    keys.every((key) => Object.hasOwn(right, key) && right[key] === left[key])
  );
};

/** The features a preset requires (`shaderF16: false` requires nothing). */
const requiredFeatures = (features: GpuFeaturesSpec | undefined): ReadonlySet<string> =>
  new Set(
    Object.entries(features ?? {})
      .filter(([, required]) => required === true)
      .map(([name]) => name),
  );

/**
 * The reference partner of the practical preset `quant` of `model`: the one other preset with the
 * same `weights` mapping, an empty `session` and required GPU features that are a subset of the
 * practical preset's. Throws, naming `manifestName`, when the model or the preset is missing, when
 * the practical preset's own `session` is empty (it would be a reference itself), and when the
 * candidates are not exactly one (none: no reference path is distributed; several: which one the
 * distance is against would be a choice).
 */
export const referencePartner = (
  manifest: QuantTable,
  model: string,
  quant: string,
  manifestName: string,
): string => {
  if (!Object.hasOwn(manifest.models, model)) {
    throw new Error(
      `${manifestName} has no model '${model}' (it has ${Object.keys(manifest.models).join(", ")})`,
    );
  }
  const { quants } = manifest.models[model];
  if (!Object.hasOwn(quants, quant)) {
    throw new Error(
      `${manifestName}: model '${model}' has no preset '${quant}' (it has ${Object.keys(quants).join(", ")})`,
    );
  }
  const practical = quants[quant];
  if (Object.keys(practical.session).length === 0) {
    throw new Error(
      `${manifestName}: preset '${quant}' of model '${model}' has an empty session, so it runs the reference path and cannot be the practical side of the A/B`,
    );
  }
  const practicalFeatures = requiredFeatures(practical.gpuFeatures);
  const candidates = Object.keys(quants).filter((name) => {
    if (name === quant) return false;
    const candidate = quants[name];
    return (
      sameWeights(candidate.weights, practical.weights) &&
      Object.keys(candidate.session).length === 0 &&
      [...requiredFeatures(candidate.gpuFeatures)].every((feature) =>
        practicalFeatures.has(feature),
      )
    );
  });
  if (candidates.length !== 1) {
    throw new Error(
      `${manifestName}: model '${model}' has ${candidates.length} reference partners of '${quant}' (presets with the same weights, an empty session and no GPU feature '${quant}' does not need: ${candidates.join(", ") || "none"}); the A/B needs exactly one`,
    );
  }
  return candidates[0];
};

const assertSameLength = (practical: Float32Array, reference: Float32Array): void => {
  if (practical.length !== reference.length) {
    throw new Error(
      `The latents differ in length (practical ${practical.length}, reference ${reference.length}): they are not the same observation`,
    );
  }
};

/**
 * ‖p − r‖₂ / ‖r‖₂, accumulated in f64. A non-finite value in either latent, or a reference of norm
 * 0, gives a non-finite result.
 */
export const relRms = (practical: Float32Array, reference: Float32Array): number => {
  assertSameLength(practical, reference);
  let difference = 0;
  let norm = 0;
  for (let index = 0; index < reference.length; index += 1) {
    const delta = practical[index] - reference[index];
    difference += delta * delta;
    norm += reference[index] * reference[index];
  }
  return Math.sqrt(difference) / Math.sqrt(norm);
};

/** max |p − r| over the elements; NaN when any difference is NaN (a `>` test alone would skip it). */
export const maxAbs = (practical: Float32Array, reference: Float32Array): number => {
  assertSameLength(practical, reference);
  let worst = 0;
  for (let index = 0; index < reference.length; index += 1) {
    const difference = Math.abs(practical[index] - reference[index]);
    if (Number.isNaN(difference)) return Number.NaN;
    if (difference > worst) worst = difference;
  }
  return worst;
};

/** Whether two latents hold the same 32-bit words (NaN compared by its bits). */
export const sameBits = (left: Float32Array, right: Float32Array): boolean => {
  assertSameLength(left, right);
  const leftBits = new Uint32Array(left.buffer, left.byteOffset, left.length);
  const rightBits = new Uint32Array(right.buffer, right.byteOffset, right.length);
  return leftBits.every((word, index) => word === rightBits[index]);
};

/** The number of NaN and ±Infinity elements. */
export const nonFiniteCount = (values: Float32Array): number =>
  values.reduce((count, value) => (Number.isFinite(value) ? count : count + 1), 0);
