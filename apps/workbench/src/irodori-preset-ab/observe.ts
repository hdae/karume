/**
 * One observation of an Irodori preset A/B (`irodori-preset-ab`): a device acquired, one preset's
 * pipeline built on it with the diagnostics callback, a latent generated with `onEvent` until the
 * first denoise step completes, its latent copied and the generation aborted by a throw from the
 * callback (how `generateLatent` stops at a step), the pipeline disposed, the device destroyed. No
 * two pipelines live together. Passing `onEvent` puts the DiT loop on the host path, so every `dit`
 * forward reports its diagnostics; the route of each is kept ({@link routeCounts}).
 *
 * The device and its pipelines come through {@link AcquireObservationDevice}, so `vp test` drives an
 * observation with fakes; the entry passes `acquireGpu` and `irodori.Pipeline.fromPretrained`.
 */

import type { LatentSnapshot, Pipeline, RunComponent } from "@karume/models/irodori";
import type { SessionDiagnostics } from "@karume/runtime";

import type { GpuOptions, OpenedDistribution } from "../entry.ts";

import { type AbCase, DURATION_SECONDS, SEED } from "./cases.ts";
import { type RouteCounts, routeCounts } from "./route.ts";

/** The part of `irodori.Pipeline` an observation uses. */
export type LatentPipeline = Pick<Pipeline, "generateLatent" | "dispose">;

/** The diagnostics callback of a pipeline, reading only the planned dispatches of a run. */
export type DiagnosticsSink = (
  component: RunComponent,
  diagnostics: Pick<SessionDiagnostics, "lastRunPipelines">,
) => void;

/** A device for one observation, and how a pipeline of one preset is built on it. */
export type ObservationDevice = {
  /** `irodori.Pipeline.fromPretrained` of one preset on this device. */
  readonly pipeline: (
    ref: OpenedDistribution["ref"],
    options: {
      readonly model: string;
      readonly quant: string;
      readonly signal: AbortSignal;
      readonly onRunDiagnostics: DiagnosticsSink;
    },
  ) => Promise<LatentPipeline>;
  readonly destroy: () => void;
};

/** Acquires a device with the host's options (`acquireGpu` in the entry). */
export type AcquireObservationDevice = (options: GpuOptions) => Promise<ObservationDevice>;

/** What one observation saw. */
export type Step1Observation = {
  /** The latent after the first denoise step, `[frames, latentDim]` row-major. */
  readonly latent: Float32Array<ArrayBuffer>;
  readonly shape: readonly number[];
  /** The route of every `dit` run up to the capture, in run order. */
  readonly dit: readonly RouteCounts[];
};

/**
 * Runs `run` with a `capture` that keeps its value and throws a marker, which aborts the
 * generation; resolves to the captured value. Any other error is rethrown as it is, and a run that
 * ends without a capture is an error: a configuration that never reaches the point does not pass.
 */
export const captureThenAbort = async <T>(
  where: string,
  run: (capture: (value: T) => never) => Promise<unknown>,
): Promise<T> => {
  const stop = new Error(`${where}: the observation is captured; the generation stops here`);
  let captured: { readonly value: T } | undefined;
  try {
    await run((value) => {
      captured = { value };
      throw stop;
    });
  } catch (error) {
    if (error !== stop) throw error;
  }
  if (captured === undefined) {
    throw new Error(`${where}: the generation ended without completing a first denoise step`);
  }
  return captured.value;
};

/** The step-1 latent of `quant` on `input`, through a device and a pipeline of its own. */
export const observeStep1 = async (input: {
  readonly acquire: AcquireObservationDevice;
  readonly gpuOptions: GpuOptions;
  readonly ref: OpenedDistribution["ref"];
  readonly model: string;
  readonly quant: string;
  readonly input: AbCase;
  readonly signal: AbortSignal;
}): Promise<Step1Observation> => {
  const { model, quant, signal } = input;
  const where = `${model}/${quant}, case ${input.input.name}`;
  const dit: RouteCounts[] = [];
  const device = await input.acquire({ ...input.gpuOptions });
  try {
    const pipeline = await device.pipeline(input.ref, {
      model,
      quant,
      signal,
      onRunDiagnostics: (component, diagnostics) => {
        if (component !== "dit") return;
        dit.push(routeCounts(diagnostics.lastRunPipelines, `${where}: dit run ${dit.length + 1}`));
      },
    });
    try {
      const { caption } = input.input;
      const snapshot = await captureThenAbort<LatentSnapshot>(where, (capture) =>
        pipeline.generateLatent({
          text: input.input.text,
          ...(caption === undefined ? {} : { caption }),
          seed: SEED,
          durationSeconds: DURATION_SECONDS,
          onEvent: (event) => {
            // A throw from the callback is how a generation stops (GenerateRequest.onEvent).
            signal.throwIfAborted();
            if (event.kind === "denoise-step" && event.step === 1) capture(event.copyLatents());
          },
        }),
      );
      if (dit.length === 0) {
        throw new Error(`${where}: no dit run reported its diagnostics before the first step`);
      }
      return { latent: snapshot.data, shape: [...snapshot.shape], dit };
    } finally {
      await pipeline.dispose();
    }
  } finally {
    device.destroy();
  }
};
