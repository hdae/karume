/**
 * How far Irodori's practical preset (`i8-a8`: int8 weights, `linearCompute: "a8"`) is from its
 * reference partner (the same weights with an empty `session`, read from the manifest — `i8` today)
 * at the step-1 latent, on the device at hand: the observation of the repository's self A/B check of
 * Irodori, taken through the public pipeline (`irodori.Pipeline.fromPretrained`, `generateLatent`
 * with `onEvent`, aborted once the first denoise step completes) so a browser on another backend can
 * take it too. Per case the practical preset is observed twice and the partner once, each on a
 * device of its own (acquired as the pipeline acquires its own: the presets declare no feature) and
 * disposed before the next.
 *
 * The verdict is what holds on any device: the practical preset repeats itself bit for bit, differs
 * from the reference, stays finite, and its `dit` runs take the integer route while the reference's
 * do not. relRMS and max abs are measurements; no band of another machine is embedded.
 *
 * SPEC: docs/spec/workbench.md#the-entries
 */

import { Pipeline } from "@karume/models/irodori";
import { acquireGpu } from "@karume/runtime";

import type { Entry } from "../../entry.ts";
import type { AcquireObservationDevice } from "../../irodori-preset-ab/observe.ts";
import { CASE_CHOICES, MODELS } from "../../irodori-preset-ab/record.ts";
import { runIrodoriPresetAb } from "../../irodori-preset-ab/run.ts";
import { sourceParameter } from "../../local-parameters.ts";

/** A device per observation: `acquireGpu` with the host's options, one `Pipeline.fromPretrained` on it. */
const acquireDevice: AcquireObservationDevice = async (options) => {
  const gpu = await acquireGpu({ ...options });
  return {
    pipeline: (ref, pipelineOptions) => Pipeline.fromPretrained(ref, { gpu, ...pipelineOptions }),
    destroy: () => gpu.destroy(),
  };
};

const entry: Entry = {
  id: "irodori-preset-ab",
  title: "Irodori preset A/B",
  description:
    "The step-1 latent of Irodori's practical preset i8-a8 against its reference partner (the same weights, an empty session) on this device: relRMS and max abs measured; pass when i8-a8 repeats bit for bit, differs from the reference, stays finite and its dit runs take the integer route while the reference's do not.",
  parameters: [
    {
      kind: "choice",
      name: "model",
      label: "Model (its mirror's mount)",
      options: MODELS,
      default: "v4.1-small",
    },
    {
      kind: "choice",
      name: "case",
      label: "Case (no-ref: text only; caption: text and a voice-design caption)",
      options: CASE_CHOICES,
      default: "both",
    },
    sourceParameter("How a browser reads the distribution"),
  ],
  run: (context) => runIrodoriPresetAb(context, acquireDevice),
};

export default entry;
