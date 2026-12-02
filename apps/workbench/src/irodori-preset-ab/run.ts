/**
 * The run of an Irodori preset A/B (`irodori-preset-ab`): the model's mirror opened, its manifest
 * read for the reference partner of the practical preset, then per case three observations of the
 * step-1 latent — the reference partner, the practical preset, the practical preset again — each on a
 * device and a pipeline of its own, released before the next. The devices come through an
 * {@link AcquireObservationDevice}, so `vp test` drives the whole run with fakes.
 */

import { loadManifest, MANIFEST_FILENAME } from "@karume/hub";
import { choiceValue } from "@karume/sweep-app-support/parameters";
import type { EntryResult } from "@karume/sweep-app-support/record";

import type { RunContext } from "../entry.ts";
import { SOURCE_KINDS } from "../local-parameters.ts";

import { referencePartner } from "./compare.ts";
import { type AcquireObservationDevice, observeStep1, type Step1Observation } from "./observe.ts";
import {
  CASE_CHOICES,
  type CaseResult,
  caseResult,
  casesOf,
  MODEL_MOUNTS,
  MODELS,
  PRACTICAL_PRESET,
  presetAbData,
  presetAbRequest,
  presetAbResult,
} from "./record.ts";

/** One run of the entry over `context`, each observation's device from `acquire`. */
export const runIrodoriPresetAb = async (
  context: RunContext,
  acquire: AcquireObservationDevice,
): Promise<EntryResult> => {
  const { parameters, gpuOptions, signal, progress, openDistribution } = context;
  const model = choiceValue(parameters, "model", MODELS);
  const cases = casesOf(choiceValue(parameters, "case", CASE_CHOICES));
  const opened = await openDistribution(
    MODEL_MOUNTS[model],
    choiceValue(parameters, "source", SOURCE_KINDS),
  );
  const { manifest } = await loadManifest(opened.ref, { signal });
  const reference = referencePartner(
    manifest,
    model,
    PRACTICAL_PRESET,
    `${opened.facts.directory}/${MANIFEST_FILENAME}`,
  );
  const request = presetAbRequest({ model, cases, reference });
  const results: CaseResult[] = [];
  for (const input of cases) {
    const observe = (quant: string, label: string): Promise<Step1Observation> => {
      signal.throwIfAborted();
      progress(`${input.name}: ${label}`);
      return observeStep1({ acquire, gpuOptions, ref: opened.ref, model, quant, input, signal });
    };
    const referenceRun = await observe(reference, `${reference} (reference)`);
    const first = await observe(PRACTICAL_PRESET, `${PRACTICAL_PRESET} (practical, 1 of 2)`);
    const second = await observe(PRACTICAL_PRESET, `${PRACTICAL_PRESET} (practical, 2 of 2)`);
    results.push(caseResult(input.name, { practical: [first, second], reference: referenceRun }));
  }
  return presetAbResult(presetAbData({ request, distribution: opened.facts, cases: results }));
};
