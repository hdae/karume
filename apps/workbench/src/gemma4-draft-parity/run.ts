/**
 * The run of the Gemma 4 draft-parity check (`gemma4-draft-parity`): the q4_0 QAT mirror opened, the
 * model's reference quant read from its manifest, the goldens read from the fetched test-asset root
 * before any weight is fetched, then the model and drafter containers opened, one device acquired,
 * the pair built on it and every case run through `@karume/gemma4-drafter-check` — the code case ⑤
 * of the QAT mirror e2e runs. The pair is released (the drafter first) and the device destroyed
 * however the run ends. The device and the containers come through a {@link DraftParityHost}, so
 * `vp test` drives the whole run with fakes.
 */

import {
  type AssetProgress,
  type LoadedManifest,
  loadManifest,
  MANIFEST_FILENAME,
} from "@karume/hub";
import { modelConfig } from "@karume/gemma4-app-support/settings";
import {
  DRAFTER_CASES,
  type DraftCaseCounts,
  type DraftComponent,
  type DrafterCase,
  type DrafterGolden,
  drafterGoldenPath,
  type DraftPair,
  type DraftTarget,
  openDraftPair,
  parseDrafterGolden,
  runDraftCase,
} from "@karume/gemma4-drafter-check";
import type { GpuContext } from "@karume/runtime";
import {
  booleanValue,
  choicesValue,
  choiceValue,
  ParameterError,
} from "@karume/sweep-app-support/parameters";
import type { EntryResult } from "@karume/sweep-app-support/record";

import type { GpuOptions, RunContext } from "../entry.ts";
import { SOURCE_KINDS } from "../local-parameters.ts";
import { fetchLine } from "../session-ab/progress.ts";
import { sha256Hex } from "../sha256.ts";

import {
  DRAFTER_ROLE,
  draftParityData,
  draftParityResult,
  FULL_STATE_STORAGES,
  type GoldenFacts,
  MODELS,
  MOUNT,
  referenceQuant,
  sessionOptionsOf,
  TARGET_ROLE,
} from "./record.ts";

/** The two opened containers of the reference quant, and the sha256 of each one's part 0. */
export type DraftParityComponents = {
  readonly target: DraftTarget;
  readonly drafter: DraftComponent;
  readonly part0Sha256: { readonly model: string; readonly drafter: string };
};

/** What the run takes from its host besides the run context. */
export type DraftParityHost = {
  /** The device the pair runs on (the run destroys it). */
  readonly acquireDevice: (gpuOptions: GpuOptions) => Promise<GpuContext>;
  /** Opens `role` of `model` / `quant` (its descriptor, then its weight parts with their progress). */
  readonly openComponents: (
    loaded: LoadedManifest,
    model: string,
    quant: string,
    signal: AbortSignal,
    onProgress: (role: string, progress: AssetProgress) => void,
  ) => Promise<DraftParityComponents>;
};

/** A case's status line is reported once the prompt is prefilled, every 20 cycles and at the end. */
const CYCLE_REPORT = 20;

/** One run of the entry over `context`. */
export const runGemma4DraftParity = async (
  context: RunContext,
  host: DraftParityHost,
): Promise<EntryResult> => {
  const { parameters, gpuOptions, signal, progress, openDistribution, openTestAsset } = context;
  const model = choiceValue(parameters, "model", MODELS);
  const cases = choicesValue(parameters, "cases", DRAFTER_CASES);
  if (cases.length === 0) {
    throw new ParameterError("cases", `choose at least one of ${DRAFTER_CASES.join(", ")}`);
  }
  const fullStateStorage = choiceValue(parameters, "fullStateStorage", FULL_STATE_STORAGES);
  const recordHidden = booleanValue(parameters, "recordHidden");
  const recordStates = booleanValue(parameters, "recordStates");
  if (recordStates && cases.length > 1) {
    throw new ParameterError(
      "recordStates",
      `the state slots of one case take most of the 64 MiB record limit (26B's longest case fits it only with f16 full states); run one case at a time (${cases.length} were chosen)`,
    );
  }
  const opened = await openDistribution(MOUNT, choiceValue(parameters, "source", SOURCE_KINDS));
  const loaded = await loadManifest(opened.ref, { signal });
  const quant = referenceQuant(
    loaded.manifest,
    model,
    `${opened.facts.directory}/${MANIFEST_FILENAME}`,
  );
  const config = modelConfig(loaded.manifest, model);
  const session = sessionOptionsOf(fullStateStorage);

  // The goldens first: a missing one fails before gigabytes of weights are fetched.
  const goldens: {
    readonly name: DrafterCase;
    readonly golden: DrafterGolden;
    readonly facts: GoldenFacts;
  }[] = [];
  for (const name of cases) {
    progress(`reading the ${name} golden`);
    const asset = await openTestAsset(drafterGoldenPath(model, name));
    const bytes = await asset.file.read(0, asset.file.size);
    goldens.push({
      name,
      golden: parseDrafterGolden(bytes, asset.facts.path),
      facts: { ...asset.facts, sha256: await sha256Hex(bytes) },
    });
  }

  const components = await host.openComponents(loaded, model, quant, signal, (role, fetched) =>
    progress(fetchLine(role, fetched)),
  );
  signal.throwIfAborted();
  const gpu = await host.acquireDevice(gpuOptions);
  let pair: DraftPair | undefined;
  let routedExperts = false;
  const results: (DraftCaseCounts & {
    readonly name: DrafterCase;
    readonly golden: GoldenFacts;
  })[] = [];
  try {
    progress(`building the ${TARGET_ROLE} and ${DRAFTER_ROLE} Sessions of ${model} / ${quant}`);
    pair = await openDraftPair({
      gpu,
      target: components.target,
      drafter: components.drafter,
      config,
      session,
      where: `${MOUNT}/${model} / ${quant}`,
    });
    routedExperts = pair.routedExperts;
    for (const { name, golden, facts } of goldens) {
      progress(`${name}: prefilling ${golden.prompt.length} prompt rows`);
      const counts = await runDraftCase(pair, golden, {
        signal,
        keepHidden: recordHidden,
        keepStates: recordStates,
        onProgress: ({ cycle, cycles }) => {
          if (cycle === cycles || cycle % CYCLE_REPORT === 0) {
            progress(`${name}: cycle ${cycle} / ${cycles}`);
          }
        },
      });
      results.push({ name, golden: facts, ...counts });
    }
  } finally {
    try {
      await pair?.dispose();
    } finally {
      gpu.destroy();
    }
  }
  return draftParityResult(
    draftParityData({
      request: {
        mount: MOUNT,
        model,
        quant,
        cases,
        fullStateStorage,
        session,
        recordHidden,
        recordStates,
      },
      distribution: opened.facts,
      containers: components.part0Sha256,
      routedExperts,
      cases: results,
    }),
  );
};
