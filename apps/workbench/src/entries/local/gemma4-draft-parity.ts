/**
 * The draft-parity check of the q4_0 QAT line's MTP drafter on this host's device: the drafter's
 * drafts, teacher-forced along the torch drafter's golden continuation, against the torch drafter's,
 * through `@karume/gemma4-drafter-check` — the code case ⑤ of the QAT mirror e2e runs, so 26B A4B,
 * which a 12 GB GPU cannot hold, can be checked in a browser on a GPU that holds it. Only the model
 * and drafter containers of the model's reference quant are opened; the goldens are read from the
 * fetched test-asset root. The device is `acquireGpu` with the host's options and nothing else, as
 * the e2e acquires it.
 *
 * SPEC: docs/spec/workbench.md#the-entries
 */

import { acquireGpu } from "@karume/runtime";
import { DRAFTER_CASES } from "@karume/gemma4-drafter-check";

import type { Entry } from "../../entry.ts";
import {
  DRAFTER_ROLE,
  FULL_STATE_STORAGES,
  MODELS,
  TARGET_ROLE,
} from "../../gemma4-draft-parity/record.ts";
import { type DraftParityHost, runGemma4DraftParity } from "../../gemma4-draft-parity/run.ts";
import { sourceParameter } from "../../local-parameters.ts";
import { openComponentModel } from "../../session-ab/component-model.ts";

const host: DraftParityHost = {
  acquireDevice: (gpuOptions) => acquireGpu({ ...gpuOptions }),
  openComponents: async (loaded, model, quant, signal, onProgress) => {
    const target = await openComponentModel(loaded, model, quant, TARGET_ROLE, signal, (fetched) =>
      onProgress(TARGET_ROLE, fetched),
    );
    const drafter = await openComponentModel(
      loaded,
      model,
      quant,
      DRAFTER_ROLE,
      signal,
      (fetched) => onProgress(DRAFTER_ROLE, fetched),
    );
    return {
      target: {
        graph: target.prepared.graph,
        createContainerSession: (gpu, options) =>
          target.prepared.createContainerSession(gpu, options),
        container: target.opened,
      },
      drafter: drafter.prepared,
      part0Sha256: { model: target.part0Sha256, drafter: drafter.part0Sha256 },
    };
  },
};

const entry: Entry = {
  id: "gemma4-draft-parity",
  title: "Gemma 4 draft parity",
  description:
    "The q4_0 QAT line's MTP drafter against the torch drafter's goldens on this device (the QAT mirror e2e's draft-parity check, the same code): pass when the drafts of the cases together match in at least 99% of the positions and no case's drafts are stuck; for a target that routes experts (26B A4B) the match rate is a measurement and only the stuck drafts decide.",
  parameters: [
    {
      kind: "choice",
      name: "model",
      label: "Model of the gemma4-qat mirror",
      options: MODELS,
      default: "26b",
    },
    {
      kind: "choices",
      name: "cases",
      label: "Golden cases (the e2e runs all three)",
      options: DRAFTER_CASES,
      default: DRAFTER_CASES,
    },
    {
      kind: "choice",
      name: "fullStateStorage",
      label:
        "Full state slots (f32: the e2e's; f16: less memory, which a 16 GB GPU may need for 26b)",
      options: FULL_STATE_STORAGES,
      default: "f32",
    },
    {
      kind: "boolean",
      name: "recordHidden",
      label:
        "Record the hidden state the drafter is given at every cycle (to compare with torch offline; about 9 MB of base64 for 26b's three cases)",
      default: false,
    },
    {
      kind: "boolean",
      name: "recordStates",
      label:
        "Record the target's state slots the drafter reads, every row a cycle read, as stored (one case only: they take most of the 64 MiB record limit, and 26B's longest case fits it only with f16 full states)",
      default: false,
    },
    sourceParameter("How a browser reads the distribution"),
  ],
  run: (context) => runGemma4DraftParity(context, host),
};

export default entry;
