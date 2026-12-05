// Real-weight Gemma 4 E2B / E4B / 12B / 26B A4B of the q4_0 QAT line through its distribution mirror
// (`models/karume-gemma4-qat/` — `dist.py --pipeline gemma4-qat`): the regular gemma pipeline opens
// it with the QAT MTP drafters (ADR 0096) borrowing the int4 embedding table of their target.
//
// Every weight of the line is the checkpoint's own 4-bit grid (int4 g32), the drafters' included,
// so the drafter of this line is int4 where the regular E2B drafter is int8, and it borrows an int4
// table whose scale is split on the table's pieces (ADR 0108 addendum 15). The cases, per model:
//
// ① the manifest entry (no GPU): weights `model` + `drafter`, one storage `i4` each; the default
//    seat `i4` (session {}) and the parallel and fused seat `i4-fast` (its session flags over
//    the same containers), every seat naming both roles as `i4`; 12B keeps its dialect and
//    suppressed ids
// ② the drafter container (no GPU): the admission the pipeline runs pairs it with its target —
//    the four external slots are the target's last sliding / full owner layers with the target's
//    shapes (12B: `l46` [1,8,1032,256] / `l47` [1,1,C,512]), the one shared initializer is the
//    target's `model.lm_head.weight`, and the `hidden` input is the target's width
// ③ speculation through the mirror (real GPU): `fromPretrained` with `speculative` builds the
//    drafter Session on the borrowed table, and a greedy chat turn with `speculative: "always"`
//    gives the same text, stop token and token count as the same turn without it, with at least
//    one draft accepted (the speculative path really ran) — for every seat of the model, the
//    parallel and fused one included (the regular line's check of its `i4-fast` seat: the
//    verify rows M = k + 1 and the decode row M = 1 take the same summation order)
// ④ greedy parity (real GPU): the greedy chain of each golden case of the product series, run
//    through the mirror both without and with speculation, equals the torch golden token for token
//    (each golden's top1 − top2 margin exceeds 2 × atol, so the comparison does not hinge on
//    numeric noise — token identity, not a tolerance band, like `e2e_gemma4_12b_test.ts` ⑤)
// ⑤ draft parity (real GPU, upstream parity — opt-in KARUME_UPSTREAM_PARITY=1 like
//    `e2e_gemma4_drafter_test.ts`): the drafter's drafts, teacher-forced along the golden
//    continuation of the drafter series (3 cases × 200 cycles × 3 steps), match the torch drafter's
//    in at least 99% of the positions (`e2e_gemma4_drafter_test.ts`'s floor — MUST NOT be moved to
//    the measurement), and the drafts are not stuck (at least 32 distinct ids per case, or the torch
//    drafter's own count where its golden repeats itself — 12B's short-en). For a target that routes
//    experts (26B A4B) the rate is logged as a measurement and not asserted, and the distinct floors
//    still are: where two router probabilities at the edge of the picked experts are closer than f32
//    summation-order noise the runtime picks another expert, and every later row's K/V, which the
//    drafter reads, leave torch's (its drafter's check against the floor is the 12-layer cut,
//    `e2e_gemma4_26b_cut_drafter_test.ts`). The golden's checks, the pair, the loop and the
//    judgement are `@karume/gemma4-drafter-check`'s, which the workbench's `gemma4-draft-parity`
//    entry runs too (26B A4B on a GPU that holds it)
//
// ## Assets
//
// The weights are the local mirror (ADR 0139 decision 1); without it every case SKIPs explicitly.
// The goldens are the recipe outputs in the test-asset root (decision 2): ④ reads
// `goldens/gemma4-<model>-qat-product/` (12B `goldens/gemma4-12b-product/`, shared with
// `e2e_gemma4_12b_test.ts`) — `greedy.<case>.safetensors` and the `reference.json` that binds
// them — and ⑤ reads `goldens/gemma4-<model>-qat-drafter/drafter-golden.<case>.safetensors`, under
// the fetched rule: absent from a complete fetch of the pinned dataset ⇒ FAIL (the per-model asset
// case); otherwise SKIP with the missing files and `node tools/test-assets/fetch.ts` in the title.
//
// ## GPU memory
//
// One pipeline (or one target + drafter pair) at a time; 12B with its drafter is about 7.2 GiB of
// weights + 0.8 GiB of slots at the default capacity 4096 — within a 12 GB GPU. 26B A4B (13.4 GiB of
// weights) is not held resident on a 12 GB GPU, so it takes no part in ③ and ④, and its ⑤ is held
// on such a GPU (`DRAFT_PARITY_HOLDS` — a stated SKIP) and runs on a GPU that holds it; on the
// 12 GB GPU its drafter's GPU checks run on the model cut after 12 layers
// (`e2e_gemma4_26b_cut_drafter_test.ts`).

import { isNotFound, readFile, readTextFileSync, statSync } from "@karume/test-support/fs";
import { afterAll, beforeAll, describe, it, test } from "vite-plus/test";
import { assert, assertEquals } from "@std/assert";
import { type Manifest, MANIFEST_FILENAME, parseManifest } from "@karume/hub";
import { acquireGpu, parseSafetensors, type SafetensorsFile } from "@karume/runtime";
import {
  DRAFTER_CASES,
  type DraftCaseCounts,
  distinctHolds,
  type DraftPair,
  drafterGoldenPath,
  judgeDraftParity,
  MATCH_FLOOR,
  openDraftPair,
  parseDrafterGolden,
  runDraftCase,
} from "@karume/gemma4-drafter-check";
import {
  type ChatMessage,
  type GenerationSequence,
  Pipeline,
  parsePipelineConfig,
  type PipelineConfig,
} from "../../models/gemma.ts";
import { gemma4RopeInputNames } from "../../models/src/gemma/rope.ts";
import { admitGemma4Drafter, GEMMA4_DRAFT_STEPS } from "../../models/src/gemma/speculative.ts";
import { openGemma4Ple } from "../../models/tests/helpers/gemma-mirror.ts";
import {
  mirrorDirectory,
  mirrorHasModel,
  mirrorRoot,
  openMirrorComponent,
} from "../../models/tests/helpers/mirror.ts";
import { GPU_AVAILABLE } from "../../models/tests/helpers/gpu.ts";
import { allResidentBytes } from "../../models/tests/helpers/ple-budget.ts";
import { ENVIRONMENT } from "../../runtime/tests/helpers/environment.ts";
import type { ReferenceHolds } from "../../runtime/tests/helpers/reference.ts";
import {
  goldenDir,
  TEST_ASSETS,
  TEST_ASSETS_ROOT,
  testAssetsFetched,
} from "@karume/test-support/test-assets";
import { UPSTREAM_PARITY, UPSTREAM_PARITY_OPT_IN } from "./helpers/upstream-parity.ts";

const MIRROR = mirrorRoot("karume-gemma4-qat");
const ASSEMBLE =
  "cd tools/export-recipes && uv run python dist.py --pipeline gemma4-qat" +
  " --model e2b --model e4b --model 12b --model 26b";
/** The command that restores the goldens (ADR 0139 decision 2). */
const FETCH_COMMAND = "node tools/test-assets/fetch.ts";

const MODELS = ["e2b", "e4b", "12b", "26b"] as const;
type Model = (typeof MODELS)[number];
/** The models of the GPU cases ③ and ④: the ones a 12 GB GPU holds resident with their drafter. */
const RESIDENT_MODELS: readonly Model[] = ["e2b", "e4b", "12b"];
/** The models of ⑤ (draft parity): every model, its drafter goldens in the test-asset dataset. */
const DRAFT_PARITY_MODELS: readonly Model[] = MODELS;
/**
 * Models whose ⑤ cannot run on a machine's GPU because the target is not resident there (ADR 0106
 * addendum decision 10, the rule of `e2e_gemma4_qat_reference_test.ts`'s held seats): model →
 * environment key → reason. The case SKIPs there with the reason in its title. Remove a row when
 * that machine can hold the model.
 */
const DRAFT_PARITY_HOLDS: ReferenceHolds = {
  "26b": {
    "node-nvidia-geforce-rtx-3080-ti":
      "26B A4B's 13.4 GiB of text weights exceed this 12 GB GPU (the load fails with" +
      " GpuOutOfMemoryError, observed 2026-11-08 on the held seat 26b/i4 of" +
      " e2e_gemma4_qat_reference_test.ts); its drafter is checked here on the 12-layer cut" +
      " (e2e_gemma4_26b_cut_drafter_test.ts)",
  },
};
/** The reason ⑤ of `model` is held on this machine (`undefined` = not held). */
const draftParityHeldReason = (model: Model): string | undefined => {
  const key = ENVIRONMENT.key;
  if (key === undefined || !Object.hasOwn(DRAFT_PARITY_HOLDS, model)) return undefined;
  const byEnvironment = DRAFT_PARITY_HOLDS[model];
  return Object.hasOwn(byEnvironment, key) ? byEnvironment[key] : undefined;
};

/** The roles of the manifest (`gemma4/distribution.py`). */
const MODEL = "model";
const DRAFTER = "drafter";
const VISION = "vision";
const VISION_STORAGE = "bf16";
/** The line's default seat and its one dtype label. */
const QUANT = "i4";
/**
 * The seats per model (`gemma4/distribution.py` — `gemma4_qat_q4_0_quants`): the reference seat
 * `i4` and the parallel and fused seat over the same containers.
 */
const SEATS: Record<Model, readonly string[]> = {
  e2b: [QUANT, "i4-fast"],
  e4b: [QUANT, "i4-fast"],
  "12b": [QUANT, "i4-fast"],
  "26b": [QUANT, "i4-fast"],
};
/** The session each seat declares (`GEMMA4_QAT_Q4_0_PARALLEL_QUANTS`). */
const SEAT_SESSIONS: Readonly<Record<string, Readonly<Record<string, unknown>>>> = {
  [QUANT]: {},
  "i4-fast": { numerics: { level: "reorder" } },
};
/** The table the drafter borrows (its name is the lender's initializer name — docs/ir-v2.md). */
const SHARED_WEIGHT = "model.lm_head.weight";
const CAPACITY_SYMBOL = "C";
const VOCAB = 262144;

/**
 * Per model: the target's hidden width, whether it has per-layer embeddings, its product series
 * (E2B / E4B their QAT series, 12B its one line — the goldens' folder in the test-asset root) and
 * the slots its drafter borrows (the last sliding / full KV owner layers).
 */
const SHAPES: Record<
  Model,
  {
    readonly hidden: number;
    readonly ple: boolean;
    readonly product: string;
    readonly slots: Record<string, readonly (number | string)[]>;
  }
> = {
  e2b: {
    hidden: 1536,
    ple: true,
    product: "gemma4-e2b-qat-product",
    slots: {
      "l13.k": [1, 1, 520, 256],
      "l13.v": [1, 1, 520, 256],
      "l14.k": [1, 1, CAPACITY_SYMBOL, 512],
      "l14.v": [1, 1, CAPACITY_SYMBOL, 512],
    },
  },
  e4b: {
    hidden: 2560,
    ple: true,
    product: "gemma4-e4b-qat-product",
    slots: {
      "l22.k": [1, 2, 520, 256],
      "l22.v": [1, 2, 520, 256],
      "l23.k": [1, 2, CAPACITY_SYMBOL, 512],
      "l23.v": [1, 2, CAPACITY_SYMBOL, 512],
    },
  },
  "12b": {
    hidden: 3840,
    ple: false,
    product: "gemma4-12b-product",
    slots: {
      "l46.k": [1, 8, 1032, 256],
      "l46.v": [1, 8, 1032, 256],
      "l47.k": [1, 1, CAPACITY_SYMBOL, 512],
      "l47.v": [1, 1, CAPACITY_SYMBOL, 512],
    },
  },
  "26b": {
    hidden: 2816,
    ple: false,
    product: "gemma4-26b-product",
    slots: {
      "l28.k": [1, 8, 1032, 256],
      "l28.v": [1, 8, 1032, 256],
      "l29.k": [1, 2, CAPACITY_SYMBOL, 512],
      "l29.v": [1, 2, CAPACITY_SYMBOL, 512],
    },
  },
};

/** The gemma4 logits tolerance the margin gate is stated against (`e2e_gemma4_12b_test.ts`). */
const ATOL = 1e-2;
const GREEDY_PREFIX = "greedy.";
const SUFFIX = ".safetensors";
const REFERENCE_FILE = "reference.json";

/** The chat turn of ③ (an English question whose greedy answer runs past a few tokens). */
const CHAT: readonly ChatMessage[] = [
  { role: "user", content: "Explain in about five sentences why the sky is blue." },
];
const CHAT_TOKENS = 64;

const isFile = (url: URL): boolean => {
  try {
    return statSync(url).isFile;
  } catch (cause) {
    if (isNotFound(cause)) return false;
    throw cause;
  }
};

/** The goldens of `files` that are absent, as paths under the test-asset root. */
const missingGoldens = (files: readonly URL[]): string[] =>
  files
    .filter((file) => !isFile(file))
    .map((file) => file.href.slice(TEST_ASSETS_ROOT.href.length));

/**
 * ADR 0139's fetched rule for the goldens a case reads: absent with a complete fetch of the pin ⇒
 * the case runs and {@link assertGoldensPresent} FAILs naming them; absent without one ⇒ the case
 * SKIPs, and `title` says why.
 */
const goldensGate = (files: readonly URL[]): { readonly skip: boolean; readonly title: string } => {
  const missing = missingGoldens(files);
  const skip = missing.length > 0 && !testAssetsFetched();
  const title = skip
    ? ` (SKIP: ${missing.join(" / ")} absent and outputs/test-assets/ is not a complete fetch of ` +
      `the pin — ${FETCH_COMMAND})`
    : "";
  return { skip, title };
};

/** FAILs naming each absent golden of `files` (the dataset at the pin lacks it). */
const assertGoldensPresent = (files: readonly URL[]): void => {
  const missing = missingGoldens(files);
  assert(
    missing.length === 0,
    `${missing.join(" / ")} absent although outputs/test-assets/ holds a complete fetch of ` +
      `${TEST_ASSETS.repo}@${TEST_ASSETS.revision} — the test-asset dataset at the pin lacks it`,
  );
};

const PRESENT: Record<Model, boolean> = {
  e2b: mirrorHasModel(MIRROR, "e2b"),
  e4b: mirrorHasModel(MIRROR, "e4b"),
  "12b": mirrorHasModel(MIRROR, "12b"),
  "26b": mirrorHasModel(MIRROR, "26b"),
};
if (MODELS.some((model) => !PRESENT[model])) {
  console.warn(
    `[karume] ${MIRROR.pathname} lacks ${MODELS.filter((model) => !PRESENT[model]).join(" / ")}` +
      ` (or is not karume/6), so those gemma4-qat mirror cases SKIP. Assemble: ${ASSEMBLE}`,
  );
}

const manifest: Manifest | undefined = MODELS.some((model) => PRESENT[model])
  ? parseManifest(readTextFileSync(new URL(MANIFEST_FILENAME, MIRROR)))
  : undefined;

const entryOf = (model: Model) => {
  assert(manifest !== undefined, "the mirror's manifest is not read");
  return manifest.models[model];
};

const configOf = (model: Model): PipelineConfig =>
  parsePipelineConfig(entryOf(model).pipelineConfig);

/** The options of a load: the whole PLE resident for a PLE model (none for 12B — it refuses). */
const loadOptions = async (model: Model) =>
  SHAPES[model].ple
    ? {
        model,
        maxResidentPleBytes: allResidentBytes((await openGemma4Ple(MIRROR, { model })).index),
      }
    : { model };

// ---------------------------------------------------------------------------
// ① ② the manifest entry and the drafter container (no GPU)
// ---------------------------------------------------------------------------

for (const model of MODELS) {
  test.skipIf(!PRESENT[model])(
    `gemma4-qat ${model}: the manifest ships model and drafter as i4 under its seats (no GPU)`,
    () => {
      const entry = entryOf(model);
      // 12B also ships the image embedder, one bf16 container every quant maps (ADR 0144).
      const vision: Record<string, string> = model === "12b" ? { [VISION]: VISION_STORAGE } : {};
      assertEquals(
        Object.keys(entry.weights).sort(),
        [DRAFTER, MODEL, ...Object.keys(vision)],
        "weights roles",
      );
      for (const role of [MODEL, DRAFTER]) {
        assertEquals(Object.keys(entry.weights[role]), [QUANT], `${role}: one storage`);
      }
      assertEquals(Object.keys(entry.quants), [...SEATS[model]], "quants");
      assertEquals(entry.defaultQuant, QUANT, "default quant");
      const quant = entry.quants[QUANT];
      assertEquals(
        quant.weights,
        { [MODEL]: QUANT, [DRAFTER]: QUANT, ...vision },
        "the quant's weights",
      );
      assertEquals(quant.session ?? {}, {}, "the reference summation order (session {})");
      for (const name of SEATS[model]) {
        assertEquals(
          entry.quants[name].weights,
          { [MODEL]: QUANT, [DRAFTER]: QUANT, ...vision },
          `${name}: the same containers`,
        );
        assertEquals(entry.quants[name].session ?? {}, SEAT_SESSIONS[name], `${name}: session`);
      }
      const config = configOf(model);
      if (model === "12b") {
        assertEquals(config.chatDialect, "gemma4-unified", "12B's chat dialect");
        assertEquals(config.suppressTokens, [258882, 258883], "12B's suppressed ids");
      } else if (model === "26b") {
        // 12B's chat template (ADR 0145 decision 5); 26B's generation defaults suppress no id.
        assertEquals(config.chatDialect, "gemma4-unified", "26B's chat dialect");
        assertEquals(config.suppressTokens, undefined, "26B's suppressed ids");
      } else {
        assertEquals(config.chatDialect, undefined, `${model}: chat dialect`);
        assertEquals(config.suppressTokens, undefined, `${model}: suppressed ids`);
      }
    },
  );

  test.skipIf(!PRESENT[model])(
    `gemma4-qat ${model}: the drafter pairs with its target — slots, shared table, hidden width (no GPU)`,
    async () => {
      const target = (await openMirrorComponent(MIRROR, MODEL, { model })).graph;
      const drafter = (await openMirrorComponent(MIRROR, DRAFTER, { model })).graph;
      const config = configOf(model);
      assertEquals(
        drafter.inputs.map((input) => input.name),
        ["token", "hidden", ...gemma4RopeInputNames()],
        "drafter inputs (order included)",
      );
      assertEquals(drafter.symbols, [CAPACITY_SYMBOL], "the one symbol, inherited from the lender");
      const slots = SHAPES[model].slots;
      assertEquals(Object.keys(drafter.states).sort(), Object.keys(slots).sort(), "borrowed slots");
      for (const [name, shape] of Object.entries(slots)) {
        assert(drafter.states[name].external === true, `${name}: not external`);
        assertEquals(drafter.states[name].shape, shape, `${name}: the drafter's shape`);
        assertEquals(target.states[name].shape, shape, `${name}: the target's shape`);
      }
      const admitted = admitGemma4Drafter("test", drafter, {
        graph: target,
        rope: config.rope,
        hiddenSize: SHAPES[model].hidden,
        capacitySymbol: CAPACITY_SYMBOL,
      });
      assertEquals(admitted.sharedWeights, { [SHARED_WEIGHT]: SHARED_WEIGHT }, "shared weights");
      assertEquals(admitted.outputs.length, GEMMA4_DRAFT_STEPS, "draft exits");
      assertEquals(drafter.initializers[SHARED_WEIGHT].storage, undefined, "no bytes borrowed");
    },
  );
}

// ---------------------------------------------------------------------------
// ③ speculation through the mirror (real GPU)
// ---------------------------------------------------------------------------

/**
 * ③'s check on one opened pipeline: a greedy chat turn with `speculative: "always"` gives the same
 * text, stop and token count as the plain turn, with at least one draft accepted.
 */
const assertSpeculativeTurn = async (opened: Pipeline, label: string): Promise<void> => {
  const turn = async (speculative: "always" | false) => {
    const started = performance.now();
    const stream = opened.chat(CHAT, {
      maxNewTokens: CHAT_TOKENS,
      sampler: { temperature: 0 },
      speculative,
    });
    const text = await stream.text();
    return { text, stop: await stream.done, ms: performance.now() - started };
  };
  const speculative = await turn("always");
  const plain = await turn(false);
  assertEquals(speculative.text, plain.text, "the text");
  assertEquals(speculative.stop.reason, plain.stop.reason, "the stop reason");
  assertEquals(speculative.stop.tokens, plain.stop.tokens, "the token count");
  assertEquals(plain.stop.speculation, undefined, "a plain turn carries no speculation");
  const speculation = speculative.stop.speculation;
  assert(speculation !== undefined, "the speculative turn did not speculate");
  assert(speculation.cycles > 0, "no verify run");
  assert(
    speculation.accepted > 0,
    `no draft accepted (${speculation.cycles} cycles, ${speculation.drafted} drafted)`,
  );
  console.log(
    `[e2e] gemma4-qat ${label} chat: ${speculative.stop.tokens} tokens /` +
      ` ${speculation.cycles} cycles / accepted ${speculation.accepted}/${speculation.drafted}` +
      ` / ${(speculation.delivered / speculation.cycles).toFixed(3)} tokens per cycle /` +
      ` speculative ${speculative.ms.toFixed(0)} ms vs plain ${plain.ms.toFixed(0)} ms`,
  );
};

for (const model of RESIDENT_MODELS) {
  describe.skipIf(!PRESENT[model] || !GPU_AVAILABLE)(
    `gemma4-qat ${model}: a speculative greedy chat turn equals the plain one (real GPU)`,
    () => {
      let pipeline: Pipeline | undefined;
      beforeAll(async () => {
        const started = performance.now();
        pipeline = await Pipeline.fromPretrained(mirrorDirectory(MIRROR), {
          ...(await loadOptions(model)),
          speculative: { k: GEMMA4_DRAFT_STEPS },
        });
        console.log(
          `[e2e] gemma4-qat ${model}: speculative load ${(performance.now() - started).toFixed(0)} ms`,
        );
      });
      afterAll(async () => {
        await pipeline?.dispose();
      });

      it("③ the same text, stop and token count, with drafts accepted", async () => {
        assert(pipeline !== undefined, "the pipeline was not built in beforeAll");
        await assertSpeculativeTurn(pipeline, model);
      });
    },
  );

  // The parallel and fused seat: one load, the seat named (the default is `i4`).
  for (const quant of SEATS[model].filter((name) => name !== QUANT)) {
    describe.skipIf(!PRESENT[model] || !GPU_AVAILABLE)(
      `gemma4-qat ${model} ${quant}: a speculative greedy chat turn equals the plain one (real GPU)`,
      () => {
        let pipeline: Pipeline | undefined;
        beforeAll(async () => {
          pipeline = await Pipeline.fromPretrained(mirrorDirectory(MIRROR), {
            ...(await loadOptions(model)),
            quant,
            speculative: { k: GEMMA4_DRAFT_STEPS },
          });
        });
        afterAll(async () => {
          await pipeline?.dispose();
        });

        it(`③ ${quant}: the same text, stop and token count, with drafts accepted`, async () => {
          assert(pipeline !== undefined, "the pipeline was not built in beforeAll");
          await assertSpeculativeTurn(pipeline, `${model} ${quant}`);
        });
      },
    );
  }
}

// ---------------------------------------------------------------------------
// ④ greedy parity through the mirror (real GPU, implementation-time)
// ---------------------------------------------------------------------------

type ObjectRecord = Record<string, unknown>;

const objectAt = (value: unknown, where: string): ObjectRecord => {
  assert(
    typeof value === "object" && value !== null && !Array.isArray(value),
    `${REFERENCE_FILE}: ${where} is not an object`,
  );
  return value as ObjectRecord;
};

const bufferOf = (bytes: Uint8Array<ArrayBuffer>): ArrayBuffer =>
  bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
    ? bytes.buffer
    : bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);

const i32Of = (file: SafetensorsFile, name: string): Int32Array<ArrayBuffer> => {
  const view = file.tensors.get(name);
  assert(view !== undefined && view.dtype === "I32", `golden '${name}' is not I32`);
  return new Int32Array(file.buffer, view.byteOffset, view.byteLength / 4);
};

const sha256Hex = async (bytes: Uint8Array<ArrayBuffer>): Promise<string> =>
  [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))]
    .map((byte) => byte.toString(16).padStart(2, "0"))
    .join("");

/** The greedy goldens the product series' record binds (sorted case names). */
const boundCases = (root: URL): string[] =>
  Object.keys(
    objectAt(
      objectAt(
        objectAt(JSON.parse(readTextFileSync(new URL(REFERENCE_FILE, root))), "root").reference,
        "reference",
      ).goldens,
      "reference.goldens",
    ),
  )
    .map((file) => file.slice(GREEDY_PREFIX.length, -SUFFIX.length))
    .sort();

/** One greedy golden, checked against the digest its record binds. */
const readGreedy = async (
  root: URL,
  name: string,
): Promise<{ prompt: number[]; expected: number[]; margin: number[] }> => {
  const file = `${GREEDY_PREFIX}${name}${SUFFIX}`;
  const bytes = await readFile(new URL(file, root));
  const record = objectAt(JSON.parse(readTextFileSync(new URL(REFERENCE_FILE, root))), "root");
  const digest = objectAt(
    objectAt(objectAt(record.reference, "reference").goldens, "reference.goldens")[file],
    file,
  );
  assertEquals(await sha256Hex(bytes), digest.sha256, `${file}: the sha256 its record binds`);
  const golden = parseSafetensors(bufferOf(bytes));
  const margin = golden.tensors.get("margin");
  assert(margin !== undefined && margin.dtype === "F32", `${name}: 'margin' is not F32`);
  return {
    prompt: [...i32Of(golden, "prompt")],
    expected: [...i32Of(golden, "expected")],
    margin: [...new Float32Array(golden.buffer, margin.byteOffset, margin.byteLength / 4)],
  };
};

/**
 * The greedy chain of `steps` tokens from `prompt`, stop tokens included (the chain of
 * `e2e_gemma4_qat_product_test.ts`): a stop token ends a turn and stays the pending frontier, so
 * the next `generate` with an empty prompt continues one uninterrupted greedy run.
 */
const greedyChain = async (
  sequence: GenerationSequence,
  prompt: readonly number[],
  steps: number,
): Promise<number[]> => {
  const ids: number[] = [];
  let next: readonly number[] = prompt;
  while (ids.length < steps) {
    const stream = sequence.generate({ prompt: [...next], maxNewTokens: steps - ids.length });
    for await (const event of stream) {
      if (event.kind === "token") ids.push(event.id);
    }
    const stop = await stream.done;
    if (stop.reason === "max-tokens") break;
    assert(stop.reason === "eos", `unexpected stop '${stop.reason}' after ${ids.length} tokens`);
    ids.push(stop.token);
    next = [];
  }
  return ids;
};

for (const model of RESIDENT_MODELS) {
  const root = goldenDir(SHAPES[model].product);
  const record = new URL(REFERENCE_FILE, root);
  const cases = isFile(record) ? boundCases(root) : [];
  const files = [record, ...cases.map((name) => new URL(`${GREEDY_PREFIX}${name}${SUFFIX}`, root))];
  const gate = goldensGate(files);
  test.skipIf(!PRESENT[model] || gate.skip)(
    `gemma4-qat ${model}: the greedy goldens are in the test-asset root${gate.title}`,
    () => {
      assertGoldensPresent(files);
      assert(cases.length > 0, `${record.pathname}: the record binds no greedy golden`);
    },
  );
  describe.skipIf(!PRESENT[model] || gate.skip || cases.length === 0 || !GPU_AVAILABLE)(
    `gemma4-qat ${model}: greedy parity through the mirror, plain and speculative (real GPU)${gate.title}`,
    () => {
      let pipeline: Pipeline | undefined;
      beforeAll(async () => {
        pipeline = await Pipeline.fromPretrained(mirrorDirectory(MIRROR), {
          ...(await loadOptions(model)),
          speculative: { k: GEMMA4_DRAFT_STEPS },
        });
      });
      afterAll(async () => {
        await pipeline?.dispose();
      });

      for (const name of cases) {
        it(`④ ${name}: the greedy chain equals the golden, with and without speculation`, async () => {
          assert(pipeline !== undefined, "the pipeline was not built in beforeAll");
          const { prompt, expected, margin } = await readGreedy(root, name);
          const minMargin = Math.min(...margin);
          assert(
            minMargin > 2 * ATOL,
            `${name}: the golden's smallest margin ${minMargin} is comparable to atol (not a valid gate)`,
          );
          for (const speculative of [false, "always"] as const) {
            const sequence = await pipeline.sequence({ speculative });
            try {
              const started = performance.now();
              const ids = await greedyChain(sequence, prompt, expected.length);
              assertEquals(ids, expected, `${name} (speculative ${speculative}): greedy tokens`);
              console.log(
                `[e2e] gemma4-qat ${model} ${name} (speculative ${speculative}):` +
                  ` T=${prompt.length} + K=${expected.length} / min margin` +
                  ` ${minMargin.toExponential(3)} / ${(performance.now() - started).toFixed(0)} ms`,
              );
            } finally {
              await sequence.dispose();
            }
          }
        });
      }
    },
  );
}

// ---------------------------------------------------------------------------
// ⑤ draft parity (real GPU, implementation-time)
// ---------------------------------------------------------------------------

test("gemma4-qat ⑤ held models: every held model is one of ⑤, and every inner key has the environment-key format", () => {
  // A misspelled model or environment key silently disables the row (ADR 0106 addendum decision 8).
  const malformed = Object.entries(DRAFT_PARITY_HOLDS).flatMap(([model, byEnvironment]) => [
    ...(DRAFT_PARITY_MODELS.some((name) => name === model) ? [] : [`${model} is not a model of ⑤`]),
    ...Object.keys(byEnvironment)
      .filter((key) => !/^(node|deno|chrome)-[a-z0-9]+(-[a-z0-9]+)*$/.test(key))
      .map((key) => `${model} / ${key}`),
  ]);
  assertEquals(malformed, [], "malformed held rows");
});

for (const model of DRAFT_PARITY_MODELS) {
  const files = DRAFTER_CASES.map(
    (name) => new URL(drafterGoldenPath(model, name), TEST_ASSETS_ROOT),
  );
  const gate = goldensGate(files);
  const held = draftParityHeldReason(model);
  const heldTitle = held === undefined ? "" : ` (SKIP: held on ${ENVIRONMENT.key} — ${held})`;
  test.skipIf(!UPSTREAM_PARITY || !PRESENT[model] || gate.skip)(
    `gemma4-qat ${model}: the drafter goldens are in the test-asset root${gate.title}${UPSTREAM_PARITY_OPT_IN}`,
    () => assertGoldensPresent(files),
  );
  describe.skipIf(
    !UPSTREAM_PARITY || !PRESENT[model] || gate.skip || !GPU_AVAILABLE || held !== undefined,
  )(
    `gemma4-qat ${model}: drafts match the torch drafter in ≥ 99%, or a measured rate where the target routes experts (real GPU)${gate.title}${heldTitle}${UPSTREAM_PARITY_OPT_IN}`,
    () => {
      const shape = SHAPES[model];
      let pair: DraftPair | undefined;
      let destroy: (() => void) | undefined;
      const counts: DraftCaseCounts[] = [];

      // The pair, the loop and the judgement are `@karume/gemma4-drafter-check`'s, which the
      // workbench's `gemma4-draft-parity` entry runs too.
      beforeAll(async () => {
        const targetOpened = await openMirrorComponent(MIRROR, MODEL, { model });
        const drafterOpened = await openMirrorComponent(MIRROR, DRAFTER, { model });
        const gpu = await acquireGpu();
        destroy = () => gpu.destroy();
        pair = await openDraftPair({
          gpu,
          target: {
            graph: targetOpened.graph,
            createContainerSession: targetOpened.createSession,
            container: targetOpened.opened,
          },
          drafter: {
            graph: drafterOpened.graph,
            createContainerSession: drafterOpened.createSession,
          },
          config: configOf(model),
          // The line's one seat runs the reference summation order (session {}).
          session: {},
          where: "test",
        });
        // The pair reads these from the graphs; the model's known shape pins them.
        assertEquals(pair.hiddenSize, shape.hidden, "the hidden width the drafter takes");
        assertEquals(pair.capacitySymbol, CAPACITY_SYMBOL, "the capacity symbol");
        // The floor's reach rests on this fact: pinned per model, so a graph that gains or loses its
        // routed experts cannot move a model in or out of the judged rate unseen.
        assertEquals(pair.routedExperts, model === "26b", "whether the target routes experts");
        assertEquals(pair.ple !== undefined, shape.ple, "per-layer inputs");
        if (shape.ple)
          assertEquals(pair.vocabSize, VOCAB, "the vocabulary the PLE is checked against");
      });

      afterAll(async () => {
        try {
          // The drafter Session first (the target refuses while its table is lent out), then the
          // target and the PLE's resident blocks.
          await pair?.dispose();
        } finally {
          destroy?.();
        }
      });

      for (const name of DRAFTER_CASES) {
        it(`⑤ ${name}: 200 cycles × 3 steps against the golden`, async () => {
          assert(pair !== undefined, "the pair is not open");
          const golden = parseDrafterGolden(
            await readFile(new URL(drafterGoldenPath(model, name), TEST_ASSETS_ROOT)),
            name,
          );
          const result = await runDraftCase(pair, golden);
          // A stuck drafter exit emits a handful of ids and could still match a degenerate
          // continuation: 32 distinct drafts, or the torch drafter's own count where its golden
          // repeats itself (12B's short-en).
          assert(
            distinctHolds(result),
            `${name}: only ${result.distinct} distinct draft tokens (floor ${result.distinctFloor})`,
          );
          counts.push(result);
          console.log(
            `[e2e] gemma4-qat ${model} drafter ${name}: T=${result.promptLength} /` +
              ` match ${result.total}/${result.drafts} (per step ${result.perStep
                .map((hit) => `${((hit / result.cycles) * 100).toFixed(1)}%`)
                .join(" / ")}) / ${result.milliseconds.toFixed(0)} ms`,
          );
        });
      }

      it("⑤ the three cases together reach the floor, unless the target routes experts", () => {
        assert(pair !== undefined, "the pair is not open");
        assertEquals(counts.length, DRAFTER_CASES.length, "cases matched");
        // A target that routes experts has its rate measured, not judged (the judgement's comment
        // says why); its distinct floors are asserted per case above.
        const { matched, drafts, rate, rateHolds, rateJudged } = judgeDraftParity(counts, pair);
        console.log(
          `[e2e] gemma4-qat ${model} drafter total: ${matched}/${drafts} =` +
            ` ${(rate * 100).toFixed(2)}%` +
            (rateJudged
              ? ""
              : ` (a measurement, not held to the ${MATCH_FLOOR * 100}% floor: the target routes experts)`),
        );
        assert(
          rateHolds || !rateJudged,
          `${model}: draft match ${(rate * 100).toFixed(2)}% under the ${MATCH_FLOOR * 100}% floor` +
            ` (per case ${counts
              .map((entry, index) => `${DRAFTER_CASES[index]} ${entry.perStep.join(",")}`)
              .join(" / ")})`,
        );
      });
    },
  );
}
