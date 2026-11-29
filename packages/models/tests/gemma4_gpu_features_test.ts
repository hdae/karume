// Checks of the wiring of the **GPU features a gemma quant declares** (`gpuFeatures` — ADR 0038 §3) and of the
// device switches on a shared GPU (no GPU needed).
//
// A declared feature is a request, not a requirement (the numerics decision's device switches): on a shared GPU
// without shader-f16, the admission closure of `fromPretrained` tells the switch of the composed settings once per
// device, through the runtime's own function (`applyDeviceSwitches`), **before any weight part is fetched**, and the
// load goes on. A quant that declares the feature with nothing needing it loads on the same GPU, telling nothing.
// (The specification changed: the admission used to refuse a shared GPU without a declared feature.)
//
// The distribution is a **declaration-only container** on a mock HF (`helpers/container-loading-fixture.ts`), the
// minimal shape that passes `admitGemma4`'s structural checks (the widths of the 4 RoPE-derived inputs, 2 outputs,
// 1 capacity symbol).
// It has neither a per_layer_inputs input nor PLE assets, so admission takes it as a PLE-free model
// (gemma-4-12B-it's form), and the manifest declares no tokenizer asset: a load that passes admission fails at the
// tokenizer stage, after the weight fetch.
//
// The same distribution (with a mobile QAT model beside it) carries the entry-level checks that
// both lines' entry points read the caller's `session` once.
//
// NOTE: the shared GPU is a real `GpuContext` from `runtime/tests/helpers/fake-gpu.ts` (its feature set is read
// from the device's `features` — an empty set = no shader-f16). For the same reason as the NOTE in
// container_loading_test.ts, only this file borrows a runtime test tool.

import { assert, assertEquals, assertRejects, assertStringIncludes } from "@std/assert";
import { describe, it } from "vite-plus/test";
import { deviceFacts, deviceSwitches } from "@karume/runtime";
import { fakeDevice, fakeGpuContext } from "../../runtime/tests/helpers/fake-gpu.ts";
import type { ModelInput } from "../../runtime/tests/helpers/container-write.ts";
import { Pipeline, type PipelineOptions } from "../gemma.ts";
import { Pipeline as MobilePipeline } from "../gemma4-qat-mobile.ts";
import { ModelInputError } from "../src/errors.ts";
import { capturedWarnings } from "./helpers/captured-warnings.ts";
import { parseIrDeclarationValue } from "./helpers/container-fixture.ts";
import {
  HUB_URL,
  type HubOptions,
  REPO,
  serveContainer,
  serveRepo,
  SHA,
} from "./helpers/container-loading-fixture.ts";
import { onceReadSession } from "./helpers/once-read-session.ts";

/** gemma's weights component name (`MODEL` in `src/gemma/pipeline.ts`) = the graph name inside the container. */
const MODEL = "model";

/** The RoPE width per layer type (the same as `ROPE` in `gemma4_config_test.ts` — the real distribution's sliding 256 / full 512). */
const ROPE = {
  sliding_attention: { theta: 10000, headDim: 256, rotaryDim: 256 },
  full_attention: { theta: 1000000, headDim: 512, rotaryDim: 128 },
} as const;

/** The minimal declaration that passes `parsePipelineConfig` (`MINIMAL` in `gemma4_config_test.ts`). */
const PIPELINE_CONFIG = {
  chunkLength: 32,
  maxChunkLength: 128,
  maxPosition: 1024,
  capacity: 640,
  rope: ROPE,
} as const;

/**
 * The minimal declaration that passes `admitGemma4`'s structural checks (never runs).
 *
 * MUST: write it in a shape that **passes** the structural checks — failing here would not exercise the feature
 * check that sits after them. Three things are checked: `[1, M, headDim]` for the 4 RoPE-derived inputs, 2 outputs
 * (logits `[1,R,V]` / hidden `[1,R,H]`), and exactly 1 symbol not determined by the inputs (the capacity `C`).
 *
 * With `linear`, `logits` comes from one float linear (`w` `[8, 256]`, `b` `[8]` — in a weight part): f16
 * compute has a place on it, and a load has a weight part to fetch.
 */
const gemmaComponent = (linear = false): ModelInput => {
  const rope = (name: string, width: number) => ({
    name,
    dtype: "f32",
    shape: [1, "M", width],
  });
  return {
    graphs: {
      [MODEL]: parseIrDeclarationValue({
        format: "karume-ir",
        version: 2,
        requires: { ops: [...(linear ? ["linear"] : []), "mul", "state_append"] },
        symbols: ["C", "M"],
        inputs: [
          rope("rope_sliding_attention_cos", 256),
          rope("rope_sliding_attention_sin", 256),
          rope("rope_full_attention_cos", 512),
          rope("rope_full_attention_sin", 512),
        ],
        outputs: ["logits", "hidden"],
        initializers: linear ? { w: {}, b: {} } : {},
        values: {
          ...(linear
            ? { w: { dtype: "f32", shape: [8, 256] }, b: { dtype: "f32", shape: [8] } }
            : {}),
          logits: { dtype: "f32", shape: [1, "M", 8] },
          hidden: { dtype: "f32", shape: [1, "M", 4] },
        },
        // The capacity symbol `C` appears only in the states (a symbol not determined by the input shapes = the
        // capacity — admission's check).
        states: { kv: { dtype: "f32", shape: [1, "C", 4] } },
        nodes: [
          linear
            ? {
                op: "linear",
                ins: ["rope_sliding_attention_cos", "w", "b"],
                outs: ["logits"],
                attrs: {},
              }
            : {
                op: "mul",
                ins: ["rope_sliding_attention_cos", "rope_sliding_attention_sin"],
                outs: ["logits"],
                attrs: {},
              },
          {
            op: "mul",
            ins: ["rope_full_attention_cos", "rope_full_attention_sin"],
            outs: ["hidden"],
            attrs: {},
          },
          // A declared slot must be referenced (the IR's referential completeness).
          {
            op: "state_append",
            ins: ["rope_sliding_attention_cos"],
            outs: [],
            attrs: {},
            states: { slot: "kv" },
          },
        ],
      }),
    },
    consts: [],
    weights: linear
      ? [
          {
            graph: MODEL,
            initializer: "w",
            bytes: new Uint8Array(new Float32Array(8 * 256).fill(0.5).buffer),
            encoding: { codec: "f32" },
          },
          {
            graph: MODEL,
            initializer: "b",
            bytes: new Uint8Array(new Float32Array(8).buffer),
            encoding: { codec: "f32" },
          },
        ]
      : [],
    assets: [],
    provenance: { license: "test" },
  };
};

/**
 * Puts a distribution on a mock HF — each model of `pipelines` (its name → the pipeline it
 * declares; the fixture's default model is `test`) on the same container, only the `quant` field
 * swapped — and returns the fetch options that reach it.
 */
const serveGemma = async (
  quant: Record<string, unknown>,
  pipelines: Readonly<Record<string, "gemma4/1" | "gemma4-qat/1">> = { test: "gemma4/1" },
): Promise<HubOptions> => {
  const served = await serveContainer(`${MODEL}/model.f32`, gemmaComponent());
  const rig = await serveRepo(
    Object.fromEntries(
      Object.entries(pipelines).map(([model, pipeline]) => [
        model,
        {
          pipeline,
          weights: { [MODEL]: { f32: served.entry } },
          assets: {},
          quants: { f32: { weights: { [MODEL]: "f32" }, session: {}, ...quant } },
          defaultQuant: "f32",
          pipelineConfig: PIPELINE_CONFIG,
        },
      ]),
    ),
    new Map(served.files),
    { [MODEL]: served.parts },
  );
  return rig.hubOptions;
};

/** The ref of the distribution {@link serveGemma} serves. */
const SERVED = { repo: REPO, revision: SHA, hubUrl: HUB_URL };

/** Puts a gemma4 distribution (one container) on a mock HF and swaps only the `quant` field. */
const loadWithQuant = async (quant: Record<string, unknown>): Promise<Pipeline> => {
  const hub = await serveGemma(quant);
  return await Pipeline.fromPretrained(SERVED, {
    ...hub,
    // A shared GPU without shader-f16 (the device's features are an empty set).
    gpu: fakeGpuContext(fakeDevice()),
  });
};

/** `gemmaComponent(true)` on a mock HF with `quant` swapped in, and the weight parts a load fetched so far. */
const serveLinear = async (quant: Record<string, unknown>) => {
  // A row of `w` is 1 KiB, twice the fixture writer's default block.
  const served = await serveContainer(`${MODEL}/model.f32`, gemmaComponent(true), {
    blockBytes: 1024,
  });
  const rig = await serveRepo(
    {
      test: {
        pipeline: "gemma4/1",
        weights: { [MODEL]: { f32: served.entry } },
        assets: {},
        quants: { f32: { weights: { [MODEL]: "f32" }, session: {}, ...quant } },
        defaultQuant: "f32",
        pipelineConfig: PIPELINE_CONFIG,
      },
    },
    new Map(served.files),
    { [MODEL]: served.parts },
  );
  const weightParts = served.parts.slice(1).map((part) => part.path);
  return {
    hub: rig.hubOptions,
    weightParts,
    fetchedWeightParts: (): string[] => rig.mock.paths.filter((path) => weightParts.includes(path)),
  };
};

describe("gemma.Pipeline.fromPretrained gpuFeatures (shared GPU)", () => {
  /**
   * The composed settings compute in f16 and the shared GPU lacks shader-f16: the switch is told once — the
   * runtime's text, which says how to re-acquire — before a single weight part is fetched, and the load goes on
   * (it fetches the weight part and fails at the tokenizer stage). Faults: keep the refusal — the load rejects at
   * admission with no weight part fetched; tell the switch after the fetch — the warning sees a weight part.
   */
  it("f16 compute on a shared GPU without shader-f16 is told once at admission, before any weight part, and the load goes on", async () => {
    const served = await serveLinear({
      session: { linearCompute: "f16" },
      gpuFeatures: { shaderF16: true },
    });
    assert(served.weightParts.length > 0, "the fixture has no weight part (the case is vacuous)");
    const gpu = fakeGpuContext(fakeDevice());
    const warnings = await capturedWarnings(
      () =>
        assertRejects(
          () => Pipeline.fromPretrained(SERVED, { ...served.hub, gpu }),
          Error,
          "asset 'tokenizer' is missing",
        ),
      served.fetchedWeightParts,
    );
    assertEquals(
      warnings.map(({ message }) => message),
      deviceSwitches({ linearCompute: "f16" }, deviceFacts(gpu)).switches.map(
        ({ message }) => message,
      ),
    );
    assertEquals(warnings.length, 1);
    assertStringIncludes(warnings[0].message, "acquireGpu({ shaderF16: true })");
    assertEquals(warnings[0].observed, [], "a weight part was fetched before the switch was told");
    assert(served.fetchedWeightParts().length > 0, "the load did not go on to the weight parts");
  });

  it("a quant that declares shader-f16 with nothing needing it loads on the shared GPU without it, telling nothing", async () => {
    const warnings = await capturedWarnings(() =>
      assertRejects(
        () => loadWithQuant({ gpuFeatures: { shaderF16: true } }),
        Error,
        "asset 'tokenizer' is missing",
      ),
    );
    assertEquals(warnings, []);
  });

  it("a quant without the declaration passes this gate on the same shared GPU and reaches the tokenizer stage (control)", async () => {
    const error = await assertRejects(() => loadWithQuant({}), Error);
    // An always-failing gate would fail with the same message. Past feature → limits → admission
    // (a PLE-free model) the next failure is the missing tokenizer asset — the positive case above
    // would reach it too if the gate were absent.
    assertEquals(error.message.includes("shader-f16"), false, error.message);
    assertStringIncludes(error.message, "asset 'tokenizer' is missing");
  });
});

/**
 * The caller's `session` is read once, at the entry, into the copy every later step reads: given a
 * `session` getter and a `linearCompute` getter that answers `"f16"` on its first read only, the
 * judgement of the settings on the graph receives `"f16"` and refuses it (the fixture's graph has
 * no linear), and each getter runs once. Later answers leave `linearCompute` unset, so a step that
 * read the caller's object again would pass it and fail otherwise. Faults (each entry): hand the
 * caller's options on in place of the copy, or spread them before copying `session` — a getter runs
 * twice. `fromAssets` reads no distribution, so its first later step is the composition of the
 * settings, which refuses a `null` before the assets are read (they are `{}` here: reading them
 * would fail otherwise).
 */
describe("the gemma entry points read the caller's session once", () => {
  const noLinear = "\"f16\" has no effect: no op of 'model' takes it at any input shape";
  for (const [where, prepared] of [
    [
      "gemma.Pipeline.fromPretrained",
      async () => {
        const { options, reads } = onceReadSession(
          await serveGemma({}),
          "linearCompute",
          "f16",
          undefined,
        );
        return { load: () => Pipeline.fromPretrained(SERVED, options), reads };
      },
    ],
    [
      "gemma4QatMobile.Pipeline.fromPretrained",
      async () => {
        const { options, reads } = onceReadSession(
          {
            ...(await serveGemma({}, { test: "gemma4/1", e2b: "gemma4-qat/1" })),
            model: "e2b" as const,
          },
          "linearCompute",
          "f16",
          undefined,
        );
        return { load: () => MobilePipeline.fromPretrained(SERVED, options), reads };
      },
    ],
  ] as const) {
    it(`${where}: the judgement on the graph receives the first answer`, async () => {
      const { load, reads } = await prepared();
      await assertRejects(
        load,
        ModelInputError,
        `${where}: quant 'f32': linearCompute ${noLinear}`,
      );
      assertEquals(reads, { session: 1, setting: 1 });
    });
  }

  for (const [where, load] of [
    [
      "gemma.Pipeline.fromAssets",
      (options: Pick<PipelineOptions, "session">) => Pipeline.fromAssets({} as never, options),
    ],
    [
      "gemma4QatMobile.Pipeline.fromAssets",
      (options: Pick<PipelineOptions, "session">) =>
        MobilePipeline.fromAssets({} as never, options),
    ],
  ] as const) {
    it(`${where}: the composition receives the first answer`, async () => {
      const { options, reads } = onceReadSession({}, "linearCompute", null, undefined);
      await assertRejects(
        () => load(options),
        ModelInputError,
        `${where}: linearCompute is invalid`,
      );
      assertEquals(reads, { session: 1, setting: 1 });
    });
  }
});
