// The device switches (src/runtime/device-switches.ts): on a device that lacks a feature a
// requested value needs, the value runs on a defined path toward the reference, with one warning
// per device and switch. The derivation is pure, so its rows are pinned here on hand-built facts,
// without a GPU; the warning channel and Session construction (which applies the switches before
// GPU work) run on a real GpuContext over a fake device, the attention canary's verdict placed in
// its slot. That a switched Session runs the words and keys of the values it switched to is pinned
// on a real GPU (tests/gpu_f16_compute_test.ts, tests/gpu_attention_dp4a_canary_test.ts).

import { describe, it } from "vite-plus/test";
import {
  assert,
  assertEquals,
  assertNotStrictEquals,
  assertRejects,
  assertStrictEquals,
} from "@std/assert";
import type {
  AttentionI8a8Untrusted,
  AttentionI8a8Verdict,
} from "../src/gpu/attention-dp4a-canary.ts";
import { GpuContext, RUNTIME_INTERNAL, SHADER_F16_FEATURE } from "../src/gpu/device.ts";
import { DP4A_WGSL_FEATURE } from "../src/kernels/linear-i8a8.ts";
import {
  A8_EMULATION_WARNING_KEY,
  a8EmulationWarning,
} from "../src/runtime/a8-emulation-warning.ts";
import {
  applyDeviceSwitches,
  applySessionDeviceSwitches,
  type DeviceFacts,
  deviceFacts,
  deviceSwitches,
} from "../src/runtime/device-switches.ts";
import { createSessionFromContainer } from "../src/runtime/executor.ts";
import { ExecutionError } from "../src/runtime/plan.ts";
import { buildSessionState } from "../src/runtime/session-build.ts";
import { I8A8_DOT, type SessionOptions } from "../src/runtime/session-types.ts";
import { fakeDevice, fakeGpuContext, fakeRecipeGpuContext } from "./helpers/fake-gpu.ts";
import { linearStaticQuantizeModel } from "./helpers/linear-static-quantize-graph.ts";
import { mergeGraph } from "./helpers/merged-graph.ts";
import { type DeclarationJson, fill, GRAPH_NAME, memoryModel } from "./helpers/model-fixture.ts";

/** Replaces `console.warn`, runs `body` and always restores it (returns the emitted text as is). */
const captureWarnings = (body: () => void): string[] => {
  const original = console.warn;
  const warnings: string[] = [];
  console.warn = (...args: unknown[]) => {
    warnings.push(args.map((arg) => String(arg)).join(" "));
  };
  try {
    body();
  } finally {
    console.warn = original;
  }
  return warnings;
};

/** {@link captureWarnings} for an async body. */
const captureWarningsAsync = async (body: () => Promise<void>): Promise<string[]> => {
  const original = console.warn;
  const warnings: string[] = [];
  console.warn = (...args: unknown[]) => {
    warnings.push(args.map((arg) => String(arg)).join(" "));
  };
  try {
    await body();
  } finally {
    console.warn = original;
  }
  return warnings;
};

const facts = (features: readonly string[], wgsl: readonly string[]): DeviceFacts => ({
  features: [...features],
  wgslLanguageFeatures: [...wgsl],
  subgroupLanesLinear: false,
  limits: { maxComputeWorkgroupStorageSize: 32768 },
});

/** A device with dp4a and without shader-f16 (the default `acquireGpu()` on the development GPU). */
const WITHOUT_F16 = facts([], [DP4A_WGSL_FEATURE]);
const WITH_F16 = facts([SHADER_F16_FEATURE], [DP4A_WGSL_FEATURE]);
const WITHOUT_DP4A = facts([SHADER_F16_FEATURE], []);

describe("deviceSwitches: f16 compute without shader-f16", () => {
  it("runs linearCompute 'f16' as 'f32' and gives one switch that names it", () => {
    const { options, switches } = deviceSwitches({ linearCompute: "f16" }, WITHOUT_F16);
    assertEquals(options.linearCompute, "f32");
    assertEquals(
      switches.map((entry) => entry.key),
      ["f16-without-shader-f16"],
    );
    const message = switches[0]?.message ?? "";
    assert(message.startsWith("@karume/runtime: "), message);
    assert(message.includes(`'${SHADER_F16_FEATURE}'`), message);
    assert(message.includes('linearCompute: "f16"'), message);
    assert(!message.includes("attentionCompute"), message);
    assert(message.includes('runs as "f32"'), message);
    // What makes it go away
    assert(message.includes("acquireGpu({ shaderF16: true })"), message);
  });

  it("runs attentionCompute 'f16' as 'f32', and names both when both ask for f16", () => {
    const attention = deviceSwitches({ attentionCompute: "f16" }, WITHOUT_F16);
    assertEquals(attention.options.attentionCompute, "f32");
    assert(attention.switches[0]?.message.includes('attentionCompute: "f16"'));
    const both = deviceSwitches({ linearCompute: "f16", attentionCompute: "f16" }, WITHOUT_F16);
    assertEquals([both.options.linearCompute, both.options.attentionCompute], ["f32", "f32"]);
    assertEquals(both.switches.length, 1, "one switch, one warning, for one missing feature");
    assertEquals(both.switches[0]?.switched, ["linearCompute", "attentionCompute"]);
    assert(both.switches[0]?.message.includes('linearCompute / attentionCompute: "f16"'));
  });

  it("keeps every other field and leaves the requested object alone", () => {
    const requested: SessionOptions = {
      linearCompute: "f16",
      attentionCompute: "a8",
      attentionScoreStorage: "f16",
      numerics: { level: "reorder" },
      [I8A8_DOT]: "emu",
    };
    const { options } = deviceSwitches(requested, WITHOUT_F16);
    assertNotStrictEquals(options, requested);
    assertEquals(options, { ...requested, linearCompute: "f32" });
    assertEquals(requested.linearCompute, "f16", "the requested object is not written");
  });

  it("returns no key the caller did not pass", () => {
    for (const requested of [
      { linearCompute: "f16" },
      { attentionCompute: "f16" },
      { linearCompute: "f16", numerics: { level: "reorder" } },
    ] as const satisfies readonly SessionOptions[]) {
      const { options } = deviceSwitches(requested, WITHOUT_F16);
      assertEquals(Object.keys(options).toSorted(), Object.keys(requested).toSorted());
    }
  });

  it("switches nothing on a device that enables shader-f16", () => {
    const requested: SessionOptions = { linearCompute: "f16", attentionCompute: "f16" };
    const { options, switches } = deviceSwitches(requested, WITH_F16);
    assertStrictEquals(options, requested);
    assertEquals(switches, []);
  });

  it("switches nothing for f32, a8 or omitted compute on a device without shader-f16", () => {
    for (const requested of [
      {},
      { linearCompute: "f32", attentionCompute: "f32" },
      { linearCompute: "a8", attentionCompute: "a8" },
    ] as const satisfies readonly SessionOptions[]) {
      const { options, switches } = deviceSwitches(requested, WITHOUT_F16);
      assertStrictEquals(options, requested);
      assertEquals(switches, [], JSON.stringify(requested));
    }
  });
});

describe("deviceSwitches: a8 without dp4a", () => {
  it("keeps the options and gives the emulation warning, with its key and text", () => {
    const requested: SessionOptions = { linearCompute: "a8", attentionCompute: "a8" };
    const { options, switches } = deviceSwitches(requested, WITHOUT_DP4A);
    assertStrictEquals(options, requested, "the emulation is a kernel form, not an option value");
    const message = a8EmulationWarning(
      "a8",
      "f32",
      "a8",
      new Set(WITHOUT_DP4A.wgslLanguageFeatures),
    );
    assert(message !== undefined);
    assertEquals(switches, [{ key: A8_EMULATION_WARNING_KEY, switched: [], message }]);
  });

  it("names convCompute too, and is silent on a device with dp4a", () => {
    const conv = deviceSwitches({ convCompute: "a8" }, WITHOUT_DP4A);
    assert(conv.switches[0]?.message.includes('convCompute: "a8"'));
    assertEquals(deviceSwitches({ convCompute: "a8" }, WITH_F16).switches, []);
  });

  it("gives both switches, f16 first, when a device lacks both features", () => {
    const { options, switches } = deviceSwitches(
      { linearCompute: "f16", convCompute: "a8" },
      facts([], []),
    );
    assertEquals(options.linearCompute, "f32");
    assertEquals(
      switches.map((entry) => entry.key),
      ["f16-without-shader-f16", A8_EMULATION_WARNING_KEY],
    );
  });
});

describe("deviceFacts", () => {
  it("reads the enabled features (sorted), the WGSL language features, the lane mapping and the limit, as plain data", () => {
    const gpu = fakeGpuContext(fakeDevice({ features: ["subgroups", SHADER_F16_FEATURE] }));
    const read = deviceFacts(gpu);
    assertEquals(read, {
      features: [SHADER_F16_FEATURE, "subgroups"],
      wgslLanguageFeatures: [],
      subgroupLanesLinear: false,
      limits: { maxComputeWorkgroupStorageSize: gpu.limits.maxComputeWorkgroupStorageSize },
    });
    // Plain data: it goes through JSON unchanged (facts carried from another machine are the same).
    assertEquals(JSON.parse(JSON.stringify(read)), read);
  });
});

/** `y = linear(x, w, b)` with the weight a graph input (f32 storage), 4 rows. */
const LINEAR_GRAPH: DeclarationJson = {
  format: "karume-ir",
  version: 2,
  requires: { ops: ["linear"] },
  symbols: [],
  inputs: [
    { name: "x", dtype: "f32", shape: [4, 8] },
    { name: "w", dtype: "f32", shape: [8, 8] },
    { name: "b", dtype: "f32", shape: [8] },
  ],
  outputs: ["y"],
  initializers: {},
  values: { y: { dtype: "f32", shape: [4, 8] } },
  nodes: [{ op: "linear", ins: ["x", "w", "b"], outs: ["y"], attrs: {} }],
};

/** A fake device (no GPU work happens before the first run) with the given features. */
const fakeSessionGpu = (features: readonly string[]) =>
  fakeGpuContext(
    Object.assign(fakeDevice({ features }), { limits: { minStorageBufferOffsetAlignment: 256 } }),
  );

/** The state Session construction builds for `options` on `gpu` (a graph without weights). */
const stateOn = async (gpu: GpuContext, options: SessionOptions) => {
  async function* noShards(): AsyncGenerator<never> {}
  return await buildSessionState(gpu, mergeGraph(LINEAR_GRAPH), new Map(), noShards(), options);
};

describe("Session construction applies the switches", () => {
  it("runs the switched values and keeps the requested ones for the refusals", async () => {
    const state = await stateOn(fakeSessionGpu([]), {
      linearCompute: "f16",
      attentionCompute: "f16",
    });
    assertEquals([state.linearCompute, state.attentionCompute], ["f32", "f32"]);
    assertEquals(state.requestedSeats, {
      linearCompute: "f16",
      attentionCompute: "f16",
      attentionScoreStorage: "f32",
    });
  });

  it("derives the knobs from the switched values: an f16 request at reorder is the f32 Session at reorder", async () => {
    // At `reorder`, linear takes the parallel GEMV only under f32 compute. Derived from the request,
    // the switched Session would keep the sequential kernels, which a Session given f32 does not run.
    const gpu = fakeSessionGpu([]);
    const reorder = { numerics: { level: "reorder" } } as const;
    const switched = await stateOn(gpu, { ...reorder, linearCompute: "f16" });
    const explicit = await stateOn(gpu, { ...reorder, linearCompute: "f32" });
    assertEquals(explicit.linearGemvReduce, "parallel", "the premise: f32 at reorder is parallel");
    assertEquals(switched.linearGemvReduce, explicit.linearGemvReduce);
    assertEquals(switched.linearCompute, explicit.linearCompute);
  });

  it("keeps f16 on a device that enables shader-f16", async () => {
    const state = await stateOn(fakeSessionGpu([SHADER_F16_FEATURE]), { linearCompute: "f16" });
    assertEquals(state.linearCompute, "f16");
    assertEquals(state.requestedSeats.linearCompute, "f16");
  });

  it("tells the switch once across Sessions on one device", async () => {
    const gpu = fakeSessionGpu([]);
    const warnings = await captureWarningsAsync(async () => {
      await stateOn(gpu, { linearCompute: "f16" });
      await stateOn(gpu, { attentionCompute: "f16" });
    });
    assertEquals(warnings.length, 1, JSON.stringify(warnings));
    assert(warnings[0].includes('linearCompute: "f16"'), warnings[0]);
  });
});

/** An untrusted canary verdict, as `decideAttentionI8a8Dot` returns one (the fault-injected run is on a real GPU). */
const UNTRUSTED: AttentionI8a8Untrusted = {
  exact: false,
  branch: "untrusted",
  maxAbsError: 3.1e-3,
  maxBandRatio: 11.2,
  mismatch:
    "dp4a: attention_qk:v3:i8a8:… band ratio 11.2 / emu: attention_qk:v3:i8a8:… band ratio 11.2",
};

/**
 * A fake device with dp4a listed, whose attention canary slot already holds `verdict` (the device
 * of `base`, by default one without shader-f16).
 */
const gpuWithVerdict = async (
  verdict: AttentionI8a8Verdict,
  base: GpuContext = fakeSessionGpu([]),
): Promise<GpuContext> => {
  const gpu = new GpuContext(
    base.device,
    base.adapterInfo,
    base.limits,
    new Set([DP4A_WGSL_FEATURE]),
  );
  await gpu[RUNTIME_INTERNAL].attentionI8a8Dot(() => Promise.resolve(verdict));
  return gpu;
};

describe("the attention canary's untrusted verdict", () => {
  it("runs a8 attention as f32, 'none' as 'f32', and keeps the requested values", async () => {
    const gpu = await gpuWithVerdict(UNTRUSTED);
    let state: Awaited<ReturnType<typeof stateOn>> | undefined;
    const warnings = await captureWarningsAsync(async () => {
      state = await stateOn(gpu, { attentionCompute: "a8", attentionScoreStorage: "none" });
      // A second a8 Session on the device: the same verdict, told once
      await stateOn(gpu, { attentionCompute: "a8" });
    });
    assertEquals([state?.attentionCompute, state?.attentionScoreStorage], ["f32", "f32"]);
    assertEquals(state?.requestedSeats, {
      linearCompute: "f32",
      attentionCompute: "a8",
      attentionScoreStorage: "none",
    });
    assertEquals(warnings.length, 1, JSON.stringify(warnings));
    assert(warnings[0].includes('attentionCompute "a8" runs as "f32"'), warnings[0]);
    assert(warnings[0].includes('attentionScoreStorage "none" as "f32"'), warnings[0]);
    assert(warnings[0].includes(UNTRUSTED.mismatch), warnings[0]);
  });

  it("returns no key the caller did not pass", () => {
    captureWarnings(() => {
      for (const requested of [
        { attentionCompute: "a8" },
        { attentionCompute: "a8", attentionScoreStorage: "none" },
      ] as const satisfies readonly SessionOptions[]) {
        const gpu = fakeGpuContext(fakeDevice());
        const { options } = applySessionDeviceSwitches(gpu, requested, UNTRUSTED);
        assertEquals(Object.keys(options).toSorted(), Object.keys(requested).toSorted());
      }
    });
  });

  it("keeps S stored in f16, and leaves linear a8 alone", async () => {
    const state = await stateOn(await gpuWithVerdict(UNTRUSTED), {
      linearCompute: "a8",
      attentionCompute: "a8",
      attentionScoreStorage: "f16",
    });
    assertEquals(
      [state.linearCompute, state.attentionCompute, state.attentionScoreStorage],
      ["a8", "f32", "f16"],
    );
  });

  it("is not a device fact: deviceSwitches does not report it", () => {
    const requested: SessionOptions = { attentionCompute: "a8" };
    const { options, switches } = deviceSwitches(requested, facts([], [DP4A_WGSL_FEATURE]));
    assertStrictEquals(options, requested);
    assertEquals(switches, []);
  });

  it("an emu-exact verdict keeps a8 and is told once, under its own key", async () => {
    const gpu = await gpuWithVerdict({
      dot: "emu",
      exact: true,
      branch: "emu-exact",
      maxAbsError: 0,
      maxBandRatio: 0,
    });
    let state: Awaited<ReturnType<typeof stateOn>> | undefined;
    const warnings = await captureWarningsAsync(async () => {
      state = await stateOn(gpu, { attentionCompute: "a8" });
      await stateOn(gpu, { attentionCompute: "a8" });
    });
    assertEquals([state?.attentionCompute, state?.attentionI8a8Dot], ["a8", "emu"]);
    assertEquals(warnings.length, 1, JSON.stringify(warnings));
    assert(warnings[0].includes("runs emulated"), warnings[0]);
  });
});

/** A Session over {@link LINEAR_GRAPH} on `gpu` (a fake device that builds recipes and buffers). */
const sessionOn = async (gpu: GpuContext, options: SessionOptions) =>
  await createSessionFromContainer(gpu, memoryModel(LINEAR_GRAPH, []), GRAPH_NAME, options);

describe("the Session's diagnostics record its switches", () => {
  it("a second Session on the device reports its switch, though no warning is printed for it", async () => {
    const gpu = fakeRecipeGpuContext();
    const requested = { attentionCompute: "f16" } as const;
    const firstWarnings = await captureWarningsAsync(async () => {
      await sessionOn(gpu, { linearCompute: "f16" });
    });
    assertEquals(firstWarnings.length, 1, "the premise: the first Session tells the switch");
    let second: Awaited<ReturnType<typeof sessionOn>> | undefined;
    const secondWarnings = await captureWarningsAsync(async () => {
      second = await sessionOn(gpu, requested);
    });
    assertEquals(secondWarnings, [], "the key was told by the first Session");
    const expected = deviceSwitches(requested, deviceFacts(gpu)).switches;
    assertEquals(
      expected.map((entry) => entry.switched),
      [["attentionCompute"]],
    );
    // Its own row, naming its own option — not the first Session's text.
    assertEquals(second?.diagnostics().deviceSwitches, expected);
  });

  it("a Session with nothing switched reports an empty list", async () => {
    const bare = await sessionOn(fakeRecipeGpuContext(), {});
    assertEquals(bare.diagnostics().deviceSwitches, []);
    const f16 = await sessionOn(fakeRecipeGpuContext({}, [SHADER_F16_FEATURE]), {
      linearCompute: "f16",
      attentionCompute: "f16",
    });
    assertEquals(f16.diagnostics().deviceSwitches, []);
  });

  it("reports the untrusted canary's row after the device's, with the text it warned", async () => {
    const gpu = await gpuWithVerdict(UNTRUSTED, fakeRecipeGpuContext());
    const requested: SessionOptions = {
      linearCompute: "f16",
      attentionCompute: "a8",
      attentionScoreStorage: "none",
    };
    let session: Awaited<ReturnType<typeof sessionOn>> | undefined;
    const warnings = await captureWarningsAsync(async () => {
      session = await sessionOn(gpu, requested);
    });
    const [deviceRow, ...rest] = deviceSwitches(requested, deviceFacts(gpu)).switches;
    assertEquals([deviceRow?.key, rest], ["f16-without-shader-f16", []]);
    assertEquals(session?.diagnostics().deviceSwitches, [
      deviceRow,
      {
        key: "attention-a8-untrusted",
        switched: ["attentionCompute", "attentionScoreStorage"],
        message: warnings[1],
      },
    ]);
    assertEquals(warnings.length, 2, JSON.stringify(warnings));
    assert(warnings[1].includes(UNTRUSTED.mismatch), warnings[1]);
  });
});

describe("the advice of a warning is one Session construction accepts", () => {
  /** The settings a warning says drop it: the text after "drop this warning, " / "bit identity,". */
  const advice = (warning: string, lead: string): string => {
    const at = warning.indexOf(lead);
    assert(at >= 0, warning);
    return warning
      .slice(at + lead.length)
      .replace(/\s+/g, " ")
      .trim();
  };

  /**
   * Per requested S storage: the advice, the settings it names (each must pass construction over the
   * request), and the advice a single text for every request would give (each refused).
   */
  const ROWS: readonly {
    readonly scoreStorage: "f32" | "f16" | "none" | undefined;
    readonly expected: string;
    readonly advised: readonly SessionOptions[];
    readonly refused: readonly SessionOptions[];
  }[] = [
    {
      scoreStorage: undefined,
      expected: "set attentionCompute to 'f32' or 'f16'.",
      advised: [{ attentionCompute: "f32" }, { attentionCompute: "f16" }],
      refused: [],
    },
    {
      scoreStorage: "f32",
      expected: "set attentionCompute to 'f32' or 'f16'.",
      advised: [{ attentionCompute: "f32" }, { attentionCompute: "f16" }],
      refused: [],
    },
    {
      scoreStorage: "f16",
      expected: "set attentionCompute to 'f32'.",
      advised: [{ attentionCompute: "f32" }],
      refused: [{ attentionCompute: "f16" }],
    },
    {
      scoreStorage: "none",
      expected: "set attentionCompute to 'f32' and attentionScoreStorage to 'f32'.",
      advised: [{ attentionCompute: "f32", attentionScoreStorage: "f32" }],
      refused: [{ attentionCompute: "f32" }, { attentionCompute: "f16" }],
    },
  ];

  const requestOf = (scoreStorage: "f32" | "f16" | "none" | undefined): SessionOptions => ({
    attentionCompute: "a8",
    ...(scoreStorage === undefined ? {} : { attentionScoreStorage: scoreStorage }),
  });

  for (const { scoreStorage, expected, advised, refused } of ROWS) {
    const storage = scoreStorage ?? "omitted";
    it(`untrusted canary, S stored as ${storage}: ${expected}`, async () => {
      const warnings = await captureWarningsAsync(async () => {
        await stateOn(await gpuWithVerdict(UNTRUSTED), requestOf(scoreStorage));
      });
      assertEquals(warnings.length, 1, JSON.stringify(warnings));
      assertEquals(advice(warnings[0], "drop this warning,"), expected);
    });

    it(`inexact canary, S stored as ${storage}: ${expected}`, async () => {
      const gpu = await gpuWithVerdict({
        dot: "dp4a",
        exact: false,
        branch: "band-both-identical",
        maxAbsError: 1e-7,
        maxBandRatio: 0.2,
      });
      const warnings = await captureWarningsAsync(async () => {
        await stateOn(gpu, requestOf(scoreStorage));
      });
      assertEquals(warnings.length, 1, JSON.stringify(warnings));
      assertEquals(advice(warnings[0], "bit identity,"), expected);
    });

    it(`S stored as ${storage}: what the advice names is accepted, the rest is refused`, async () => {
      const gpu = fakeSessionGpu([SHADER_F16_FEATURE]);
      for (const settings of advised) {
        await stateOn(gpu, { ...requestOf(scoreStorage), ...settings });
      }
      for (const settings of refused) {
        await assertRejects(() => stateOn(gpu, { ...requestOf(scoreStorage), ...settings }));
      }
    });
  }

  it("the f16 switch says shaderF16: true turns a failed shader-f16 canary into an error", () => {
    const [warning] = deviceSwitches({ linearCompute: "f16" }, WITHOUT_F16).switches;
    assert(warning?.message.includes("acquireGpu({ shaderF16: true })"), warning?.message);
    assert(
      warning?.message.includes("shaderF16: true turns that miss into an error instead"),
      warning?.message,
    );
  });
});

describe("applyDeviceSwitches", () => {
  it("returns the derivation on the device's facts and tells each switch once per device", () => {
    const gpu = fakeGpuContext(fakeDevice());
    const other = fakeGpuContext(fakeDevice());
    let first: ReturnType<typeof applyDeviceSwitches> | undefined;
    const warnings = captureWarnings(() => {
      first = applyDeviceSwitches(gpu, { linearCompute: "f16" });
      // The same switch again on the same device, from another caller: silent
      applyDeviceSwitches(gpu, { linearCompute: "f16", attentionCompute: "f16" });
      // Another device tells it again
      applyDeviceSwitches(other, { linearCompute: "f16" });
    });
    assertEquals(first, deviceSwitches({ linearCompute: "f16" }, deviceFacts(gpu)));
    assertEquals(warnings, [first?.switches[0]?.message, first?.switches[0]?.message]);
  });

  it("tells nothing when nothing switches", () => {
    const gpu = fakeGpuContext(fakeDevice({ features: [SHADER_F16_FEATURE] }));
    const warnings = captureWarnings(() => {
      applyDeviceSwitches(gpu, { linearCompute: "f16" });
      applyDeviceSwitches(gpu, {});
    });
    assertEquals(warnings, []);
  });
});

describe("a linear refusal is judged on the requested compute form, before fusion", () => {
  // The shape a device switch would otherwise carry past every refusal: at `reorder`, a device
  // without shader-f16 runs an f16 request as f32, linear takes the parallel GEMV, and linear →
  // static_quantize on an integer-resident weight of a parallel-table shape is one fused step
  // (linearStaticQuantize) that never goes through the selection. A device with shader-f16 keeps
  // f16, the window stays unfused, and the selection refuses. Both refuse with the same error, at
  // the plan step. The fake GPU builds recipes without running them (helpers/fake-gpu.ts).
  const limits = { maxBufferSize: 2 ** 32, maxStorageBufferBindingSize: 2 ** 31 - 4 } as const;
  const reorder = { numerics: { level: "reorder" } } as const;
  const x = { x: fill([4, 1536], (i) => Math.sin(i * 0.037)) };
  /** The output width of a storage's parallel-table shape (12288 columns for INT2). */
  const widthOf = (storage: "i2" | "i4" | "i8") => (storage === "i2" ? 12288 : 256);

  /** The error the first run of a Session given `options` fails with (warnings swallowed). */
  const firstRunError = async (
    features: readonly string[],
    storage: "i2" | "i4" | "i8",
    options: SessionOptions,
  ): Promise<{ readonly error: unknown; readonly fused: number | undefined }> => {
    let error: unknown;
    let fused: number | undefined;
    await captureWarningsAsync(async () => {
      const session = await createSessionFromContainer(
        fakeRecipeGpuContext(limits, features),
        linearStaticQuantizeModel({ storage, n: widthOf(storage) }),
        GRAPH_NAME,
        options,
      );
      error = await session.run(x).then(
        () => undefined,
        (failure: unknown) => failure,
      );
      fused = session.diagnostics().lastRunFusions?.linearStaticQuantize;
    });
    return { error, fused };
  };

  const expected = {
    i8:
      "linear [4,1536] × [256,1536]: linearCompute 'f16' cannot be combined with i8-resident weights" +
      " (w8a16 is not implemented). Set linearCompute to 'a8', or store this weight as f32 / f16 / bf16",
    i4:
      "linear [4,1536] × [256,1536]: linearCompute 'f16' cannot be combined with i4-resident weights" +
      " (w4a16 is not implemented). Set linearCompute to 'a8', or store this weight as f32 / f16 / bf16",
    i2: "linear: i2 residency supports only linearCompute 'f32'",
  } as const;

  for (const storage of ["i8", "i4", "i2"] as const) {
    it(`${storage}-resident weight: linearCompute 'f16' fails with and without shader-f16 alike`, async () => {
      // The premise: the Session of the values the request switches to takes the fused window.
      const premise = await firstRunError([], storage, { ...reorder, linearCompute: "f32" });
      assertEquals(premise.fused, 1, "f32 at reorder fuses linear → static_quantize");
      const request = { ...reorder, linearCompute: "f16" } as const;
      const without = await firstRunError([], storage, request);
      const withF16 = await firstRunError([SHADER_F16_FEATURE], storage, request);
      for (const [device, outcome] of [
        ["without shader-f16", without],
        ["with shader-f16", withF16],
      ] as const) {
        assert(outcome.error instanceof ExecutionError, `${device}: ${String(outcome.error)}`);
        assertEquals(outcome.error.message, expected[storage], device);
        // Refused at the plan step: the run reports no fusion counts.
        assertEquals(outcome.fused, undefined, device);
      }
    });
  }
});
