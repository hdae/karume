// The device switches (src/runtime/device-switches.ts): on a device that lacks a feature a
// requested value needs, the value runs on a defined path toward the reference, with one warning
// per device and switch. The derivation is pure, so its rows are pinned here on hand-built facts,
// without a GPU; the warning channel and Session construction (which applies the switches before
// GPU work) run on a real GpuContext over a fake device, the attention canary's verdict placed in
// its slot. That a switched Session runs the words and keys of the values it switched to is pinned
// on a real GPU (tests/gpu_f16_compute_test.ts, tests/gpu_attention_dp4a_canary_test.ts).

import { describe, it } from "vite-plus/test";
import { assert, assertEquals, assertNotStrictEquals, assertStrictEquals } from "@std/assert";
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
  type DeviceFacts,
  deviceFacts,
  deviceSwitches,
} from "../src/runtime/device-switches.ts";
import { buildSessionState } from "../src/runtime/session-build.ts";
import { I8A8_DOT, type SessionOptions } from "../src/runtime/session-types.ts";
import { fakeDevice, fakeGpuContext } from "./helpers/fake-gpu.ts";
import { mergeGraph } from "./helpers/merged-graph.ts";
import type { DeclarationJson } from "./helpers/model-fixture.ts";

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
  features: new Set(features),
  wgslLanguageFeatures: new Set(wgsl),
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
    const message = a8EmulationWarning("a8", "f32", "a8", WITHOUT_DP4A.wgslLanguageFeatures);
    assert(message !== undefined);
    assertEquals(switches, [{ key: A8_EMULATION_WARNING_KEY, message }]);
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
  it("reads the enabled features, the WGSL language features, the lane mapping and the limit, as copies", () => {
    const gpu = fakeGpuContext(fakeDevice({ features: [SHADER_F16_FEATURE, "subgroups"] }));
    const read = deviceFacts(gpu);
    assertEquals(read, {
      features: new Set([SHADER_F16_FEATURE, "subgroups"]),
      wgslLanguageFeatures: new Set<string>(),
      subgroupLanesLinear: false,
      limits: { maxComputeWorkgroupStorageSize: gpu.limits.maxComputeWorkgroupStorageSize },
    });
    assertNotStrictEquals(read.features, gpu.features);
    assertNotStrictEquals(read.wgslLanguageFeatures, gpu.wgslLanguageFeatures);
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

/** A fake device with dp4a listed, whose attention canary slot already holds `verdict`. */
const gpuWithVerdict = async (verdict: AttentionI8a8Verdict): Promise<GpuContext> => {
  const base = fakeSessionGpu([]);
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
