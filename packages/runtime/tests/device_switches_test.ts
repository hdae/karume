// The device switches (src/runtime/device-switches.ts): on a device that lacks a feature a
// requested value needs, the value runs on a defined path toward the reference, with one warning
// per device and switch. The derivation is pure, so its rows are pinned here on hand-built facts,
// without a GPU; the warning channel is a real GpuContext on a fake device.

import { describe, it } from "vite-plus/test";
import { assert, assertEquals, assertNotStrictEquals, assertStrictEquals } from "@std/assert";
import { SHADER_F16_FEATURE } from "../src/gpu/device.ts";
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
import { I8A8_DOT, type SessionOptions } from "../src/runtime/session-types.ts";
import { fakeDevice, fakeGpuContext } from "./helpers/fake-gpu.ts";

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
