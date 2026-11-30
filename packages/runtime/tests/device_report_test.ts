// The device report (src/runtime/device-report.ts): what a Session given some options on one graph
// runs on a device, read from the device's facts and the graph's declaration alone. Its parts are
// pinned on hand-built facts without a GPU, and the report is held to Session construction and the
// first run's recipe derivation on the same facts: a Session on a fake GPU that derives its recipes
// (`fakeRecipeGpuContext` — the run stops at the transient plan, after every recipe was built)
// gives the warnings the report says it gives (on a fresh device, run once, with no canary verdict —
// the limits the spec names).

import { describe, it } from "vite-plus/test";
import { assertEquals, assertRejects } from "@std/assert";
import { DP4A_WGSL_FEATURE } from "../src/kernels/linear-i8a8.ts";
import { attentionOnlineFallbackWarning } from "../src/runtime/attention-route.ts";
import { deviceReport } from "../src/runtime/device-report.ts";
import { type DeviceFacts, deviceFacts, deviceSwitches } from "../src/runtime/device-switches.ts";
import { createSessionFromContainer, type SessionOptions } from "../src/runtime/executor.ts";
import { fakeRecipeGpuContext } from "./helpers/fake-gpu.ts";
import { mergeGraph } from "./helpers/merged-graph.ts";
import { GRAPH_NAME, openGraphModel, singleOpDeclaration } from "./helpers/model-fixture.ts";

/** The online attention's settings (`"none"` is the online kernel, a8 only). */
const ONLINE: SessionOptions = { attentionCompute: "a8", attentionScoreStorage: "none" };

/** One fused attention `[1, 1, 4, D] × [1, 1, 8, D]` (8 keys). */
const attentionDeclaration = (depth: number) =>
  singleOpDeclaration(
    "attention",
    [
      [1, 1, 4, depth],
      [1, 1, 8, depth],
      [1, 1, 8, depth],
    ],
    [[1, 1, 4, depth]],
    { attrs: { scale: 0.125 } },
  );

/** A device without any feature, granting `storage` bytes of workgroup storage. */
const bare = (storage: number): DeviceFacts => ({
  features: [],
  wgslLanguageFeatures: [],
  subgroupLanesLinear: false,
  limits: { maxComputeWorkgroupStorageSize: storage },
});

/** {@link bare} with usable 32-lane subgroups and the WGSL dp4a built-in. */
const full = (storage: number): DeviceFacts => ({
  features: ["subgroups", "subgroup-size-control", "shader-f16"],
  wgslLanguageFeatures: ["subgroup_id", DP4A_WGSL_FEATURE],
  subgroupLanesLinear: true,
  limits: { maxComputeWorkgroupStorageSize: storage },
});

describe("deviceReport: the online attention by head depth and device", () => {
  const graph = mergeGraph(attentionDeclaration(128));

  it("D = 128 on a 32 KiB device without subgroups: the three dispatches, with the Session's warning", () => {
    const device = bare(32768);
    const report = deviceReport(graph, ONLINE, device);
    assertEquals(report.onlineAttention, [
      {
        depth: 128,
        count: 1,
        runs: "three-dispatch",
        message: attentionOnlineFallbackWarning(
          128,
          { subgroups: false, maxComputeWorkgroupStorageSize: 32768 },
          false,
        ),
      },
    ]);
    // Subgroups would hold the subgroup form's 31,232 B; the int8 dot product runs emulated.
    assertEquals(report.features, [
      { feature: "subgroups", present: false },
      { feature: DP4A_WGSL_FEATURE, present: false },
    ]);
    // The options switch nothing (the emulation keeps the value); the switches are the derivation's.
    assertEquals(report.options, ONLINE);
    assertEquals(report.switches, deviceSwitches(ONLINE, device).switches);
    assertEquals(report.attentionCanary, false);
  });

  it("the same graph runs the subgroup form with subgroups, and the workgroup-memory form without them on a 64 KiB device", () => {
    const subgroups = deviceReport(graph, ONLINE, full(32768));
    assertEquals(subgroups.onlineAttention, [{ depth: 128, count: 1, runs: "sg32" }]);
    assertEquals(subgroups.features, [
      { feature: "subgroups", present: true },
      { feature: DP4A_WGSL_FEATURE, present: true },
    ]);
    // dp4a listed and a8 attention requested: the canary decides part of it.
    assertEquals(subgroups.attentionCanary, true);
    const workgroup = deviceReport(graph, ONLINE, bare(65536));
    assertEquals(workgroup.onlineAttention, [{ depth: 128, count: 1, runs: "wg" }]);
    assertEquals(workgroup.features[0], { feature: "subgroups", present: false });
  });

  it("a head depth the kernel does not take reports no online attention (the input decides) and no subgroup use", () => {
    const report = deviceReport(mergeGraph(attentionDeclaration(96)), ONLINE, bare(32768));
    assertEquals(report.onlineAttention, []);
    assertEquals(report.features, [{ feature: DP4A_WGSL_FEATURE, present: false }]);
  });

  it("f16 attention without shader-f16 runs as f32: the switch, and nothing of the a8 rows", () => {
    const device = bare(32768);
    const report = deviceReport(graph, { attentionCompute: "f16" }, device);
    assertEquals(report.options, deviceSwitches({ attentionCompute: "f16" }, device).options);
    assertEquals(report.options.attentionCompute, "f32");
    assertEquals(
      report.switches.map(({ key }) => key),
      ["f16-without-shader-f16"],
    );
    assertEquals(report.onlineAttention, []);
    assertEquals(report.features, []);
    assertEquals(report.attentionCanary, false);
    // With the feature nothing switches.
    assertEquals(deviceReport(graph, { attentionCompute: "f16" }, full(32768)).switches, []);
  });
});

/** Replaces `console.warn` around `body` and always restores it (returns the emitted text). */
const captureWarnings = async (body: () => Promise<void>): Promise<readonly string[]> => {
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

/**
 * A Session built and run once on a fake GPU without any feature and with 32 KiB of workgroup
 * storage: construction tells the switches and the first run's recipe derivation tells the online
 * fallback, each once per device. The report on the facts `deviceFacts` reads from the same GPU
 * names exactly those warnings, in that order. Faults: report the switches of options other than the
 * Session's, read the facts another way, or derive the online route otherwise — the lists differ.
 */
describe("the device report is what Session construction derives on the same facts", () => {
  for (const [label, options] of [
    ["the online attention at D = 128", ONLINE],
    ["f16 attention", { attentionCompute: "f16" }],
  ] as const) {
    it(label, async () => {
      const declaration = attentionDeclaration(128);
      const gpu = fakeRecipeGpuContext({
        maxComputeWorkgroupStorageSize: 32768,
        maxStorageBufferBindingSize: 1 << 24,
        maxBufferSize: 1 << 24,
      });
      const report = deviceReport(mergeGraph(declaration), options, deviceFacts(gpu));
      const told = await captureWarnings(async () => {
        const session = await createSessionFromContainer(
          gpu,
          await openGraphModel(declaration),
          GRAPH_NAME,
          options,
        );
        const tensor = (rows: number) => ({
          dtype: "f32" as const,
          shape: [1, 1, rows, 128],
          data: new Float32Array(rows * 128),
        });
        // The fake GPU stops the run at the transient plan, after every recipe was derived.
        await assertRejects(() => session.run({ x0: tensor(4), x1: tensor(8), x2: tensor(8) }));
      });
      assertEquals(told, [
        ...report.switches.map(({ message }) => message),
        ...report.onlineAttention.flatMap(({ message }) =>
          message === undefined ? [] : [message],
        ),
      ]);
    });
  }
});
