// The per-preset query (`sessionSettingChoices`) on the largest local distribution mirrors: it
// reads the manifest, part 0 of the components the load opens and what admission reads before the
// weights (the PLE index, the RoPE base tables, MOSS-Image's training grid and batch-norm table),
// and **no part that holds a weight block** and no manifest asset; it **requests no GPU adapter**
// (`navigator.gpu` is swapped for one that refuses, so the run is the same with Dawn or without).
// Each answer is plain data (a JSON round trip and a structured clone give it back). Each run logs
// its wall time and the bytes it read — the query's cost.
//
// Fault (checked 2026-11-29): hand the query the load's admission with its limits check
// (`assertRequiredLimitsBeforeDownload` reads the adapter) — the swapped GPU's refusal surfaces.
// Fault: run the query on `loadContainerComponents` instead of its first half — the weight parts
// are read and the case names them.
//
// On a machine without a mirror its case SKIPs explicitly (the shape with no mirror at all is
// FAILed by `runtime/tests/distribution_gate_test.ts`).

import { open } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { assert, assertEquals, assertRejects } from "@std/assert";
import { afterEach, beforeEach, describe, it } from "vite-plus/test";
import { type DistributionSource, localDirectory } from "@karume/hub";
import { readFile } from "@karume/test-support/fs";
import { type DeviceFacts, deviceSwitches } from "@karume/runtime";
import * as anima from "../../models/anima.ts";
import * as gemma from "../../models/gemma.ts";
import * as gemma4QatMobile from "../../models/gemma4-qat-mobile.ts";
import { ModelInputError, type SessionSettingChoices } from "../../models/mod.ts";
import * as moss from "../../models/moss.ts";
import * as wan from "../../models/wan.ts";
import { parseModelDescriptor } from "../../runtime/src/format/container/descriptor.ts";
import { readHeader } from "../../runtime/src/format/container/header.ts";
import { HEADER_BYTES } from "../../runtime/src/format/container/limits.ts";
import { readMirrorManifest } from "./helpers/weightless-mirror.ts";

const MODELS_ROOT = new URL("../../../models/", import.meta.url);

/** The manifest's shape as far as this file reads it. */
type Manifest = {
  readonly defaultModel: string;
  readonly models: Readonly<
    Record<
      string,
      {
        readonly defaultQuant: string;
        readonly weights: Readonly<
          Record<
            string,
            Readonly<
              Record<
                string,
                {
                  readonly container: {
                    readonly parts: readonly { readonly path: string; readonly repo?: string }[];
                  };
                }
              >
            >
          >
        >;
        readonly assets: Readonly<Record<string, { readonly path: string }>>;
        readonly quants: Readonly<
          Record<string, { readonly weights: Readonly<Record<string, string>> }>
        >;
      }
    >
  >;
};

/** A mirror served through a source that records every read (whole files and ranges). */
const recordingMirror = (
  root: URL,
): {
  readonly source: DistributionSource;
  readonly reads: Map<string, number>;
} => {
  const reads = new Map<string, number>();
  const count = (path: string, bytes: number): void => {
    reads.set(path, (reads.get(path) ?? 0) + bytes);
  };
  const source = localDirectory(
    {
      readFile: async (path) => {
        const bytes = await readFile(new URL(path, root));
        count(path, bytes.byteLength);
        return bytes;
      },
      readFileRange: async (path, offset, length) => {
        const handle = await open(fileURLToPath(new URL(path, root)));
        try {
          const bytes = new Uint8Array(new ArrayBuffer(length));
          const { bytesRead } = await handle.read(bytes, 0, length, offset);
          count(path, bytesRead);
          return bytes.subarray(0, bytesRead).slice();
        } finally {
          await handle.close();
        }
      },
    },
    { label: "recording-mirror" },
  );
  return { source, reads };
};

/**
 * The paths a query must not read for preset `quant` of `model`: every part of the preset's
 * containers that holds a weight, scale or zero-point block (read from each part 0's model
 * descriptor), and the manifest's assets (the tokenizer and the like — a load fetches them after
 * the weights).
 */
const weightPaths = async (root: URL, manifest: Manifest, model: string, quant: string) => {
  const entry = manifest.models[model];
  const paths = new Set(Object.values(entry.assets).map(({ path }) => path));
  for (const [role, dtype] of Object.entries(entry.quants[quant].weights)) {
    const { parts } = entry.weights[role][dtype].container;
    if (parts[0].repo !== undefined) continue;
    const part0 = new URL(parts[0].path, root);
    const header = readHeader(await readPrefix(part0, HEADER_BYTES));
    const documents = await readPrefix(
      part0,
      HEADER_BYTES + header.graphDescriptorLength + header.modelDescriptorLength,
    );
    const descriptor = parseModelDescriptor(
      documents.slice(HEADER_BYTES + header.graphDescriptorLength),
    );
    for (const block of descriptor.blocks) {
      if (block.role !== "asset") paths.add(parts[block.part].path);
    }
  }
  return paths;
};

const readPrefix = async (file: URL, length: number): Promise<Uint8Array<ArrayBuffer>> => {
  const handle = await open(fileURLToPath(file));
  try {
    const bytes = new Uint8Array(new ArrayBuffer(length));
    await handle.read(bytes, 0, length, 0);
    return bytes;
  } finally {
    await handle.close();
  }
};

/** One query: the mirror, the preset, and the family's call. */
type Case = {
  readonly mirror: string;
  readonly model: string;
  readonly quant: string;
  readonly query: (source: DistributionSource) => Promise<SessionSettingChoices>;
};

const CASES: readonly Case[] = [
  {
    // The largest packed pairing (the mobile line declares packed activations; the query plans it
    // once per set of fusion knobs), and admission reads the PLE index.
    mirror: "karume-gemma4-qat-mobile",
    model: "e4b",
    quant: "i4-fast",
    query: (source) =>
      gemma4QatMobile.Pipeline.sessionSettingChoices(source, { model: "e4b", quant: "i4-fast" }),
  },
  {
    mirror: "karume-gemma4-qat",
    model: "26b",
    quant: "i4-fast",
    query: (source) =>
      gemma.Pipeline.sessionSettingChoices(source, { model: "26b", quant: "i4-fast" }),
  },
  {
    mirror: "karume-anima",
    model: "anima-turbo-v1.1",
    quant: "bf16+dit8-a8-attn8-s16",
    query: (source) =>
      anima.Pipeline.sessionSettingChoices(source, {
        model: "anima-turbo-v1.1",
        quant: "bf16+dit8-a8-attn8-s16",
      }),
  },
  {
    // The precomputed route: umT5 (another repository) is not opened.
    mirror: "karume-wan2.2",
    model: "ti2v-5b",
    quant: "i8-a8-attn8-online-conv8",
    query: (source) =>
      wan.Ti2vPipeline.sessionSettingChoices(source, {
        quant: "i8-a8-attn8-online-conv8",
        textEncoder: "precomputed",
      }),
  },
  {
    mirror: "karume-moss-image",
    model: "sft",
    quant: "f32+dit8-a8-attn8-online",
    query: (source) =>
      moss.Pipeline.sessionSettingChoices(source, { quant: "f32+dit8-a8-attn8-online" }),
  },
];

/** A `navigator.gpu` that refuses (and counts) every adapter request. */
let adapterRequests = 0;
let saved: PropertyDescriptor | undefined;
beforeEach(() => {
  adapterRequests = 0;
  saved = Object.getOwnPropertyDescriptor(navigator, "gpu");
  Object.defineProperty(navigator, "gpu", {
    configurable: true,
    enumerable: true,
    value: {
      requestAdapter: () => {
        adapterRequests += 1;
        return Promise.reject(new Error("the query requested a GPU adapter"));
      },
      getPreferredCanvasFormat: () => "rgba8unorm",
      wgslLanguageFeatures: new Set<string>(),
    },
  });
});
afterEach(() => {
  if (saved === undefined) {
    Reflect.deleteProperty(navigator, "gpu");
  } else {
    Object.defineProperty(navigator, "gpu", saved);
  }
});

/** Each case's mirror manifest (`undefined` when the mirror is absent). */
const MANIFESTS = new Map(
  await Promise.all(
    CASES.map(
      async ({ mirror }) =>
        [mirror, await readMirrorManifest(new URL(`${mirror}/`, MODELS_ROOT))] as const,
    ),
  ),
);

describe("sessionSettingChoices reads no weight part and no GPU", () => {
  for (const { mirror, model, quant, query } of CASES) {
    const root = new URL(`${mirror}/`, MODELS_ROOT);
    const text = MANIFESTS.get(mirror);
    it.skipIf(text === undefined)(`${mirror} ${model} '${quant}'`, async () => {
      assert(text !== undefined);
      const manifest: Manifest = JSON.parse(text);
      const heavy = await weightPaths(root, manifest, model, quant);
      assert(heavy.size > 0, "the preset has no weight part to guard");
      const { source, reads } = recordingMirror(root);
      const started = performance.now();
      const choices = await query(source);
      const milliseconds = performance.now() - started;
      assertEquals([choices.model, choices.quant], [model, quant]);
      assert(choices.settings.length > 0);
      // Plain data: a JSON round trip (no undefined field, no function, no class instance) and a
      // structured clone give the answer back.
      assertEquals(JSON.parse(JSON.stringify(choices)), choices);
      assertEquals(structuredClone(choices), choices);
      assertEquals(
        [...reads.keys()].filter((path) => heavy.has(path)),
        [],
        "the query read a weight part or a manifest asset",
      );
      assert(reads.has("karume.json"));
      assertEquals(adapterRequests, 0);
      const bytes = [...reads.values()].reduce((sum, read) => sum + read, 0);
      console.log(
        `[karume] sessionSettingChoices ${mirror} ${model} '${quant}': ` +
          `${milliseconds.toFixed(0)} ms, ${reads.size} files, ${bytes} bytes read`,
      );
    });
  }
});

/**
 * Gemma's own rule on the settings beside `speculative` (`speculative.gate` with
 * `fullStateStorage: "f16"`) is one rule for the query and the load: the query refuses the value
 * with the text the load throws, and the load throws it before it reads anything. Fault: leave the
 * rule out of the judgement admission hands the query — the query accepts `"f16"` while the load
 * refuses it.
 */
describe("the query and a load agree on Gemma's gate rule", () => {
  const mirror = "karume-gemma4-qat";
  const preset = { model: "e2b", quant: "i4" } as const;
  it.skipIf(MANIFESTS.get(mirror) === undefined)(
    `${mirror} ${preset.model} '${preset.quant}'`,
    async () => {
      const { source, reads } = recordingMirror(new URL(`${mirror}/`, MODELS_ROOT));
      const f16 = async (speculative: { readonly gate?: { readonly burstMin: number } }) => {
        const choices = await gemma.Pipeline.sessionSettingChoices(source, {
          ...preset,
          speculative,
        });
        const verdict = choices.settings
          .find(({ key }) => key === "fullStateStorage")
          ?.values.find(({ value }) => value === "f16");
        assert(verdict !== undefined);
        return verdict;
      };
      const gated = await f16({ gate: { burstMin: 8 } });
      reads.clear();
      const where = "gemma.Pipeline.fromPretrained";
      const error = await assertRejects(
        () =>
          gemma.Pipeline.fromPretrained(source, {
            ...preset,
            speculative: { gate: { burstMin: 8 } },
            session: { fullStateStorage: "f16" },
          }),
        ModelInputError,
      );
      assertEquals(reads.size, 0, "the load read before refusing");
      assert(error.message.startsWith(`${where}: `), error.message);
      assertEquals(gated.accepted, false);
      assertEquals(gated.refusal, error.message.slice(`${where}: `.length));
      // Without the gate the rule does not refuse it.
      assert((await f16({})).refusal !== gated.refusal);
    },
  );
});

/** A device without a feature, granting `storage` bytes of workgroup storage. */
const bareDevice = (storage: number): DeviceFacts => ({
  features: [],
  wgslLanguageFeatures: [],
  subgroupLanesLinear: false,
  limits: { maxComputeWorkgroupStorageSize: storage },
});

/** The verdict of `key` = `value` in an answer. */
const verdictIn = (choices: SessionSettingChoices, key: string, value: string | boolean) => {
  const verdict = choices.settings
    .find((setting) => setting.key === key)
    ?.values.find((one) => one.value === value);
  assert(verdict !== undefined, `${key} ${String(value)}`);
  return verdict;
};

/**
 * Given a device's facts, a verdict says what each receiving Session would run on it, still with
 * no GPU adapter requested: Anima's f16 preset on a device without shader-f16 runs its f16 compute
 * as f32 (the declaration computes linear and attention in f16), and Wan's online-attention preset
 * on a 32 KiB device without subgroups runs its D = 128 attentions as the three dispatches, which
 * the subgroup form would hold. Faults: report the switches of the value alone, not of its
 * composition — the declared f16 attention is left out of `linearCompute`'s; read the device's
 * subgroups as present — the subgroup form is reported.
 */
describe("the device report on the mirrors", () => {
  const animaF16 = {
    mirror: "karume-anima",
    model: "anima-turbo-v1.1",
    quant: "bf16-c16",
  } as const;
  it.skipIf(MANIFESTS.get(animaF16.mirror) === undefined)(
    `${animaF16.mirror} ${animaF16.model} '${animaF16.quant}': f16 compute runs as f32 without shader-f16`,
    async () => {
      const { source } = recordingMirror(new URL(`${animaF16.mirror}/`, MODELS_ROOT));
      const ask = (device: DeviceFacts) =>
        anima.Pipeline.sessionSettingChoices(source, {
          model: animaF16.model,
          quant: animaF16.quant,
          device,
        });
      const without = verdictIn(await ask(bareDevice(32768)), "linearCompute", "f16");
      // One switch names both f16 computes: the Session's own warning.
      const BOTH_F16 = deviceSwitches(
        { linearCompute: "f16", attentionCompute: "f16" },
        bareDevice(32768),
      ).switches[0]?.message;
      assertEquals(without.accepted, true);
      assertEquals(
        without.device?.map(({ role, switches }) => ({ role, switches })),
        [
          {
            role: "transformer",
            switches: [
              { key: "linearCompute", value: "f16", runs: "f32", message: BOTH_F16 },
              { key: "attentionCompute", value: "f16", runs: "f32", message: BOTH_F16 },
            ],
          },
        ],
      );
      const withF16 = await ask({ ...bareDevice(32768), features: ["shader-f16"] });
      assertEquals(verdictIn(withF16, "linearCompute", "f16").device?.[0]?.switches, []);
      assertEquals(adapterRequests, 0);
    },
  );

  const wanOnline = {
    mirror: "karume-wan2.2",
    model: "ti2v-5b",
    quant: "i8-a8-attn8-online-conv8",
  } as const;
  it.skipIf(MANIFESTS.get(wanOnline.mirror) === undefined)(
    `${wanOnline.mirror} ${wanOnline.model} '${wanOnline.quant}': the three dispatches at D = 128 on a 32 KiB device without subgroups`,
    async () => {
      const { source } = recordingMirror(new URL(`${wanOnline.mirror}/`, MODELS_ROOT));
      const ask = (device: DeviceFacts) =>
        wan.Ti2vPipeline.sessionSettingChoices(source, {
          quant: wanOnline.quant,
          textEncoder: "precomputed",
          device,
        });
      const transformerOf = (choices: SessionSettingChoices) => {
        const report = verdictIn(choices, "attentionScoreStorage", "none").device?.find(
          ({ role }) => role === "transformer",
        );
        assert(report !== undefined, "no report on the transformer");
        return report;
      };
      const bare = transformerOf(await ask(bareDevice(32768)));
      assertEquals(
        bare.onlineAttention.map(({ depth, runs }) => ({ depth, runs })),
        [{ depth: 128, runs: "three-dispatch" }],
      );
      assert(bare.onlineAttention[0].count > 0);
      assert(bare.onlineAttention[0].message?.includes("the device grants 32768 B"));
      assertEquals(
        bare.features.find(({ feature }) => feature === "subgroups"),
        { feature: "subgroups", present: false },
      );
      // The same device with usable subgroups runs the subgroup form.
      const subgroups = transformerOf(
        await ask({
          ...bareDevice(32768),
          features: ["subgroups", "subgroup-size-control"],
          wgslLanguageFeatures: ["subgroup_id"],
          subgroupLanesLinear: true,
        }),
      );
      assertEquals(
        subgroups.onlineAttention.map(({ depth, runs }) => ({ depth, runs })),
        [{ depth: 128, runs: "sg32" }],
      );
      assertEquals(adapterRequests, 0);
    },
  );
});

/**
 * Writes into every object and array reachable from `value`: each field replaced, one key added.
 */
const mutateEverything = (value: unknown): void => {
  if (typeof value !== "object" || value === null) return;
  for (const key of Object.keys(value)) {
    const field: unknown = Reflect.get(value, key);
    mutateEverything(field);
    if (typeof field !== "object" || field === null) Reflect.set(value, key, "mutated");
  }
  if (Array.isArray(value)) value.push("mutated");
  else Reflect.set(value, "mutated", true);
};

/**
 * An answer shares nothing with the family's module state: Wan's VAE decoders receive the settings
 * through a route of their own (`["convCompute"]`), and editing an answer leaves the next query's
 * as it was. Fault: hand out the route itself — the second answer lists the edited route.
 */
describe("an answer edited by the caller changes no later answer", () => {
  const mirror = "karume-wan2.2";
  it.skipIf(MANIFESTS.get(mirror) === undefined)(mirror, async () => {
    const { source } = recordingMirror(new URL(`${mirror}/`, MODELS_ROOT));
    const ask = () =>
      wan.Ti2vPipeline.sessionSettingChoices(source, {
        quant: "i8-a8-attn8-online-conv8",
        textEncoder: "precomputed",
      });
    const first = await ask();
    assert(
      first.sessions.some(({ receives }) => receives !== "all"),
      "no route of its own",
    );
    const pristine: unknown = JSON.parse(JSON.stringify(first));
    mutateEverything(first);
    assertEquals(await ask(), pristine);
  });
});
