import type { GeneratedLatent, GenerateRequest } from "@karume/models/irodori";
import { describe, expect, it } from "vite-plus/test";
import { ParameterError, parseParameters } from "@karume/sweep-app-support/parameters";

import presetAb from "../src/entries/local/irodori-preset-ab.ts";
import { CASES, DURATION_SECONDS, SEED } from "../src/irodori-preset-ab/cases.ts";
import {
  maxAbs,
  nonFiniteCount,
  type QuantTable,
  referencePartner,
  relRms,
  sameBits,
} from "../src/irodori-preset-ab/compare.ts";
import {
  type AcquireObservationDevice,
  captureThenAbort,
  type ObservationDevice,
  type Step1Observation,
} from "../src/irodori-preset-ab/observe.ts";
import {
  caseResult,
  casesOf,
  PRESET_AB_FORMAT,
  presetAbData,
  presetAbRequest,
  presetAbResult,
} from "../src/irodori-preset-ab/record.ts";
import {
  isFloatLinear,
  isIntegerGemm,
  isQuantizeRows,
  type PipelineRow,
  type RouteCounts,
  routeCounts,
} from "../src/irodori-preset-ab/route.ts";
import { runIrodoriPresetAb } from "../src/irodori-preset-ab/run.ts";

import { manifestText, memoryDistributions } from "./helpers/session-ab-manifests.ts";

const MANIFEST_NAME = "models/karume-irodori-v4.1-small/karume.json";

/** A model's quants as the Irodori mirrors declare them (one component stands for all). */
const quantTable = (
  quants: QuantTable["models"][string]["quants"],
  model = "v4.1-small",
): QuantTable => ({ models: { [model]: { quants } } });

const I8 = { dit: "i8" };
const IRODORI_QUANTS = {
  f32: { weights: { dit: "f32" }, session: {} },
  i8: { weights: I8, session: {} },
  "i8-a8": { weights: I8, session: { linearCompute: "a8" } },
  "i8+dit4": { weights: { dit: "i4" }, session: {} },
} as const;

describe("the entry's declaration", () => {
  it("observes v4.1-small on both cases over the cached route unless told otherwise", () => {
    expect(parseParameters(presetAb.parameters, {})).toEqual({
      model: "v4.1-small",
      case: "both",
      source: "cached",
    });
  });

  it("refuses a model it has no mount for before anything runs", () => {
    expect(() => parseParameters(presetAb.parameters, { model: "v4-small" })).toThrow(
      ParameterError,
    );
  });

  it("runs one case or both, in the e2e check's order", () => {
    expect(casesOf("both").map(({ name }) => name)).toEqual(["no-ref", "caption"]);
    expect(casesOf("caption").map(({ name }) => name)).toEqual(["caption"]);
    expect(CASES[0].caption).toBeUndefined();
    expect(CASES[1].caption).toBeDefined();
  });
});

describe("the reference partner", () => {
  it("is the preset with the practical preset's weights and an empty session", () => {
    expect(referencePartner(quantTable(IRODORI_QUANTS), "v4.1-small", "i8-a8", MANIFEST_NAME)).toBe(
      "i8",
    );
  });

  it("refuses a practical preset whose own session is empty, naming the manifest", () => {
    expect(() =>
      referencePartner(quantTable(IRODORI_QUANTS), "v4.1-small", "i8", MANIFEST_NAME),
    ).toThrow(`${MANIFEST_NAME}: preset 'i8' of model 'v4.1-small' has an empty session`);
  });

  it("refuses a manifest without a partner, naming the manifest", () => {
    const { i8: _partner, ...withoutPartner } = IRODORI_QUANTS;
    expect(() =>
      referencePartner(quantTable(withoutPartner), "v4.1-small", "i8-a8", MANIFEST_NAME),
    ).toThrow(`${MANIFEST_NAME}: model 'v4.1-small' has 0 reference partners of 'i8-a8'`);
  });

  it("refuses two partners rather than choosing one", () => {
    const twice = { ...IRODORI_QUANTS, "i8-copy": { weights: I8, session: {} } };
    expect(() => referencePartner(quantTable(twice), "v4.1-small", "i8-a8", MANIFEST_NAME)).toThrow(
      /has 2 reference partners of 'i8-a8' .*i8, i8-copy/,
    );
  });

  it("leaves out a candidate that needs a GPU feature the practical preset does not", () => {
    const featured = {
      ...IRODORI_QUANTS,
      "i8-f16": { weights: I8, session: {}, gpuFeatures: { shaderF16: true } },
    };
    expect(referencePartner(quantTable(featured), "v4.1-small", "i8-a8", MANIFEST_NAME)).toBe("i8");
  });

  it("refuses a model or a preset the manifest does not have, naming the manifest", () => {
    const table = quantTable(IRODORI_QUANTS);
    expect(() => referencePartner(table, "v4-large", "i8-a8", MANIFEST_NAME)).toThrow(
      `${MANIFEST_NAME} has no model 'v4-large'`,
    );
    expect(() => referencePartner(table, "v4.1-small", "i8-a16", MANIFEST_NAME)).toThrow(
      `${MANIFEST_NAME}: model 'v4.1-small' has no preset 'i8-a16'`,
    );
  });
});

describe("the distance of two latents", () => {
  it("is ‖p − r‖₂ / ‖r‖₂ and the largest |p − r|", () => {
    const reference = Float32Array.of(3, 0, 4, 0);
    const practical = Float32Array.of(3, 0.5, 4, -1);
    // ‖(0, 0.5, 0, −1)‖ = √1.25, ‖r‖ = 5.
    expect(relRms(practical, reference)).toBeCloseTo(Math.sqrt(1.25) / 5, 12);
    expect(maxAbs(practical, reference)).toBe(1);
  });

  it("is 0 for identical latents", () => {
    const latent = Float32Array.of(1, -2, 3);
    expect(relRms(latent, latent.slice())).toBe(0);
    expect(maxAbs(latent, latent.slice())).toBe(0);
  });

  it("is not finite when a latent holds NaN or the reference is zero", () => {
    expect(relRms(Float32Array.of(1, Number.NaN), Float32Array.of(1, 2))).toBeNaN();
    expect(maxAbs(Float32Array.of(Number.NaN, 5), Float32Array.of(1, 2))).toBeNaN();
    expect(Number.isFinite(relRms(Float32Array.of(1, 0), Float32Array.of(0, 0)))).toBe(false);
  });

  it("refuses latents of two lengths", () => {
    expect(() => relRms(Float32Array.of(1), Float32Array.of(1, 2))).toThrow(/differ in length/);
    expect(() => maxAbs(Float32Array.of(1), Float32Array.of(1, 2))).toThrow(/differ in length/);
    expect(() => sameBits(Float32Array.of(1), Float32Array.of(1, 2))).toThrow(/differ in length/);
  });

  it("tells bit-identical latents from ones that differ in one bit", () => {
    const latent = Float32Array.of(1, 2, 3);
    const nudged = latent.slice();
    nudged[2] = Math.fround(3 + 2 ** -22);
    expect(sameBits(latent, latent.slice())).toBe(true);
    expect(sameBits(latent, nudged)).toBe(false);
    // −0 equals 0 as a number but not as bits.
    expect(sameBits(Float32Array.of(0), Float32Array.of(-0))).toBe(false);
  });

  it("counts NaN and infinities", () => {
    expect(nonFiniteCount(Float32Array.of(1, Number.NaN, Infinity, -Infinity, 0))).toBe(3);
    expect(nonFiniteCount(Float32Array.of(1, 2))).toBe(0);
  });
});

const INTEGER_GEMM_KEY = "linear:v4:i8a8:t64x64:dp4a";
const QUANTIZE_ROWS_KEY = "quantize_rows:v1:f32>i8:pertoken:wg256";
const FLOAT_LINEAR_KEY = "linear:v3:f32:t64x64:i8";

describe("the route of a dit run", () => {
  it("tells integer GEMMs, quantize_rows and float linears apart by family and dtype", () => {
    expect(isIntegerGemm(INTEGER_GEMM_KEY)).toBe(true);
    expect(isIntegerGemm("linear:v5:i8a8:t64x64:dp4aEmu:i4:g32")).toBe(true);
    expect(isFloatLinear(INTEGER_GEMM_KEY)).toBe(false);
    expect(isFloatLinear(FLOAT_LINEAR_KEY)).toBe(true);
    expect(isIntegerGemm(FLOAT_LINEAR_KEY)).toBe(false);
    expect(isQuantizeRows(QUANTIZE_ROWS_KEY)).toBe(true);
    // Another family that only starts with the same letters is neither.
    for (const key of ["linear_gemv_parallel:v1:i8:l4", "attention_qk:v2:i8a8", "linearx:v1"]) {
      expect([isIntegerGemm(key), isFloatLinear(key), isQuantizeRows(key)]).toEqual([
        false,
        false,
        false,
      ]);
    }
  });

  it("sums each kind's dispatches over the run's rows", () => {
    expect(
      routeCounts(
        [
          { key: INTEGER_GEMM_KEY, dispatchCount: 200 },
          { key: "linear:v4:i8a8:t32x64:dp4a", dispatchCount: 45 },
          { key: QUANTIZE_ROWS_KEY, dispatchCount: 245 },
          { key: FLOAT_LINEAR_KEY, dispatchCount: 2 },
          { key: "rms_norm:v1", dispatchCount: 24 },
        ],
        "run",
      ),
    ).toEqual({ integerGemm: 245, quantizeRows: 245, floatLinear: 2 });
  });

  it("refuses a run whose diagnostics list no dispatch rather than counting it as none", () => {
    expect(() => routeCounts(undefined, "v4.1-small/i8-a8: dit run 1")).toThrow(
      "v4.1-small/i8-a8: dit run 1: the run's diagnostics list no planned dispatch",
    );
    expect(() => routeCounts([], "run")).toThrow(/no planned dispatch/);
  });
});

describe("a capture that stops the generation", () => {
  it("resolves to the captured value and swallows only its own stop", async () => {
    const value = await captureThenAbort<number>("here", async (capture) => {
      await Promise.resolve();
      capture(7);
    });
    expect(value).toBe(7);
  });

  it("passes on any other error", async () => {
    await expect(
      captureThenAbort<number>("here", () => Promise.reject(new Error("the GPU was lost"))),
    ).rejects.toThrow("the GPU was lost");
  });

  it("refuses a generation that ends without reaching the capture", async () => {
    await expect(captureThenAbort<number>("here", () => Promise.resolve())).rejects.toThrow(
      "here: the generation ended without completing a first denoise step",
    );
  });
});

const PRACTICAL_RUN: RouteCounts = { integerGemm: 245, quantizeRows: 245, floatLinear: 0 };
const REFERENCE_RUN: RouteCounts = { integerGemm: 0, quantizeRows: 0, floatLinear: 245 };
const REFERENCE_LATENT = Float32Array.of(0.5, -1, 2, 0.25, 3, -4);
const PRACTICAL_LATENT = Float32Array.of(0.5, -1.01, 2, 0.25, 3.02, -4);

const observation = (
  latent: Float32Array<ArrayBuffer>,
  run: RouteCounts,
  shape: readonly number[] = [3, 2],
): Step1Observation => ({ latent: latent.slice(), shape, dit: [run, run] });

const practicalPair = (): readonly [Step1Observation, Step1Observation] => [
  observation(PRACTICAL_LATENT, PRACTICAL_RUN),
  observation(PRACTICAL_LATENT, PRACTICAL_RUN),
];

describe("a case's verdict", () => {
  it("passes when the practical preset repeats itself, differs from the reference, stays finite and takes the integer route", () => {
    const result = caseResult("no-ref", {
      practical: practicalPair(),
      reference: observation(REFERENCE_LATENT, REFERENCE_RUN),
    });
    expect(result).toMatchObject({
      name: "no-ref",
      latentShape: [3, 2],
      practicalBitIdentical: true,
      referenceBitIdentical: false,
      nonFinite: { practical: [0, 0], reference: 0 },
      checks: {
        practicalRepeats: true,
        differsFromReference: true,
        finite: true,
        practicalIntegerRoute: true,
        referenceWithoutIntegerGemm: true,
      },
      verdict: "pass",
    });
    // The latents differ in two values as stored in f32: |f32(−1.01) + 1| = 41943·2⁻²² and
    // f32(3.02) − 3 = 2·41943·2⁻²², so ‖p − r‖ = √5·41943·2⁻²²; ‖r‖² = 0.25 + 1 + 4 + 0.0625 + 9 +
    // 16 = 485/16. relRMS = √5·41943·2⁻²² / √(485/16) = 41943 / (2²⁰·√97).
    expect(result.relRms).toBeCloseTo(0.004061380787296, 12);
    expect(result.maxAbs).toBeCloseTo(0.02, 6);
  });

  it("fails when the practical latent is the reference latent bit for bit", () => {
    const result = caseResult("no-ref", {
      practical: [
        observation(REFERENCE_LATENT, PRACTICAL_RUN),
        observation(REFERENCE_LATENT, PRACTICAL_RUN),
      ],
      reference: observation(REFERENCE_LATENT, REFERENCE_RUN),
    });
    expect(result.checks.differsFromReference).toBe(false);
    expect(result.relRms).toBe(0);
    expect(result.verdict).toBe("fail");
  });

  it("fails when the two practical runs differ", () => {
    const [first] = practicalPair();
    const result = caseResult("no-ref", {
      practical: [first, observation(REFERENCE_LATENT, PRACTICAL_RUN)],
      reference: observation(REFERENCE_LATENT, REFERENCE_RUN),
    });
    expect(result.checks.practicalRepeats).toBe(false);
    expect(result.verdict).toBe("fail");
  });

  it("fails on a non-finite latent and records no distance", () => {
    const broken = PRACTICAL_LATENT.slice();
    broken[1] = Number.NaN;
    const result = caseResult("caption", {
      practical: [observation(broken, PRACTICAL_RUN), observation(broken, PRACTICAL_RUN)],
      reference: observation(REFERENCE_LATENT, REFERENCE_RUN),
    });
    expect(result.nonFinite).toEqual({ practical: [1, 1], reference: 0 });
    expect(result).toMatchObject({ relRms: null, maxAbs: null, verdict: "fail" });
    expect(result.checks.finite).toBe(false);
  });

  it("fails when a practical dit run falls back to a float linear", () => {
    const [first, second] = practicalPair();
    const result = caseResult("no-ref", {
      practical: [first, { ...second, dit: [PRACTICAL_RUN, { ...PRACTICAL_RUN, floatLinear: 1 }] }],
      reference: observation(REFERENCE_LATENT, REFERENCE_RUN),
    });
    expect(result.checks.practicalIntegerRoute).toBe(false);
    expect(result.verdict).toBe("fail");
  });

  it("fails when a practical dit run dispatches no integer GEMM", () => {
    const [first, second] = practicalPair();
    const result = caseResult("no-ref", {
      practical: [{ ...first, dit: [{ ...PRACTICAL_RUN, integerGemm: 0 }] }, second],
      reference: observation(REFERENCE_LATENT, REFERENCE_RUN),
    });
    expect(result.checks.practicalIntegerRoute).toBe(false);
    expect(result.verdict).toBe("fail");
  });

  it("fails when the reference dispatches an integer GEMM", () => {
    const result = caseResult("no-ref", {
      practical: practicalPair(),
      reference: observation(REFERENCE_LATENT, { ...REFERENCE_RUN, integerGemm: 3 }),
    });
    expect(result.checks.referenceWithoutIntegerGemm).toBe(false);
    expect(result.verdict).toBe("fail");
  });

  it("refuses latents of different shapes", () => {
    expect(() =>
      caseResult("no-ref", {
        practical: practicalPair(),
        reference: observation(REFERENCE_LATENT, REFERENCE_RUN, [2, 3]),
      }),
    ).toThrow("Case no-ref: the latents' shapes differ ([3, 2] and [2, 3])");
  });
});

describe("the result", () => {
  const request = presetAbRequest({ model: "v4.1-small", cases: CASES, reference: "i8" });
  const distribution = {
    directory: "models/karume-irodori-v4.1-small",
    manifestSha256: "f".repeat(64),
    read: "directory" as const,
  };
  const passing = caseResult("no-ref", {
    practical: practicalPair(),
    reference: observation(REFERENCE_LATENT, REFERENCE_RUN),
  });
  const failing = caseResult("caption", {
    practical: practicalPair(),
    reference: observation(PRACTICAL_LATENT, REFERENCE_RUN),
  });

  it("passes only when every case passes", () => {
    expect(presetAbResult(presetAbData({ request, distribution, cases: [passing] })).verdict).toBe(
      "pass",
    );
    expect(
      presetAbResult(presetAbData({ request, distribution, cases: [passing, failing] })).verdict,
    ).toBe("fail");
  });

  it("states each case's distance and the parts of its verdict", () => {
    const { summary } = presetAbResult(
      presetAbData({ request, distribution, cases: [passing, failing] }),
    );
    expect(summary[0]).toBe(
      "v4.1-small: i8-a8 against i8 at the step-1 latent [3, 2], seed 1235, 3 s",
    );
    expect(summary[1]).toBe(
      `no-ref: relRMS ${passing.relRms?.toExponential(4)} · max abs ${passing.maxAbs?.toExponential(4)} · pass` +
        " (i8-a8 repeats bit for bit: yes; differs from i8: yes; non-finite values: 0, 0, 0;" +
        " i8-a8 dit integer route: yes, 2 runs × 245 integer GEMM, 245 quantize_rows, 0 float linear" +
        " then 2 runs × 245 integer GEMM, 245 quantize_rows, 0 float linear;" +
        " i8 dit without integer GEMM: yes, 2 runs × 0 integer GEMM, 0 quantize_rows, 245 float linear)",
    );
    expect(summary[2]).toMatch(/^caption: relRMS 0\.0000e\+0 · max abs 0\.0000e\+0 · fail /);
    expect(summary[2]).toContain("differs from i8: no;");
  });

  it("names the model, both presets, the seed, the duration and the format", () => {
    expect(presetAbData({ request, distribution, cases: [passing] })).toMatchObject({
      format: PRESET_AB_FORMAT,
      request: {
        mount: "irodori-v4.1",
        model: "v4.1-small",
        cases: ["no-ref", "caption"],
        practical: "i8-a8",
        reference: "i8",
        seed: SEED,
        durationSeconds: DURATION_SECONDS,
      },
      distribution,
    });
  });
});

describe("the entry's run", () => {
  /**
   * An Irodori-shaped mirror: f32, i8, i8-a8 and i8+dit4, whose default is `defaultPreset` (i8-a8
   * when it has one, as the v4.1-small mirror; the MF mirror's is i8).
   */
  const manifestOf = (
    model: string,
    presets: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
    defaultPreset = Object.hasOwn(presets, "i8-a8") ? "i8-a8" : "i8",
  ): string =>
    manifestText({
      pipeline: "irodori/1",
      models: [model],
      component: "dit",
      presets,
      weights: { f32: { dit: "f32" }, "i8+dit4": { dit: "i4" } },
      defaultPreset,
    });
  const PRESETS = { f32: {}, i8: {}, "i8-a8": { linearCompute: "a8" }, "i8+dit4": {} };

  const ROWS: Readonly<Record<string, readonly PipelineRow[]>> = {
    "i8-a8": [
      { key: INTEGER_GEMM_KEY, dispatchCount: 245 },
      { key: QUANTIZE_ROWS_KEY, dispatchCount: 245 },
      { key: "rms_norm:v1", dispatchCount: 24 },
    ],
    i8: [
      { key: FLOAT_LINEAR_KEY, dispatchCount: 245 },
      { key: "rms_norm:v1", dispatchCount: 24 },
    ],
  };

  /**
   * Devices whose pipelines run two dit forwards per step (each reporting its preset's rows, and a
   * dit-context run that is not counted), then complete steps until the callback throws. `latents`
   * gives each build's step-1 latent (by preset, in build order). `log` gets every acquire, build,
   * dispose and destroy, and the requests.
   */
  const fakeDevices = (
    log: string[],
    latents: Readonly<Record<string, readonly Float32Array<ArrayBuffer>[]>>,
  ): AcquireObservationDevice => {
    const builds = new Map<string, number>();
    return (options) => {
      log.push(`acquire${options.gpu === undefined ? "" : " with the host's GPU"}`);
      return Promise.resolve({
        pipeline: (_ref, { model, quant, onRunDiagnostics }) => {
          log.push(`build ${model}/${quant}`);
          const build = builds.get(quant) ?? 0;
          builds.set(quant, build + 1);
          const latent = latents[quant][build];
          return Promise.resolve({
            generateLatent: async (request: GenerateRequest): Promise<GeneratedLatent> => {
              log.push(
                `generate ${request.text === CASES[0].text ? "no-ref" : "caption"} seed ${request.seed} ${request.durationSeconds} s${request.caption === undefined ? "" : " with caption"}`,
              );
              await request.onEvent?.({ kind: "stage", component: "dit", at: "start" });
              onRunDiagnostics("dit-context", { lastRunPipelines: [] });
              for (let step = 1; step <= 3; step += 1) {
                onRunDiagnostics("dit", { lastRunPipelines: ROWS[quant] });
                onRunDiagnostics("dit", { lastRunPipelines: ROWS[quant] });
                await request.onEvent?.({
                  kind: "denoise-step",
                  step,
                  steps: 3,
                  t: 1 - step / 3,
                  copyLatents: () => ({ data: latent.slice(), shape: [3, 2] }),
                });
              }
              return { data: latent.slice(), frames: 3, latentDim: 2, forwards: 6 };
            },
            dispose: () => {
              log.push(`dispose ${quant}`);
              return Promise.resolve();
            },
          });
        },
        destroy: () => {
          log.push("destroy");
        },
      });
    };
  };

  const contextOf = (
    given: Readonly<Record<string, string>> = {},
    manifests: Readonly<Record<string, string>> = {
      "irodori-v4.1": manifestOf("v4.1-small", PRESETS),
      "irodori-v4.1-mf": manifestOf("v4.1-small-mf", PRESETS, "i8"),
    },
    opened: string[] = [],
    progressLines: string[] = [],
    signal = new AbortController().signal,
  ) => ({
    parameters: parseParameters(presetAb.parameters, given),
    gpuOptions: {},
    signal,
    progress: (line: string) => {
      progressLines.push(line);
    },
    openDistribution: memoryDistributions(manifests, opened),
    openInput: () => Promise.reject(new Error("the entry reads no input file")),
    openTestAsset: () => Promise.reject(new Error("the entry reads no test-asset file")),
  });

  const LATENTS = {
    "i8-a8": [PRACTICAL_LATENT, PRACTICAL_LATENT, PRACTICAL_LATENT, PRACTICAL_LATENT],
    i8: [REFERENCE_LATENT, REFERENCE_LATENT],
  };

  it("observes the reference, then the practical preset twice, one pipeline at a time, per case", async () => {
    const log: string[] = [];
    const opened: string[] = [];
    const progressLines: string[] = [];
    const result = await runIrodoriPresetAb(
      contextOf({}, undefined, opened, progressLines),
      fakeDevices(log, LATENTS),
    );
    expect(opened).toEqual(["irodori-v4.1:cached"]);
    const observationLog = (quant: string, input: string) => [
      "acquire",
      `build v4.1-small/${quant}`,
      `generate ${input} seed 1235 3 s${input === "caption" ? " with caption" : ""}`,
      `dispose ${quant}`,
      "destroy",
    ];
    expect(log).toEqual([
      ...observationLog("i8", "no-ref"),
      ...observationLog("i8-a8", "no-ref"),
      ...observationLog("i8-a8", "no-ref"),
      ...observationLog("i8", "caption"),
      ...observationLog("i8-a8", "caption"),
      ...observationLog("i8-a8", "caption"),
    ]);
    expect(progressLines).toEqual([
      "no-ref: i8 (reference)",
      "no-ref: i8-a8 (practical, 1 of 2)",
      "no-ref: i8-a8 (practical, 2 of 2)",
      "caption: i8 (reference)",
      "caption: i8-a8 (practical, 1 of 2)",
      "caption: i8-a8 (practical, 2 of 2)",
    ]);
    expect(result.verdict).toBe("pass");
    expect(result.data).toMatchObject({
      format: PRESET_AB_FORMAT,
      request: { mount: "irodori-v4.1", practical: "i8-a8", reference: "i8" },
      distribution: { directory: "models/karume-irodori-v4.1" },
      cases: [
        {
          name: "no-ref",
          latentShape: [3, 2],
          // The two dit forwards of step 1, not the dit-context run nor the later steps.
          dit: {
            practical: [
              [PRACTICAL_RUN, PRACTICAL_RUN],
              [PRACTICAL_RUN, PRACTICAL_RUN],
            ],
            reference: [REFERENCE_RUN, REFERENCE_RUN],
          },
          verdict: "pass",
        },
        { name: "caption", verdict: "pass" },
      ],
    });
  });

  it("reads the mount of the model asked for, and only the case asked for", async () => {
    const log: string[] = [];
    const opened: string[] = [];
    const result = await runIrodoriPresetAb(
      contextOf({ model: "v4.1-small-mf", case: "caption", source: "direct" }, undefined, opened),
      fakeDevices(log, LATENTS),
    );
    expect(opened).toEqual(["irodori-v4.1-mf:direct"]);
    expect(log.filter((line) => line.startsWith("build"))).toEqual([
      "build v4.1-small-mf/i8",
      "build v4.1-small-mf/i8-a8",
      "build v4.1-small-mf/i8-a8",
    ]);
    expect(result.data).toMatchObject({
      request: { model: "v4.1-small-mf", cases: ["caption"] },
      cases: [{ name: "caption" }],
    });
  });

  it("takes i8-a8 against i8 on the MF mirror, whose default preset is i8", async () => {
    const result = await runIrodoriPresetAb(
      contextOf({ model: "v4.1-small-mf", case: "no-ref" }),
      fakeDevices([], LATENTS),
    );
    expect(result.data).toMatchObject({
      request: { mount: "irodori-v4.1-mf", practical: "i8-a8", reference: "i8" },
    });
    expect(result.summary[0]).toBe(
      "v4.1-small-mf: i8-a8 against i8 at the step-1 latent [3, 2], seed 1235, 3 s",
    );
  });

  it("fails a run whose practical latent is the reference latent", async () => {
    const result = await runIrodoriPresetAb(
      contextOf(),
      fakeDevices([], {
        ...LATENTS,
        "i8-a8": Array.from({ length: 4 }, () => REFERENCE_LATENT),
      }),
    );
    expect(result.verdict).toBe("fail");
    expect(result.summary[1]).toContain("differs from i8: no;");
  });

  it("fails a run whose second practical observation differs from its first", async () => {
    const result = await runIrodoriPresetAb(
      contextOf({ case: "no-ref" }),
      fakeDevices([], { ...LATENTS, "i8-a8": [PRACTICAL_LATENT, REFERENCE_LATENT] }),
    );
    expect(result.verdict).toBe("fail");
    expect(result.data).toMatchObject({ cases: [{ checks: { practicalRepeats: false } }] });
  });

  it("refuses a mirror without a reference partner before any device is acquired", async () => {
    const log: string[] = [];
    const { i8: _partner, ...withoutPartner } = PRESETS;
    await expect(
      runIrodoriPresetAb(
        contextOf({}, { "irodori-v4.1": manifestOf("v4.1-small", withoutPartner) }),
        fakeDevices(log, LATENTS),
      ),
    ).rejects.toThrow(
      "models/karume-irodori-v4.1/karume.json: model 'v4.1-small' has 0 reference partners of 'i8-a8'",
    );
    expect(log).toEqual([]);
  });

  it("releases the pipeline and the device when an observation fails, and runs nothing after it", async () => {
    const log: string[] = [];
    const devices = fakeDevices(log, LATENTS);
    const failing: AcquireObservationDevice = async (options) => {
      const device = await devices(options);
      return {
        ...device,
        pipeline: async (ref, pipelineOptions) => {
          const pipeline = await device.pipeline(ref, pipelineOptions);
          return pipelineOptions.quant === "i8"
            ? pipeline
            : { ...pipeline, generateLatent: () => Promise.reject(new Error("the GPU was lost")) };
        },
      };
    };
    await expect(runIrodoriPresetAb(contextOf(), failing)).rejects.toThrow("the GPU was lost");
    expect(log.slice(-3)).toEqual(["build v4.1-small/i8-a8", "dispose i8-a8", "destroy"]);
    expect(log.filter((line) => line === "acquire")).toHaveLength(2);
  });

  /** `devices` whose pipelines are built by `pipeline` from the fake's own builder. */
  const replacingPipeline =
    (
      devices: AcquireObservationDevice,
      pipeline: (built: ObservationDevice["pipeline"]) => ObservationDevice["pipeline"],
    ): AcquireObservationDevice =>
    async (options) => {
      const device = await devices(options);
      return { ...device, pipeline: pipeline(device.pipeline) };
    };

  /** The log of the reference observation of `no-ref` that ends in an error after generating. */
  const failedReferenceLog = [
    "acquire",
    "build v4.1-small/i8",
    "generate no-ref seed 1235 3 s",
    "dispose i8",
    "destroy",
  ];

  it("refuses a generation that ends without a first denoise step, and releases the pipeline and the device", async () => {
    const log: string[] = [];
    const devices = replacingPipeline(
      fakeDevices(log, LATENTS),
      (build) => async (ref, options) => {
        const pipeline = await build(ref, options);
        // A generation that runs to its end without reporting a step.
        return {
          ...pipeline,
          generateLatent: ({ onEvent: _dropped, ...request }) => pipeline.generateLatent(request),
        };
      },
    );
    await expect(runIrodoriPresetAb(contextOf({ case: "no-ref" }), devices)).rejects.toThrow(
      "v4.1-small/i8, case no-ref: the generation ended without completing a first denoise step",
    );
    expect(log).toEqual(failedReferenceLog);
  });

  it("refuses a first denoise step that no dit run reported its diagnostics before, and releases the device", async () => {
    const log: string[] = [];
    const devices = replacingPipeline(
      fakeDevices(log, LATENTS),
      (build) => (ref, options) => build(ref, { ...options, onRunDiagnostics: () => {} }),
    );
    await expect(runIrodoriPresetAb(contextOf({ case: "no-ref" }), devices)).rejects.toThrow(
      "v4.1-small/i8, case no-ref: no dit run reported its diagnostics before the first step",
    );
    expect(log).toEqual(failedReferenceLog);
  });

  it("refuses a dit run whose diagnostics list no planned dispatch, and releases the device", async () => {
    const log: string[] = [];
    const devices = replacingPipeline(
      fakeDevices(log, LATENTS),
      (build) => (ref, options) =>
        build(ref, {
          ...options,
          onRunDiagnostics: (component) =>
            options.onRunDiagnostics(component, { lastRunPipelines: [] }),
        }),
    );
    await expect(runIrodoriPresetAb(contextOf({ case: "no-ref" }), devices)).rejects.toThrow(
      "v4.1-small/i8, case no-ref: dit run 1: the run's diagnostics list no planned dispatch",
    );
    expect(log).toEqual(failedReferenceLog);
  });

  it("stops at the abort and releases what it holds", async () => {
    const log: string[] = [];
    const controller = new AbortController();
    const devices = fakeDevices(log, LATENTS);
    const aborting: AcquireObservationDevice = async (options) => {
      const device = await devices(options);
      return {
        ...device,
        pipeline: async (ref, pipelineOptions) => {
          controller.abort(new Error("cancelled"));
          return device.pipeline(ref, pipelineOptions);
        },
      };
    };
    await expect(
      runIrodoriPresetAb(contextOf({}, undefined, [], [], controller.signal), aborting),
    ).rejects.toThrow("cancelled");
    expect(log.filter((line) => line.startsWith("build"))).toEqual(["build v4.1-small/i8"]);
    expect(log.slice(-2)).toEqual(["dispose i8", "destroy"]);
  });
});
