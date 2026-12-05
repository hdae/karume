// The gemma4-draft-parity entry on fakes: the run reads the goldens, opens the two containers of
// the reference quant, builds the pair on one device and runs every case through
// @karume/gemma4-drafter-check (whose own tests cover the loop and the floors); this file covers
// what the entry adds — the order of the work, the record, the verdict, the refusals and the release
// order when a run is cancelled.

import type { GpuContext } from "@karume/runtime";
import { ParameterError, parseParameters } from "@karume/sweep-app-support/parameters";
import { describe, expect, it } from "vite-plus/test";

import {
  FAKE_HIDDEN,
  fakePair,
  fakeStateValue,
  fakeTargetGraph,
  type FakePairSpec,
  goldenDrafts,
  goldenFile,
} from "../../../packages/gemma4-drafter-check/tests/helpers/fake-pair.ts";
import { parseDrafterGolden } from "@karume/gemma4-drafter-check";
import draftParity from "../src/entries/local/gemma4-draft-parity.ts";
import type { OpenTestAsset, RunContext } from "../src/entry.ts";
import { DRAFT_PARITY_FORMAT } from "../src/gemma4-draft-parity/record.ts";
import { type DraftParityHost, runGemma4DraftParity } from "../src/gemma4-draft-parity/run.ts";
import { QAT_WITH_DRAFTERS, gemmaBenchManifestText } from "./helpers/gemma4-bench-manifests.ts";
import { hex, memoryDistributions } from "./helpers/session-ab-manifests.ts";

const REVISION = "c".repeat(40);
const CASES = ["short-en", "readme-recipes", "readme-exporter"] as const;

/** The golden every case reads (one shape for the three, so one fake drafter answers them all). */
const GOLDEN = goldenFile({ promptLength: 5, cycles: 40 });

/** A test-asset root in memory: path → bytes. */
const memoryTestAssets =
  (files: ReadonlyMap<string, Uint8Array<ArrayBuffer>>, reads: string[]): OpenTestAsset =>
  (path) => {
    reads.push(path);
    const bytes = files.get(path);
    if (bytes === undefined) {
      return Promise.reject(
        new Error(
          `test-asset file outputs/test-assets/${path} is missing — fetch the test assets: node tools/test-assets/fetch.ts`,
        ),
      );
    }
    return Promise.resolve({
      file: {
        size: bytes.byteLength,
        read: (offset, length) => Promise.resolve(bytes.slice(offset, offset + length)),
      },
      facts: {
        path: `outputs/test-assets/${path}`,
        size: bytes.byteLength,
        read: "directory",
        datasetRevision: REVISION,
      },
    });
  };

const goldensOf = (
  model: string,
  bytes: Uint8Array<ArrayBuffer> = GOLDEN,
): ReadonlyMap<string, Uint8Array<ArrayBuffer>> =>
  new Map(
    CASES.map((name) => [
      `goldens/gemma4-${model}-qat-drafter/drafter-golden.${name}.safetensors`,
      bytes,
    ]),
  );

type Harness = {
  readonly log: string[];
  readonly lines: string[];
  readonly reads: string[];
  readonly opened: string[];
  readonly host: DraftParityHost;
  readonly context: RunContext;
  /** The Session options each build received, target first. */
  readonly sessionOptions: unknown[];
  /** Every hidden the fake target returned, in run order (all cases). */
  readonly targetHiddens: () => readonly Float32Array<ArrayBuffer>[];
};

const harness = (
  options: {
    readonly given?: Readonly<Record<string, string>>;
    readonly manifest?: string;
    readonly files?: ReadonlyMap<string, Uint8Array<ArrayBuffer>>;
    readonly pair?: Omit<FakePairSpec, "log">;
    readonly signal?: AbortSignal;
    readonly onLine?: (line: string) => void;
  } = {},
): Harness => {
  const log: string[] = [];
  const lines: string[] = [];
  const reads: string[] = [];
  const opened: string[] = [];
  const sessionOptions: unknown[] = [];
  const fakes: ReturnType<typeof fakePair>[] = [];
  const golden = parseDrafterGolden(GOLDEN, "golden");
  const host: DraftParityHost = {
    acquireDevice: (gpuOptions) => {
      log.push(`acquire ${JSON.stringify(gpuOptions)}`);
      return Promise.resolve({
        destroy: () => {
          log.push("destroy device");
        },
      } as unknown as GpuContext);
    },
    openComponents: (_loaded, model, quant, _signal, onProgress) => {
      log.push(`open ${model} / ${quant}`);
      onProgress("model", {
        phase: "downloading",
        path: "26b/model.krm",
        loaded: 1048576,
        total: 2097152,
        fileLoaded: 1048576,
        fileTotal: 2097152,
      });
      const fake = fakePair({ log, golden, ...options.pair });
      fakes.push(fake);
      return Promise.resolve({
        target: {
          ...fake.target,
          createContainerSession: (gpu, sessionOptionsGiven) => {
            sessionOptions.push(sessionOptionsGiven);
            return fake.target.createContainerSession(gpu, sessionOptionsGiven);
          },
        },
        drafter: {
          ...fake.drafter,
          createContainerSession: (gpu, sessionOptionsGiven) => {
            sessionOptions.push(sessionOptionsGiven);
            return fake.drafter.createContainerSession(gpu, sessionOptionsGiven);
          },
        },
        part0Sha256: { model: hex("a"), drafter: hex("b") },
      });
    },
  };
  const context: RunContext = {
    parameters: parseParameters(draftParity.parameters, options.given ?? {}),
    gpuOptions: {},
    signal: options.signal ?? new AbortController().signal,
    progress: (line) => {
      lines.push(line);
      options.onLine?.(line);
    },
    openDistribution: memoryDistributions(
      { "gemma4-qat": options.manifest ?? QAT_WITH_DRAFTERS },
      opened,
    ),
    openInput: () => Promise.reject(new Error("the entry reads no input file")),
    openTestAsset: memoryTestAssets(options.files ?? goldensOf("26b"), reads),
  };
  return {
    log,
    lines,
    reads,
    opened,
    host,
    context,
    sessionOptions,
    targetHiddens: () => fakes.flatMap((fake) => fake.targetHiddens),
  };
};

describe("the gemma4-draft-parity entry", () => {
  it("declares 26b, all three cases, f32 full states, no hidden states, no state slots and the cached route as its defaults", () => {
    expect(draftParity.id).toBe("gemma4-draft-parity");
    expect(parseParameters(draftParity.parameters, {})).toEqual({
      model: "26b",
      cases: [...CASES],
      fullStateStorage: "f32",
      recordHidden: false,
      recordStates: false,
      source: "cached",
    });
  });

  it("reads the goldens, then opens the reference quant's containers, builds the pair on one device and runs every case; the record is the e2e's configuration", async () => {
    const run = harness();
    const result = await runGemma4DraftParity(run.context, run.host);

    expect(run.opened).toEqual(["gemma4-qat:cached"]);
    expect(run.reads).toEqual(
      CASES.map((name) => `goldens/gemma4-26b-qat-drafter/drafter-golden.${name}.safetensors`),
    );
    const contexts = ["target context C=768 chunk=768", "drafter context chunk=1"];
    const released = ["dispose drafter context", "dispose target context"];
    expect(run.log).toEqual([
      "open 26b / i4",
      "acquire {}",
      "target session",
      "export model.lm_head.weight",
      "drafter session",
      ...contexts,
      ...released,
      ...contexts,
      ...released,
      ...contexts,
      ...released,
      "dispose drafter session",
      "dispose target session",
      "destroy device",
    ]);
    expect(run.sessionOptions[0]).toEqual({});
    expect(Object.keys(run.sessionOptions[1] as object)).toEqual(["sharedWeights"]);

    expect(result.verdict).toBe("pass");
    expect(result.summary).toEqual([
      "26b / i4: the e2e's configuration (3 of 3 cases, f32 full states) — drafts against the torch drafter's goldens, floor 99%",
      ...CASES.map(
        (name) =>
          `${name}: T=5 · capacity 768 · match 120/120 (per step 100.0% / 100.0% / 100.0%) · distinct 120 (floor 32) · ${(
            result.data as { cases: { milliseconds: number }[] }
          ).cases[CASES.indexOf(name)]?.milliseconds.toFixed(0)} ms`,
      ),
      "total: 360/360 = 100.00% · pass",
    ]);
    expect(result.data).toMatchObject({
      format: DRAFT_PARITY_FORMAT,
      request: {
        mount: "gemma4-qat",
        model: "26b",
        quant: "i4",
        cases: [...CASES],
        fullStateStorage: "f32",
        session: {},
      },
      e2eConfiguration: true,
      distribution: { directory: "models/karume-gemma4-qat", read: "directory" },
      containers: { model: hex("a"), drafter: hex("b") },
      cases: CASES.map((name) => ({
        name,
        golden: {
          path: `outputs/test-assets/goldens/gemma4-26b-qat-drafter/drafter-golden.${name}.safetensors`,
          size: GOLDEN.byteLength,
          read: "directory",
          datasetRevision: REVISION,
        },
        promptLength: 5,
        capacity: 768,
        cycles: 40,
        perStep: [40, 40, 40],
        total: 120,
        drafts: 120,
        distinct: 120,
        distinctFloor: 32,
        distinctHolds: true,
      })),
      total: { matched: 360, drafts: 360, rate: 1, floor: 0.99 },
    });
    const cases = (result.data as { cases: { golden: { sha256: string } }[] }).cases;
    expect(cases.map(({ golden }) => golden.sha256)).toEqual(
      [...Array(3)].map(() => cases[0]?.golden.sha256),
    );
    expect(cases[0]?.golden.sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(run.lines).toEqual(
      expect.arrayContaining([
        "reading the short-en golden",
        "fetching the model component · 1 / 2 MiB",
        "building the model and drafter Sessions of 26b / i4",
        "short-en: prefilling 5 prompt rows",
        "short-en: cycle 0 / 40",
        "short-en: cycle 20 / 40",
        "short-en: cycle 40 / 40",
        "readme-exporter: cycle 40 / 40",
      ]),
    );
    expect(run.lines.filter((line) => line.startsWith("short-en: cycle"))).toHaveLength(3);
  });

  it("with f16 full states and one case, both Sessions take fullStateStorage f16 and the record says it is not the e2e's configuration", async () => {
    const run = harness({
      given: { model: "e2b", cases: "readme-recipes", fullStateStorage: "f16" },
      files: goldensOf("e2b"),
    });
    const result = await runGemma4DraftParity(run.context, run.host);
    expect(run.sessionOptions[0]).toEqual({ fullStateStorage: "f16" });
    expect(run.sessionOptions[1]).toMatchObject({ fullStateStorage: "f16" });
    expect(result.verdict).toBe("pass");
    expect(result.summary?.[0]).toBe(
      "e2b / i4: not the e2e's configuration (1 of 3 cases, f16 full states) — drafts against the torch drafter's goldens, floor 99%",
    );
    expect(result.data).toMatchObject({
      request: { model: "e2b", cases: ["readme-recipes"], session: { fullStateStorage: "f16" } },
      e2eConfiguration: false,
    });
  });

  it("fails a rate under the floor", async () => {
    const golden = parseDrafterGolden(GOLDEN, "golden");
    const matching = goldenDrafts(golden);
    const run = harness({
      pair: {
        // The third step of every fourth cycle differs: 10 of 120 drafts per case.
        draftFor: (input) => {
          const tokens = [...matching(input)];
          if ((input.position - 5) % 4 === 0) tokens[2] = -7;
          return tokens;
        },
      },
    });
    const result = await runGemma4DraftParity(run.context, run.host);
    expect(result.verdict).toBe("fail");
    expect(result.summary?.at(-1)).toBe("total: 330/360 = 91.67% · fail (under the 99% floor)");
  });

  it("records that the rate of a target that does not route experts is judged", async () => {
    const run = harness();
    const result = await runGemma4DraftParity(run.context, run.host);
    expect(result.data).toMatchObject({
      routedExperts: false,
      total: { floor: 0.99, rateJudged: true },
    });
  });

  it("records the rate of a target that routes experts as a measurement, and passes it under the floor when every case reaches its distinct floor", async () => {
    const golden = parseDrafterGolden(GOLDEN, "golden");
    const matching = goldenDrafts(golden);
    const run = harness({
      pair: {
        targetGraph: fakeTargetGraph({ routed: true }),
        // The third step of every fourth cycle differs: 10 of 120 drafts per case.
        draftFor: (input) => {
          const tokens = [...matching(input)];
          if ((input.position - 5) % 4 === 0) tokens[2] = -7;
          return tokens;
        },
      },
    });
    const result = await runGemma4DraftParity(run.context, run.host);
    expect(result.verdict).toBe("pass");
    expect(result.data).toMatchObject({
      format: DRAFT_PARITY_FORMAT,
      routedExperts: true,
      total: { matched: 330, drafts: 360, floor: 0.99, rateJudged: false },
    });
    expect(result.summary?.[0]).toBe(
      "26b / i4: the e2e's configuration (3 of 3 cases, f32 full states) — drafts against the torch drafter's goldens, a measurement, not held to the 99% floor: the target routes experts",
    );
    expect(result.summary?.at(-1)).toBe(
      "total: 330/360 = 91.67% (a measurement, not held to the 99% floor: the target routes experts) · pass",
    );
  });

  it("fails a target that routes experts with a case under its distinct floor", async () => {
    // 1,100 cycles of id 0 with 32 other ids among them: a drafter that emits 0 throughout holds one
    // distinct id, under the floor of 32.
    const draft = Array.from({ length: 3300 }, (_, index) =>
      index % 100 === 0 && index / 100 < 32 ? index / 100 + 1 : 0,
    );
    const stuck = goldenFile({ promptLength: 5, cycles: 1100, draft });
    const run = harness({
      given: { cases: "short-en" },
      files: goldensOf("26b", stuck),
      pair: { targetGraph: fakeTargetGraph({ routed: true }), draftFor: () => [0, 0, 0] },
    });
    const result = await runGemma4DraftParity(run.context, run.host);
    expect(result.verdict).toBe("fail");
    expect(result.summary?.at(-1)).toBe(
      "total: 3268/3300 = 99.03% (a measurement, not held to the 99% floor: the target routes experts) · fail (short-en under its distinct floor)",
    );
  });

  it("records each mismatching draft per case, and the summary lists a case's mismatches only when it has some", async () => {
    const golden = parseDrafterGolden(GOLDEN, "golden");
    const matching = goldenDrafts(golden);
    // The second case (drafts 40..79) differs at step 0 of eight cycles and at step 2 of cycle 5.
    const differing = new Set([2, 5, 9, 14, 20, 27, 33, 38]);
    let drafted = 0;
    const run = harness({
      pair: {
        draftFor: (input) => {
          const tokens = [...matching(input)];
          const cycle = input.position - 5;
          if (Math.floor(drafted / 40) === 1 && differing.has(cycle)) {
            tokens[0] = 7;
            if (cycle === 5) tokens[2] = 7;
          }
          drafted += 1;
          return tokens;
        },
      },
    });
    const result = await runGemma4DraftParity(run.context, run.host);
    const at = (cycle: number, step: number) => ({
      cycle,
      step,
      golden: 200 + 3 * cycle + step,
      drafted: 7,
    });
    expect(
      (result.data as { cases: { mismatches: unknown[] }[] }).cases.map(
        ({ mismatches }) => mismatches,
      ),
    ).toEqual([
      [],
      [
        at(2, 0),
        at(5, 0),
        at(5, 2),
        at(9, 0),
        at(14, 0),
        at(20, 0),
        at(27, 0),
        at(33, 0),
        at(38, 0),
      ],
      [],
    ]);
    const summary = result.summary ?? [];
    expect(summary.map((line) => line.split(":")[0])).toEqual([
      "26b / i4",
      "short-en",
      "readme-recipes",
      "readme-recipes",
      "readme-exporter",
      "total",
    ]);
    expect(summary[3]).toBe(
      "readme-recipes: mismatches in 8 of 40 cycles (first 2, last 38) · 2.0 206→7, 5.0 215→7, 5.2 217→7, 9.0 227→7, 14.0 242→7, 20.0 260→7, 27.0 281→7, 33.0 299→7",
    );
  });

  it("with recordHidden, records per case the hidden the drafter was given at each cycle as base64 little-endian f32 rows, and the summary gives their shape", async () => {
    const run = harness({ given: { recordHidden: "true" } });
    const result = await runGemma4DraftParity(run.context, run.host);
    const data = result.data as {
      request: { recordHidden: boolean };
      cases: { hidden?: { dtype: string; shape: number[]; base64: string } }[];
    };
    expect(data.request.recordHidden).toBe(true);
    // One prefill chunk per case (T=5 under the chunk of 768), then one run per later cycle: the
    // target's 40 hiddens of a case are its 40 cycles' rows.
    const handed = run.targetHiddens();
    expect(handed).toHaveLength(3 * 40);
    data.cases.forEach((recorded, index) => {
      const rows = handed.slice(index * 40, (index + 1) * 40);
      const expected = new DataView(new ArrayBuffer(40 * FAKE_HIDDEN * 4));
      rows
        .flatMap((row) => [...row])
        .forEach((value, at) => {
          expected.setFloat32(at * 4, value, true);
        });
      expect(recorded.hidden?.dtype).toBe("f32");
      expect(recorded.hidden?.shape).toEqual([40, FAKE_HIDDEN]);
      const decoded = Uint8Array.from(atob(recorded.hidden?.base64 ?? ""), (char) =>
        char.charCodeAt(0),
      );
      expect(decoded).toEqual(new Uint8Array(expected.buffer));
    });
    expect(result.verdict).toBe("pass");
    expect(result.summary?.at(-2)).toBe(
      `hidden states recorded: short-en [40, ${FAKE_HIDDEN}] · readme-recipes [40, ${FAKE_HIDDEN}] · readme-exporter [40, ${FAKE_HIDDEN}]`,
    );
    expect(result.summary).toHaveLength(6);
  });

  it("with recordHidden, a long case's hidden states decode whole, every row in cycle order", async () => {
    const cycles = 1000;
    const run = harness({
      given: { cases: "short-en", recordHidden: "true" },
      files: goldensOf("26b", goldenFile({ promptLength: 5, cycles })),
      pair: { draftFor: () => [0, 0, 0] },
    });
    const result = await runGemma4DraftParity(run.context, run.host);
    const hidden = (result.data as { cases: { hidden?: { shape: number[]; base64: string } }[] })
      .cases[0]?.hidden;
    expect(hidden?.shape).toEqual([cycles, FAKE_HIDDEN]);
    const bytes = Uint8Array.from(atob(hidden?.base64 ?? ""), (char) => char.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    // The fake target's hidden carries its row (element 0): cycle c's is row T - 1 + c.
    const rows = Array.from({ length: cycles }, (_, cycle) =>
      view.getFloat32(cycle * FAKE_HIDDEN * 4, true),
    );
    expect(rows).toEqual(Array.from({ length: cycles }, (_, cycle) => 4 + cycle));
    expect(bytes.byteLength).toBe(cycles * FAKE_HIDDEN * 4);
  });

  it("without recordHidden, records the parameter as off and no case carries hidden states", async () => {
    const run = harness();
    const result = await runGemma4DraftParity(run.context, run.host);
    const data = result.data as { request: { recordHidden: boolean }; cases: object[] };
    expect(data.request.recordHidden).toBe(false);
    expect(data.cases.filter((recorded) => "hidden" in recorded)).toEqual([]);
    expect(result.summary?.some((line) => line.startsWith("hidden states"))).toBe(false);
  });

  it("with recordStates and one case, records the drafter's state slots, every row a cycle read, as stored in base64, and the summary gives their shape and dtype", async () => {
    // T = 5 and 10 cycles: the cycles read the full slots' rows [0, 14) and the sliding slots' (window
    // 4) rows [1, 14).
    const run = harness({
      given: { cases: "readme-recipes", fullStateStorage: "f16", recordStates: "true" },
      files: goldensOf("26b", goldenFile({ promptLength: 5, cycles: 10 })),
    });
    const result = await runGemma4DraftParity(run.context, run.host);
    const data = result.data as {
      request: { recordStates: boolean };
      cases: {
        states?: {
          name: string;
          dtype: "f32" | "f16";
          sliding: boolean;
          rows: number[];
          shape: number[];
          base64: string;
        }[];
      }[];
    };
    expect(data.request.recordStates).toBe(true);
    const states = data.cases[0]?.states ?? [];
    expect(
      states.map(({ name, dtype, sliding, rows, shape }) => ({
        name,
        dtype,
        sliding,
        rows,
        shape,
      })),
    ).toEqual([
      { name: "l0.k", dtype: "f32", sliding: true, rows: [1, 14], shape: [2, 13, 8] },
      { name: "l0.v", dtype: "f32", sliding: true, rows: [1, 14], shape: [2, 13, 8] },
      { name: "l1.k", dtype: "f16", sliding: false, rows: [0, 14], shape: [1, 14, 8] },
      { name: "l1.v", dtype: "f16", sliding: false, rows: [0, 14], shape: [1, 14, 8] },
    ]);
    for (const { name, dtype, rows, shape, base64 } of states) {
      const values: number[] = [];
      for (let head = 0; head < (shape[0] ?? 0); head += 1) {
        for (let row = rows[0] ?? 0; row < (rows[1] ?? 0); row += 1) {
          for (let d = 0; d < (shape[2] ?? 0); d += 1)
            values.push(fakeStateValue(name, head, row, d));
        }
      }
      const expected =
        dtype === "f16"
          ? new Float16Array(new ArrayBuffer(values.length * 2))
          : new Float32Array(new ArrayBuffer(values.length * 4));
      expected.set(values);
      const decoded = Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
      expect(decoded).toEqual(new Uint8Array(expected.buffer));
    }
    expect(result.summary?.at(-2)).toBe(
      "state slots recorded: readme-recipes: l0.k [2, 13, 8] f32 · l0.v [2, 13, 8] f32 · l1.k [1, 14, 8] f16 · l1.v [1, 14, 8] f16",
    );
    expect(result.verdict).toBe("pass");
  });

  it("refuses recordStates with more than one case before anything is opened", async () => {
    const run = harness({ given: { cases: "short-en,readme-recipes", recordStates: "true" } });
    await expect(runGemma4DraftParity(run.context, run.host)).rejects.toThrow(
      "Parameter recordStates: the state slots of one case take most of the 64 MiB record limit (26B's longest case fits it only with f16 full states); run one case at a time (2 were chosen)",
    );
    expect(run.opened).toEqual([]);
    expect(run.reads).toEqual([]);
    expect(run.log).toEqual([]);
  });

  it("without recordStates, records the parameter as off, reads no state slot and no case carries them", async () => {
    const run = harness();
    const result = await runGemma4DraftParity(run.context, run.host);
    const data = result.data as { request: { recordStates: boolean }; cases: object[] };
    expect(data.request.recordStates).toBe(false);
    expect(data.cases.filter((recorded) => "states" in recorded)).toEqual([]);
    expect(run.log.filter((line) => line.startsWith("read state"))).toEqual([]);
    expect(result.summary?.some((line) => line.startsWith("state slots"))).toBe(false);
  });

  it("fails a case whose drafts are stuck under the distinct floor, though the rate holds", async () => {
    // 1,100 cycles of id 0 with 32 other ids among them: a drafter that emits 0 throughout matches
    // 3,268 of 3,300 (99.03%) and holds one distinct id, under the floor of 32.
    const draft = Array.from({ length: 3300 }, (_, index) =>
      index % 100 === 0 && index / 100 < 32 ? index / 100 + 1 : 0,
    );
    const stuck = goldenFile({ promptLength: 5, cycles: 1100, draft });
    const run = harness({
      given: { cases: "short-en" },
      files: goldensOf("26b", stuck),
      pair: { draftFor: () => [0, 0, 0] },
    });
    const result = await runGemma4DraftParity(run.context, run.host);
    expect(result.verdict).toBe("fail");
    expect(result.data).toMatchObject({
      cases: [{ total: 3268, drafts: 3300, distinct: 1, distinctFloor: 32, distinctHolds: false }],
    });
    expect(result.summary?.at(-1)).toBe(
      "total: 3268/3300 = 99.03% · fail (short-en under its distinct floor)",
    );
  });

  it("releases the borrowing context, the lender's, the drafter Session, the target Session and the device, in that order, when the run is cancelled", async () => {
    const controller = new AbortController();
    const reason = new Error("cancelled by the person");
    const run = harness({
      signal: controller.signal,
      onLine: (line) => {
        if (line === "readme-recipes: cycle 20 / 40") controller.abort(reason);
      },
    });
    await expect(runGemma4DraftParity(run.context, run.host)).rejects.toThrow(
      "cancelled by the person",
    );
    expect(run.log.slice(-5)).toEqual([
      "dispose drafter context",
      "dispose target context",
      "dispose drafter session",
      "dispose target session",
      "destroy device",
    ]);
    expect(run.log.filter((line) => line.startsWith("target context"))).toHaveLength(2);
  });

  it("refuses a default quant with a session, naming the manifest, before reading a golden or acquiring a device", async () => {
    const run = harness({
      manifest: gemmaBenchManifestText({
        models: ["26b"],
        presets: { i4: {}, "i4-fast": { numerics: { level: "reorder" } } },
        defaultPreset: "i4-fast",
        drafters: ["26b"],
      }),
    });
    await expect(runGemma4DraftParity(run.context, run.host)).rejects.toThrow(
      `models/karume-gemma4-qat/karume.json: 26b's default quant 'i4-fast' declares the session {"numerics":{"level":"reorder"}} — the draft-parity check runs the reference quant, whose session is empty`,
    );
    expect(run.reads).toEqual([]);
    expect(run.log).toEqual([]);
  });

  it("refuses a model whose default quant names no drafter", async () => {
    const run = harness({
      manifest: gemmaBenchManifestText({
        models: ["26b"],
        presets: { i4: {} },
        defaultPreset: "i4",
      }),
    });
    await expect(runGemma4DraftParity(run.context, run.host)).rejects.toThrow(
      "models/karume-gemma4-qat/karume.json: 26b's default quant 'i4' names no 'drafter' weights",
    );
  });

  it("fails on a missing golden before any container is opened, naming the path and the fetch command", async () => {
    const run = harness({ files: new Map() });
    await expect(runGemma4DraftParity(run.context, run.host)).rejects.toThrow(
      "test-asset file outputs/test-assets/goldens/gemma4-26b-qat-drafter/drafter-golden.short-en.safetensors is missing — fetch the test assets: node tools/test-assets/fetch.ts",
    );
    expect(run.log).toEqual([]);
  });

  it("fails on a malformed golden naming its path, before any container is opened", async () => {
    const malformed = goldenFile(
      { promptLength: 5, cycles: 4 },
      { draft: { shape: [6, 2], data: new Int32Array(12) } },
    );
    const run = harness({ files: goldensOf("26b", malformed) });
    await expect(runGemma4DraftParity(run.context, run.host)).rejects.toThrow(
      "outputs/test-assets/goldens/gemma4-26b-qat-drafter/drafter-golden.short-en.safetensors: golden 'draft' has 2 steps per cycle (the drafter takes 3)",
    );
    expect(run.log).toEqual([]);
  });

  it("refuses a run with no case", async () => {
    const run = harness({ given: { cases: "" } });
    await expect(runGemma4DraftParity(run.context, run.host)).rejects.toThrow(ParameterError);
    expect(run.opened).toEqual([]);
  });
});
