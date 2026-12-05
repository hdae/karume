// The draft-parity check on fakes (no GPU, no asset): the golden's shape checks, the pair's admission
// and release order, the per-case loop's teacher forcing, capacity, soft and per-layer inputs and
// abort, and the judgement's floors. The check against the torch drafter's goldens on real weights is
// case ⑤ of packages/e2e/tests/e2e_gemma4_qat_mirror_test.ts and the workbench's gemma4-draft-parity.

import { assert, assertEquals, assertRejects, assertThrows } from "@std/assert";
import type { OpenedContainer } from "@karume/runtime";
import { describe, it } from "vite-plus/test";

import { pleComponentOf, pleFixture } from "../../models/tests/helpers/ple-fixture.ts";
import {
  DISTINCT_FLOOR,
  distinctFloorOf,
  drafterGoldenPath,
  judgeDraftParity,
  MATCH_FLOOR,
  openDraftPair,
  parseDrafterGolden,
  runDraftCase,
} from "../mod.ts";
import {
  FAKE_GPU,
  FAKE_HIDDEN,
  FAKE_VOCAB,
  fakeConfig,
  fakeDrafterGraph,
  fakePair,
  type FakePairSpec,
  fakeStateValue,
  fakeTargetGraph,
  goldenDrafts,
  goldenFile,
  SHARED_TABLE,
} from "./helpers/fake-pair.ts";

const golden = (promptLength: number, cycles: number) =>
  parseDrafterGolden(goldenFile({ promptLength, cycles }), "case");

const openFake = async (spec: FakePairSpec, chunkLength = 4) => {
  const fake = fakePair(spec);
  const pair = await openDraftPair({
    gpu: FAKE_GPU,
    target: fake.target,
    drafter: fake.drafter,
    config: fakeConfig(chunkLength),
    session: {},
    where: "test",
  });
  return { fake, pair };
};

describe("a drafter golden", () => {
  it("lies under the test-asset root by model and case", () => {
    assertEquals(
      drafterGoldenPath("26b", "readme-recipes"),
      "goldens/gemma4-26b-qat-drafter/drafter-golden.readme-recipes.safetensors",
    );
  });

  it("reads into the prompt, the continuation, the drafts and the cycle count", () => {
    const read = golden(5, 7);
    assertEquals([...read.prompt], [1, 2, 3, 4, 5]);
    assertEquals(read.tokens.length, 10);
    assertEquals(read.cycles, 7);
    assertEquals([...read.draft.subarray(3, 6)], [203, 204, 205]);
  });

  const malformed: readonly [string, Parameters<typeof goldenFile>[1], string][] = [
    ["no draft", { draft: undefined }, "the golden has no 'draft'"],
    [
      "two draft steps",
      { draft: { shape: [4, 2], data: new Int32Array(8) } },
      "2 steps per cycle (the drafter takes 3)",
    ],
    ["a flat draft", { draft: { shape: [12], data: new Int32Array(12) } }, "not [cycles, steps]"],
    ["no cycle", { draft: { shape: [0, 3], data: new Int32Array(0) } }, "has no cycle"],
    [
      "a continuation of the wrong length",
      { tokens: { shape: [6], data: new Int32Array(6) } },
      "holds 6 ids, not cycles + steps = 7",
    ],
    ["an empty prompt", { prompt: { shape: [0], data: new Int32Array(0) } }, "'prompt' is empty"],
  ];
  it.each(malformed)("refuses %s, naming the case", (_, patch, message) => {
    const error = assertThrows(
      () => parseDrafterGolden(goldenFile({ promptLength: 3, cycles: 4 }, patch), "short-en"),
      Error,
      message,
    );
    assert(error.message.startsWith("short-en: "), error.message);
  });
});

describe("the pair", () => {
  it("builds the target with the given options and the drafter with them plus the borrowed table", async () => {
    const log: string[] = [];
    const { fake, pair } = await openFake({ log });
    assertEquals(log, ["target session", `export ${SHARED_TABLE}`, "drafter session"]);
    assertEquals(fake.sessionOptions[0], {});
    assertEquals(Object.keys(fake.sessionOptions[1]?.sharedWeights ?? {}), [SHARED_TABLE]);
    assertEquals(
      {
        capacitySymbol: pair.capacitySymbol,
        vocabSize: pair.vocabSize,
        hiddenSize: pair.hiddenSize,
        hiddenOutput: pair.hiddenOutput,
        softInputs: pair.softInputs,
        ple: pair.ple,
      },
      {
        capacitySymbol: "C",
        vocabSize: FAKE_VOCAB,
        hiddenSize: FAKE_HIDDEN,
        hiddenOutput: "hidden",
        softInputs: false,
        ple: undefined,
      },
    );
    await pair.dispose();
    assertEquals(log.slice(3), ["dispose drafter session", "dispose target session"]);
  });

  it("says whether the target graph routes rows to experts", async () => {
    const { pair: dense } = await openFake({ log: [] });
    assertEquals(dense.routedExperts, false);
    await dense.dispose();
    const { pair: routed } = await openFake({
      log: [],
      targetGraph: fakeTargetGraph({ routed: true }),
    });
    assertEquals(routed.routedExperts, true);
    await routed.dispose();
  });

  it("refuses a drafter baked against another target width before any Session is built", async () => {
    const log: string[] = [];
    const fake = fakePair({ log });
    const narrow = fakeDrafterGraph();
    const drafter = {
      ...fake.drafter,
      graph: {
        ...narrow,
        inputs: narrow.inputs.map((input) =>
          input.name === "hidden" ? { ...input, shape: [1, FAKE_HIDDEN / 2] } : input,
        ),
      },
    };
    await assertRejects(
      () =>
        openDraftPair({
          gpu: FAKE_GPU,
          target: fake.target,
          drafter,
          config: fakeConfig(),
          session: {},
          where: "test",
        }),
      Error,
      "drafter input 'hidden'",
    );
    assertEquals(log, []);
  });

  it("releases the target Session when the drafter Session cannot be built", async () => {
    const log: string[] = [];
    await assertRejects(
      () => openFake({ log, failDrafterSession: true }),
      Error,
      "the drafter Session cannot be built",
    );
    assertEquals(log, [
      "target session",
      `export ${SHARED_TABLE}`,
      "drafter session",
      "dispose target session",
    ]);
  });

  it("gathers the per-layer inputs of every run from the target container, every block resident, and releases them with the pair", async () => {
    const layers = 2;
    const dim = 4;
    const fixture = pleFixture({ tokens: FAKE_VOCAB, layers, dim, embedScale: 1, valueRows: 4 });
    const source = pleComponentOf(fixture);
    const container = {
      model: { assets: source.assets } as unknown as OpenedContainer["model"],
      asset: source.asset,
    };
    const log: string[] = [];
    // Ids inside the fixture's vocabulary of 16.
    const read = parseDrafterGolden(
      goldenFile(
        { promptLength: 6, cycles: 3 },
        { tokens: { shape: [6], data: Int32Array.of(7, 8, 9, 10, 11, 12) } },
      ),
      "case",
    );
    const { fake, pair } = await openFake({
      log,
      golden: read,
      targetGraph: fakeTargetGraph({ ple: { layers, dim } }),
      container,
    });
    const { ple } = pair;
    assert(ple !== undefined, "no PLE for a graph with per-layer inputs");
    const counts = await runDraftCase(pair, read);
    assertEquals(counts.total, 9);
    assertEquals(
      fake.targetRuns.map((run) => run.perLayerShape),
      [
        [1, 4, layers, dim],
        [1, 4, layers, dim],
        [1, 1, layers, dim],
        [1, 1, layers, dim],
      ],
    );
    await pair.dispose();
    await assertRejects(async () => {
      await ple.gather([1]);
    }, Error);
  });
});

describe("one case", () => {
  it("prefills the prompt in chunks, then teacher-forces one golden token per cycle, and every draft matches the golden's", async () => {
    const log: string[] = [];
    const read = golden(6, 5);
    const progress: number[] = [];
    const { fake, pair } = await openFake({ log, golden: read });
    const counts = await runDraftCase(pair, read, {
      onProgress: ({ cycle, cycles }) => {
        assertEquals(cycles, 5);
        progress.push(cycle);
      },
    });
    assertEquals(counts, {
      promptLength: 6,
      capacity: 11,
      cycles: 5,
      perStep: [5, 5, 5],
      total: 15,
      drafts: 15,
      mismatches: [],
      distinct: 15,
      distinctFloor: 15,
      milliseconds: counts.milliseconds,
    });
    assert(counts.milliseconds >= 0);
    // Two chunks of four rows (the second padded), then one row per cycle after the first.
    assertEquals(
      fake.targetRuns.map(({ queryLength, rows }) => [queryLength, rows]),
      [
        [4, 4],
        [2, 4],
        [1, 1],
        [1, 1],
        [1, 1],
        [1, 1],
      ],
    );
    assertEquals(
      fake.drafts.map(({ position, token, hiddenRow }) => [position, token, hiddenRow]),
      [
        [6, 100, 5],
        [7, 101, 6],
        [8, 102, 7],
        [9, 103, 8],
        [10, 104, 9],
      ],
    );
    assertEquals(progress, [0, 1, 2, 3, 4, 5]);
    assertEquals(log.slice(3), [
      "target context C=11 chunk=4",
      "drafter context chunk=1",
      "dispose drafter context",
      "dispose target context",
    ]);
  });

  it("creates the context with the chunk length as capacity when the prompt and cycles are shorter", async () => {
    const log: string[] = [];
    const read = golden(3, 2);
    const { pair } = await openFake({ log, golden: read }, 8);
    assertEquals((await runDraftCase(pair, read)).capacity, 8);
    assertEquals(log[3], "target context C=8 chunk=8");
  });

  it("feeds zero soft inputs on every run of a target that declares them", async () => {
    const read = golden(5, 2);
    const { fake, pair } = await openFake({
      log: [],
      golden: read,
      targetGraph: fakeTargetGraph({ soft: true }),
    });
    assertEquals(pair.softInputs, true);
    await runDraftCase(pair, read);
    assertEquals(
      fake.targetRuns.map((run) => run.softShape),
      [
        [1, 4, FAKE_HIDDEN],
        [1, 4, FAKE_HIDDEN],
        [1, 1, FAKE_HIDDEN],
      ],
    );
  });

  it("counts a draft that differs from the golden's at its step", async () => {
    const read = golden(4, 4);
    const matching = goldenDrafts(read);
    const { pair } = await openFake({
      log: [],
      draftFor: (input) => {
        const tokens = [...matching(input)];
        if (input.position % 2 === 0) tokens[1] = 999;
        return tokens;
      },
    });
    const counts = await runDraftCase(pair, read);
    assertEquals(counts.perStep, [4, 2, 4]);
    assertEquals(counts.total, 10);
  });

  it("records each draft that differs from the golden's, in cycle and step order", async () => {
    const read = golden(4, 4);
    const matching = goldenDrafts(read);
    const { pair } = await openFake({
      log: [],
      draftFor: (input) => {
        const tokens = [...matching(input)];
        // Cycle 1 (position 5) differs at steps 2 and 0, cycle 3 (position 7) at step 1.
        if (input.position === 5) {
          tokens[2] = 50;
          tokens[0] = 51;
        }
        if (input.position === 7) tokens[1] = 52;
        return tokens;
      },
    });
    const counts = await runDraftCase(pair, read);
    assertEquals(counts.mismatches, [
      { cycle: 1, step: 0, golden: 203, drafted: 51 },
      { cycle: 1, step: 2, golden: 205, drafted: 50 },
      { cycle: 3, step: 1, golden: 210, drafted: 52 },
    ]);
    assertEquals(counts.mismatches.length, counts.drafts - counts.total);
  });

  it("records no mismatch when every draft matches the golden's", async () => {
    const read = golden(4, 4);
    const { pair } = await openFake({ log: [], golden: read });
    const counts = await runDraftCase(pair, read);
    assertEquals(counts.total, counts.drafts);
    assertEquals(counts.mismatches, []);
  });

  it("keeps, when asked, a copy of the hidden the target handed the drafter at each cycle, row by cycle", async () => {
    const read = golden(6, 5);
    const { fake, pair } = await openFake({ log: [], golden: read });
    const counts = await runDraftCase(pair, read, { keepHidden: true });
    // Two prefill chunks: the second chunk's hidden feeds cycle 0, each later run the next cycle.
    const handed = fake.targetHiddens.slice(1);
    assertEquals(handed.length, 5);
    const expected = handed.map((row) => [...row]);
    for (const row of handed) row.fill(-5);
    const hidden = counts.hidden;
    assert(hidden !== undefined);
    assertEquals(hidden.length, 5 * FAKE_HIDDEN);
    assertEquals(
      expected.map((_, cycle) => [
        ...hidden.subarray(cycle * FAKE_HIDDEN, (cycle + 1) * FAKE_HIDDEN),
      ]),
      expected,
    );
    // Element 0 of the fake's hidden is the row it came from: the row before each cycle's position.
    assertEquals(
      expected.map((row) => row[0]),
      [5, 6, 7, 8, 9],
    );
  });

  it("carries no hidden unless asked", async () => {
    const read = golden(4, 3);
    const { pair } = await openFake({ log: [], golden: read });
    assert(!("hidden" in (await runDraftCase(pair, read))));
    assert(!("hidden" in (await runDraftCase(pair, read, { keepHidden: false }))));
  });

  it("keeps, when asked, every row of the drafter's state slots a cycle read, though the cycles outrun the sliding ring", async () => {
    const log: string[] = [];
    // T = 6 and 12 cycles: the last cycle reads rows below 17; the ring of 12 rows then holds [5, 17),
    // and cycle 0 read the sliding rows [2, 6).
    const read = golden(6, 12);
    const { pair } = await openFake({ log, golden: read });
    const counts = await runDraftCase(pair, read, { keepStates: true });
    const states = counts.states;
    assert(states !== undefined);
    assertEquals(
      states.map(({ name, dtype, sliding, rows, shape }) => ({
        name,
        dtype,
        sliding,
        rows,
        shape,
      })),
      [
        { name: "l0.k", dtype: "f32", sliding: true, rows: [2, 17], shape: [2, 15, 8] },
        { name: "l0.v", dtype: "f32", sliding: true, rows: [2, 17], shape: [2, 15, 8] },
        { name: "l1.k", dtype: "f32", sliding: false, rows: [0, 17], shape: [1, 17, 8] },
        { name: "l1.v", dtype: "f32", sliding: false, rows: [0, 17], shape: [1, 17, 8] },
      ],
    );
    for (const { name, rows, shape, bytes } of states) {
      const values: number[] = [];
      for (let head = 0; head < shape[0]; head += 1) {
        for (let row = rows[0]; row < rows[1]; row += 1) {
          for (let d = 0; d < shape[2]; d += 1) values.push(fakeStateValue(name, head, row, d));
        }
      }
      assertEquals([...new Float32Array(bytes.buffer)], values, name);
    }
    // The sliding prompt rows once the prompt is prefilled, everything else after the last cycle,
    // all before the borrowing context is released.
    assertEquals(
      log.filter((line) => line.startsWith("read state") || line.startsWith("dispose")),
      [
        "read state l0.k [2, 6)",
        "read state l0.v [2, 6)",
        "read state l0.k [6, 17)",
        "read state l0.v [6, 17)",
        "read state l1.k [0, 17)",
        "read state l1.v [0, 17)",
        "dispose drafter context",
        "dispose target context",
      ],
    );
  });

  it("with one cycle, keeps the rows the prompt left: the sliding slots' last window of them", async () => {
    const read = golden(6, 1);
    const { pair } = await openFake({ log: [], golden: read });
    const states = (await runDraftCase(pair, read, { keepStates: true })).states;
    assertEquals(
      states?.map(({ name, rows }) => [name, rows]),
      [
        ["l0.k", [2, 6]],
        ["l0.v", [2, 6]],
        ["l1.k", [0, 6]],
        ["l1.v", [0, 6]],
      ],
    );
  });

  it("carries no states unless asked", async () => {
    const log: string[] = [];
    const read = golden(4, 3);
    const { pair } = await openFake({ log, golden: read });
    assert(!("states" in (await runDraftCase(pair, read))));
    assert(!("states" in (await runDraftCase(pair, read, { keepStates: false }))));
    assertEquals(
      log.filter((line) => line.startsWith("read state")),
      [],
    );
  });

  it("stops at the next cycle once the signal is aborted, releasing the borrowing context before the lender's", async () => {
    const log: string[] = [];
    const read = golden(4, 10);
    const { fake, pair } = await openFake({ log, golden: read });
    const controller = new AbortController();
    const reason = new Error("cancelled");
    await assertRejects(
      () =>
        runDraftCase(pair, read, {
          signal: controller.signal,
          onProgress: ({ cycle }) => {
            if (cycle === 3) controller.abort(reason);
          },
        }),
      Error,
      "cancelled",
    );
    assertEquals(fake.drafts.length, 3);
    assertEquals(log.slice(-2), ["dispose drafter context", "dispose target context"]);
    await pair.dispose();
    assertEquals(log.slice(-2), ["dispose drafter session", "dispose target session"]);
  });

  it("creates no context when the signal is already aborted", async () => {
    const log: string[] = [];
    const read = golden(4, 2);
    const { pair } = await openFake({ log, golden: read });
    const controller = new AbortController();
    controller.abort(new Error("before the start"));
    await assertRejects(() => runDraftCase(pair, read, { signal: controller.signal }));
    assertEquals(log.length, 3);
  });
});

describe("the judgement", () => {
  const counts = (total: number, drafts: number, distinct = 40, distinctFloor = 32) => ({
    total,
    drafts,
    distinct,
    distinctFloor,
  });
  const UNROUTED = { routedExperts: false };
  const ROUTED = { routedExperts: true };
  // 1779 of 1800 (98.8%): under the floor, as 26B A4B's full target measures.
  const underTheFloor = [counts(593, 600), counts(593, 600), counts(593, 600)];

  it("judges the rate of a target that does not route experts", () => {
    const judgement = judgeDraftParity(underTheFloor, UNROUTED);
    assertEquals(judgement.rateJudged, true);
    assertEquals(judgement.rateHolds, false);
    assertEquals(judgement.holds, false);
  });

  it("passes a target that routes experts under the floor when its cases reach their distinct floors", () => {
    const judgement = judgeDraftParity(underTheFloor, ROUTED);
    assertEquals(judgement.matched, 1779);
    assertEquals(judgement.rate, 1779 / 1800);
    assertEquals(judgement.rateJudged, false);
    assertEquals(judgement.rateHolds, false);
    assertEquals(judgement.holds, true);
  });

  it("fails a target that routes experts with a case under its distinct floor", () => {
    const judgement = judgeDraftParity(
      [counts(600, 600), counts(600, 600, 31, 32), counts(593, 600)],
      ROUTED,
    );
    assertEquals(judgement.distinctShort, [1]);
    assertEquals(judgement.holds, false);
  });

  it("does not pass a target that routes experts without a case", () => {
    assertEquals(judgeDraftParity([], ROUTED).holds, false);
  });

  it("passes at the floor over the cases together", () => {
    const judgement = judgeDraftParity(
      [counts(600, 600), counts(588, 600), counts(594, 600)],
      UNROUTED,
    );
    assertEquals(judgement.matched, 1782);
    assertEquals(judgement.drafts, 1800);
    assertEquals(judgement.rate, MATCH_FLOOR);
    assertEquals(judgement.holds, true);
  });

  it("fails a rate under the floor, though every case is varied", () => {
    const judgement = judgeDraftParity(
      [counts(600, 600), counts(587, 600), counts(594, 600)],
      UNROUTED,
    );
    assertEquals(judgement.rateHolds, false);
    assertEquals(judgement.holds, false);
  });

  it("fails a case under its distinct floor, though every draft matches", () => {
    const judgement = judgeDraftParity([counts(600, 600), counts(600, 600, 31, 32)], UNROUTED);
    assertEquals(judgement.rateHolds, true);
    assertEquals(judgement.distinctShort, [1]);
    assertEquals(judgement.holds, false);
  });

  it("does not pass without a case", () => {
    assertEquals(judgeDraftParity([], UNROUTED), {
      matched: 0,
      drafts: 0,
      rate: 0,
      rateHolds: false,
      rateJudged: true,
      distinctShort: [],
      holds: false,
    });
  });

  it("takes 32 distinct drafts, or the golden's own count where it repeats itself", () => {
    assertEquals(DISTINCT_FLOOR, 32);
    assertEquals(distinctFloorOf({ draft: Int32Array.from({ length: 90 }, (_, i) => i) }), 32);
    assertEquals(distinctFloorOf({ draft: Int32Array.from({ length: 90 }, (_, i) => i % 21) }), 21);
  });
});
