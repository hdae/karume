// The derivation of the grid-fill rule's two integers from grid records (`deriveGemmGrid` —
// src/tune/gemm-grid-derive.ts), on hand-built records (tests/helpers/grid-records.ts). No GPU.
//
// 1. Replaying the recon of 2026-11-28 (its interleaved medians of the ladder on the grid cases,
//    against `nvidia-ampere`'s tiles) adopts (256, 48), the pair the recon fitted on all 125 shapes.
// 2. The rule's parts each refuse: a ladder row not identical to the default refuses its tile (and
//    so every pair that picks it there), a tile slower than today beyond the bar refuses the pairs
//    that pick it, a weighted gain below the threshold refuses every pair; one record that is not
//    steady is no evidence, two are.
// 3. A ladder step takes a skeleton form only where the records time it on every case whose kernel
//    takes it, it wrote the default's words, is slower than the plain tile in no reading and has
//    the largest geometric-mean gain of at least the total's threshold (×1.05 — a form at ×1.01 is
//    not taken, one at the bar is); records of the five tiles alone leave every step
//    plain. The plain ladder is always a candidate: a form within its bar against the plain tile,
//    on a case where the plain tile is within its bar against today's, can refuse every pair over
//    the ladder with the form, and the plain ladder is written. A table's tile is read as the
//    case's kernel runs it (with its form, or plain on the scalar bmm), and a tile off the ladder
//    from its own row.
// 4. Records that do not stand for the current runtime or for the table's device are refused.
//
// Fault injection (recorded 2026-11-28): with the identity check of a case's tile removed from
// `caseOutcome`, the first case of part 2 adopts a field where it must carry none.

import { assert, assertEquals, assertStringIncludes, assertThrows } from "@std/assert";
import { describe, it } from "vite-plus/test";
import { DEFAULT_GEOMETRY_PROFILE, type GeometryProfile } from "../src/kernels/geometry-profile.ts";
import { NVIDIA_AMPERE } from "../src/kernels/geometry-profiles/nvidia-ampere.ts";
import { GEMM_GRID_LADDER, GEMM_GRID_MAX_PADDING, GEMM_GRID_MIN_K } from "../src/tune/gemm-grid.ts";
import { deriveGemmGrid, type GemmGridInput } from "../src/tune/gemm-grid-derive.ts";
import {
  GRID_ADAPTER,
  gridRecord,
  type GridRecordOptions,
  RECON_GRID_TIMES,
  UNSTEADY_ROUNDS,
} from "./helpers/grid-records.ts";

/**
 * `nvidia-ampere` as the table the recon measured against — its M buckets, without the grid-fill
 * rule it carries since (derived from this machine's grid records) —, its provenance's adapter the
 * records'.
 */
const FAMILIES = NVIDIA_AMPERE.provenance?.families ?? {};
const { gemmGrid: _derivedSince, ...BUCKETS_ONLY } = NVIDIA_AMPERE;

const TABLE: GeometryProfile = {
  ...BUCKETS_ONLY,
  provenance: { adapter: GRID_ADAPTER, families: FAMILIES },
};

const pairNameOf = (pair: { largestMinWorkgroups: number; minWorkgroups: number }): string =>
  `(${pair.largestMinWorkgroups}, ${pair.minWorkgroups})`;

const input = (options: GridRecordOptions = {}, name = "a"): GemmGridInput => ({
  report: gridRecord(options),
  path: `grid-${name}.json`,
  sha256: name,
});

describe("replaying the recon's grid measurements", () => {
  it("adopts (256, 48) over the code's ladder, K floor and padding bound", () => {
    const derivation = deriveGemmGrid([input()], { table: TABLE });
    assertEquals(derivation.gemmGrid, {
      ladder: GEMM_GRID_LADDER,
      keepLargest: { minWorkgroups: 256, minK: GEMM_GRID_MIN_K },
      minWorkgroups: 48,
      maxPadding: GEMM_GRID_MAX_PADDING,
    });
    assertEquals(derivation.pairs.length, 35);
    assertStringIncludes(derivation.verdicts[0], "adopted (256, 48)");
    // The shown pair is the chosen one, with a ratio per case
    assertEquals(derivation.shown?.largestMinWorkgroups, 256);
    assertEquals(derivation.shown?.cases.length, Object.keys(RECON_GRID_TIMES).length);
    const weighted = derivation.shown?.weightedTime ?? 1;
    assert(weighted < 1 / 1.05, `weighted time ${weighted}`);
  });

  it("states the record's class and that a steady record is evidence alone", () => {
    const [record] = deriveGemmGrid([input()], { table: TABLE }).records;
    assertEquals(record.steadiness.class, "steady");
    assertEquals(record.reading, "one-record");
  });
});

describe("the rule's parts", () => {
  it("refuses a tile not identical to the default in a case, and every pair that picks it there", () => {
    // depth-anything fc2: every pair picks 64 × 64 (33 workgroups of 128 × 128)
    const derivation = deriveGemmGrid(
      [
        input({
          identical: (caseId, step) =>
            !(caseId === "grid-linear-m1370-n384-k1536-wf32" && step === 1),
        }),
      ],
      { table: TABLE },
    );
    assertEquals(derivation.gemmGrid, undefined);
    assert(derivation.pairs.every((pair) => !pair.qualifies));
    assertStringIncludes(
      derivation.pairs[0].reason ?? "",
      "reg64x64r4x4w16 is not identical to the default in grid-a.json",
    );
    assertStringIncludes(derivation.verdicts[0], "carries no field");
  });

  it("refuses a pair whose tile is slower than today's beyond the bar, and keeps the pairs that do not pick it", () => {
    // Gemma 4 E2B's gate / up at N 6,144: 288 workgroups of 128 × 128 — a pair with a largest
    // threshold above 288 steps down to 64 × 64; make that tile ×1.10 slower than today's 128 × 128
    const caseId = "grid-linear-m768-n6144-k1536-wbf16";
    const times = RECON_GRID_TIMES[caseId];
    const derivation = deriveGemmGrid(
      [
        input({
          timeOf: (id, step) =>
            id === caseId && step === 1 ? times[0] * 1.1 : (RECON_GRID_TIMES[id] ?? [])[step],
        }),
      ],
      { table: TABLE },
    );
    const at = (largest: number, smaller: number) =>
      derivation.pairs.find(
        (pair) => pair.largestMinWorkgroups === largest && pair.minWorkgroups === smaller,
      );
    assertEquals(at(320, 48)?.qualifies, false);
    assertStringIncludes(
      at(320, 48)?.reason ?? "",
      `${caseId}: reg64x64r4x4w16 is slower than today's`,
    );
    assertEquals(at(256, 48)?.qualifies, true);
    assertEquals(derivation.gemmGrid?.keepLargest.minWorkgroups, 256);
  });

  it("refuses every pair when the weighted gain is below the threshold", () => {
    const derivation = deriveGemmGrid([input()], { table: TABLE, minSpeedup: 1.5 });
    assertEquals(derivation.gemmGrid, undefined);
    assertStringIncludes(
      derivation.pairs.find(
        (pair) =>
          pair.weightedTime !== undefined && pair.reason?.includes("weighted gain") === true,
      )?.reason ?? "",
      "is below ×1.500",
    );
  });

  it("reads one record that is not steady as no evidence, and two such records as evidence", () => {
    const one = deriveGemmGrid([input({ rounds: UNSTEADY_ROUNDS })], { table: TABLE });
    assertEquals(one.records[0].steadiness.class, "unsteady");
    assertEquals(one.gemmGrid, undefined);
    assertStringIncludes(one.pairs[0].reason ?? "", "is read by one record that is not steady");
    const two = deriveGemmGrid(
      [
        input({ rounds: UNSTEADY_ROUNDS }, "a"),
        input({ rounds: UNSTEADY_ROUNDS, date: "2026-11-28T01:00:00.000Z" }, "b"),
      ],
      { table: TABLE },
    );
    assertEquals(two.gemmGrid?.keepLargest.minWorkgroups, 256);
    assertEquals(two.gemmGrid?.minWorkgroups, 48);
  });

  it("compares with the table's own tile: on the default profile, today's tiles are its buckets'", () => {
    const derivation = deriveGemmGrid([input()], { table: DEFAULT_GEOMETRY_PROFILE });
    const entry = derivation.shown?.cases.find(
      ({ caseId }) => caseId === "grid-linear-m256-n512-k512-wbf16",
    );
    // M 256 is the default's 65–512 bucket (64 × 32); nvidia-ampere's is 64 × 64
    assertEquals(entry?.today, "reg64x32r4x4w8");
  });
});

describe("a ladder with the skeleton forms, and tables with forms or a tile off the ladder", () => {
  /** The cases whose kernel is the scalar one (K or N no multiple of 4): no form takes effect. */
  const SCALAR = new Set(["grid-bmm-b6-m1370-n64-k1370", "grid-bmm-b6-m1370-n1370-k64"]);
  SCALAR.add("grid-bmm-b16-m729-n72-k729");
  const ladderWith = (forms: Readonly<Record<number, "tb-un" | "tas-tb-un">>) =>
    GEMM_GRID_LADDER.map((tile, step) =>
      forms[step] === undefined ? tile : { ...tile, form: forms[step] },
    );
  const grid = (options: GridRecordOptions = {}, name = "a"): GemmGridInput =>
    input({ arms: "grid", profiles: [TABLE], ...options }, name);

  it("leaves every step plain on records without the forms' rows (the five tiles alone), saying why", () => {
    const derivation = deriveGemmGrid([input()], { table: TABLE });
    assert(derivation.ladder.every((step) => step.form === undefined));
    assertEquals(derivation.gemmGrid?.ladder, GEMM_GRID_LADDER);
    assertStringIncludes(
      derivation.verdicts.join("\n"),
      "  - step 1 reg64x64r4x4w16 stays plain — tb-un: reg64x64r4x4w16:tb-un is not timed against reg64x64r4x4w16 in grid-linear-m1370-n384-k1536-wf32",
    );
  });

  it("gives a step the qualifying form of the largest geometric-mean gain of at least ×1.05, writes it into the ladder, and weighs the pairs over it", () => {
    // 64 × 64 runs ×0.94 of its time with tb-un and ×0.945 with tas-tb-un; 32 × 32 ×0.95 with
    // tas-tb-un; every other form takes its tile's time (a gain of ×1, below the bar)
    const formFactor = (_caseId: string, step: number, form: string): number =>
      step === 1
        ? form === "tb-un"
          ? 0.94
          : 0.945
        : step === 3 && form === "tas-tb-un"
          ? 0.95
          : 1;
    const derivation = deriveGemmGrid([grid({ formFactor })], { table: TABLE });
    assertEquals(
      derivation.ladder.map((step) => step.form),
      [undefined, "tb-un", undefined, "tas-tb-un", undefined],
    );
    assertEquals(derivation.gemmGrid?.ladder, ladderWith({ 1: "tb-un", 3: "tas-tb-un" }));
    assertEquals(derivation.writtenWithForms, true);
    const verdicts = derivation.verdicts.join("\n");
    assertStringIncludes(
      verdicts,
      "  - written: the ladder with the steps' forms (its weighted time ×",
    );
    assertStringIncludes(
      verdicts,
      "  - step 1 reg64x64r4x4w16 takes tb-un — tb-un ×1.064; tas-tb-un ×1.058 (qualifies, a smaller gain)",
    );
    assertStringIncludes(
      verdicts,
      "  - step 0 reg128x128r8x8w16 stays plain — tb-un ×1.000: the geometric mean of its gains over the plain tile on 30 cases is below ×1.050",
    );
    // A case the pair sends to 64 × 64 runs its tb-un row, and its gain counts the form's
    const entry = derivation.shown?.cases.find(
      ({ step, today }) => step === 1 && today === "reg128x128r8x8w16",
    );
    assert(entry !== undefined);
    assertEquals(entry.tile, "reg64x64r4x4w16:tb-un");
    const plain = deriveGemmGrid([grid()], { table: TABLE });
    assert(
      (derivation.shown?.weightedTime ?? 1) < (plain.shown?.weightedTime ?? 1),
      "the forms lower the weighted time",
    );
  });

  it("does not take a form whose geometric-mean gain is ×1.01, below the bar, and takes one at the bar", () => {
    // 64 × 32 with tb-un: ×1.01 faster than the plain tile on every case, then ×1.05 (the bar is
    // `minSpeedup`, ×1.05 by default; these round factors give a geometric mean of exactly ×1.05)
    const at = (gain: number) =>
      deriveGemmGrid(
        [
          grid({
            formFactor: (_id, step, form) => (step === 2 && form === "tb-un" ? 1 / gain : 1),
          }),
        ],
        { table: TABLE },
      );
    const below = at(1.01);
    assertEquals(below.ladder[2].form, undefined);
    assertEquals(below.ladder[2].forms[0].gain?.toFixed(3), "1.010");
    assertStringIncludes(
      below.ladder[2].forms[0].refused ?? "",
      "the geometric mean of its gains over the plain tile on 30 cases is below ×1.050",
    );
    assertEquals(below.gemmGrid?.ladder, GEMM_GRID_LADDER);
    const atBar = at(1.05);
    assertEquals(atBar.ladder[2].forms[0].gain, 1.05);
    assertEquals(atBar.ladder[2].form, "tb-un");
    assertEquals(atBar.ladder[2].forms[0].refused, undefined);
  });

  it("writes the plain ladder when a form within its bar against the plain tile, on a case where the plain tile is within its bar against today's, refuses every pair over the ladder with the form", () => {
    // depth-anything fc2 (every pair sends it to 64 × 64): the plain 64 × 64 runs ×0.95 of today's
    // 128 × 128 speed, and 64 × 64 with tb-un ×0.95 of the plain tile's — each within the bar
    // (×1 ÷ 1.065 and the gaps), together ×0.9025, beyond it. tb-un is ×1.1 faster on every other
    // case, so step 1 takes it.
    const caseId = "grid-linear-m1370-n384-k1536-wf32";
    const times = RECON_GRID_TIMES[caseId];
    const derivation = deriveGemmGrid(
      [
        grid({
          timeOf: (id, step) =>
            id === caseId && step === 1 ? times[0] / 0.95 : (RECON_GRID_TIMES[id] ?? [])[step],
          formFactor: (id, step, form) =>
            step === 1 && form === "tb-un" ? (id === caseId ? 1 / 0.95 : 1 / 1.1) : 1,
        }),
      ],
      { table: TABLE },
    );
    assertEquals(derivation.ladder[1].form, "tb-un");
    const withForms = derivation.pairs.filter((pair) => pair.withForms);
    assertEquals(withForms.length, 35);
    for (const pair of withForms) {
      assertEquals(pair.qualifies, false, pairNameOf(pair));
      assertStringIncludes(
        pair.reason ?? "",
        `${caseId}: reg64x64r4x4w16:tb-un is slower than today's reg128x128r8x8w16`,
      );
    }
    assertEquals(derivation.gemmGrid?.ladder, GEMM_GRID_LADDER);
    assertEquals(derivation.gemmGrid?.keepLargest.minWorkgroups, 256);
    assertEquals(derivation.gemmGrid?.minWorkgroups, 48);
    assertEquals(derivation.writtenWithForms, false);
    assertStringIncludes(derivation.verdicts[0], "adopted (256, 48) over the plain ladder");
    assertStringIncludes(
      derivation.verdicts.join("\n"),
      "  - written: the plain ladder (no pair qualifies over the ladder with the steps' forms)",
    );
  });

  it("refuses a form slower than the plain tile in one reading of one case, though faster on the geometric mean", () => {
    const caseId = "grid-linear-m768-n2048-k1536-wi4g32";
    const faster = (): number => 0.9;
    const slowerOnce = (id: string): number => (id === caseId ? 1.1 : 0.9);
    const derivation = deriveGemmGrid(
      [
        grid(
          { formFactor: (_id, step, form) => (step === 1 && form === "tb-un" ? faster() : 1) },
          "a",
        ),
        grid(
          {
            formFactor: (id, step, form) => (step === 1 && form === "tb-un" ? slowerOnce(id) : 1),
            date: "2026-11-28T01:00:00.000Z",
          },
          "b",
        ),
      ],
      { table: TABLE },
    );
    const [, step1] = derivation.ladder;
    assertEquals(step1.form, undefined);
    assertStringIncludes(
      step1.forms[0].refused ?? "",
      `${caseId}: reg64x64r4x4w16:tb-un is slower than the plain tile reg64x64r4x4w16 in grid-b.json`,
    );
    assertEquals(derivation.gemmGrid?.ladder, GEMM_GRID_LADDER);
  });

  it("refuses a form whose output differs from the default's on one case (fault: the identity check of a form removed)", () => {
    const caseId = "grid-bmm-b864-m144-n32-k144";
    const derivation = deriveGemmGrid(
      [
        grid({
          formFactor: (_id, step, form) => (step === 2 && form === "tas-tb-un" ? 0.9 : 1),
          identical: (id, step, form) => !(id === caseId && step === 2 && form === "tas-tb-un"),
        }),
      ],
      { table: TABLE },
    );
    assertEquals(derivation.ladder[2].form, undefined);
    assertStringIncludes(
      derivation.ladder[2].forms[1].refused ?? "",
      `reg64x32r4x4w8:tas-tb-un is not identical to the default in grid-a.json (${caseId})`,
    );
  });

  it("reads a forms table's tile with its form where the kernel takes it and as the plain tile on the scalar bmm (fault: today's tile named as the table writes it)", () => {
    const withForms: GeometryProfile = {
      ...TABLE,
      gemmRows: TABLE.gemmRows.map((rule) => ({
        ...rule,
        geometry: { ...rule.geometry, form: "tb-un" as const },
      })),
    };
    const derivation = deriveGemmGrid([grid({ profiles: [withForms] })], { table: withForms });
    const cases = derivation.shown?.cases ?? [];
    assertEquals(cases.length, Object.keys(RECON_GRID_TIMES).length);
    for (const entry of cases) {
      assertEquals(entry.today.endsWith(":tb-un"), !SCALAR.has(entry.caseId), entry.caseId);
      assertEquals(entry.refused, undefined, entry.caseId);
    }
    // The forms take their tiles' times here, so the integers are the plain ladder's
    assertEquals(derivation.gemmGrid?.keepLargest.minWorkgroups, 256);
    assertEquals(derivation.gemmGrid?.minWorkgroups, 48);
  });

  it("reads a table's tile off the ladder from its own row, and refuses every pair on a record without that row", () => {
    // apple-metal-3's tile above 512 rows: 128 × 32 / 128, as large as 64 × 64
    const offLadder: GeometryProfile = {
      ...TABLE,
      gemmRows: TABLE.gemmRows.map((rule) =>
        rule.maxRows === Number.POSITIVE_INFINITY
          ? { ...rule, geometry: { regM: 8, regN: 4, wgX: 8, wgY: 16 } }
          : rule,
      ),
    };
    const derivation = deriveGemmGrid(
      [
        grid({
          profiles: [offLadder],
          offLadderTimeOf: (caseId) => (RECON_GRID_TIMES[caseId] ?? [])[1] * 1.2,
        }),
      ],
      { table: offLadder },
    );
    const above = (derivation.shown?.cases ?? []).filter(({ caseId }) => {
      const m = Number(/-m(\d+)-/.exec(caseId)?.[1]);
      return m > 512;
    });
    assertEquals(above.length, 21);
    for (const entry of above) {
      assertEquals(entry.today, "reg128x32r8x4w8", entry.caseId);
      assertEquals(entry.refused, undefined, entry.caseId);
    }
    assert(derivation.gemmGrid !== undefined, "a pair qualifies against the off-ladder tile");
    const fiveTiles = deriveGemmGrid([input()], { table: offLadder });
    assertEquals(fiveTiles.gemmGrid, undefined);
    assert(
      fiveTiles.pairs.every((pair) =>
        (pair.reason ?? "").startsWith("today's tile reg128x32r8x4w8 has no time in"),
      ),
    );
  });
});

describe("what the derivation refuses", () => {
  it("no record, a record given twice, records of two adapters", () => {
    assertThrows(() => deriveGemmGrid([], { table: TABLE }), Error, "No grid records");
    assertThrows(
      () =>
        deriveGemmGrid([input({}, "a"), { ...input({}, "a"), path: "copy.json" }], {
          table: TABLE,
        }),
      Error,
      "given twice",
    );
    assertThrows(
      () =>
        deriveGemmGrid(
          [input({}, "a"), input({ adapter: { ...GRID_ADAPTER, device: "0x9999" } }, "b")],
          { table: TABLE },
        ),
      Error,
      "the integers are one device's",
    );
  });

  it("a record of another set, timing, case set or runtime", () => {
    const changed = (patch: (record: Record<string, unknown>) => Record<string, unknown>) => ({
      report: patch(gridRecord()),
      path: "patched.json",
      sha256: "p",
    });
    for (const [what, patch, message] of [
      [
        "another set",
        (r: Record<string, unknown>) => ({
          ...r,
          settings: { ...(r.settings as object), candidateSet: "quick+" },
        }),
        "not grid",
      ],
      [
        "wall clock",
        (r: Record<string, unknown>) => ({
          ...r,
          gpuTiming: { feature: false, unit: "wall", quantized: false },
        }),
        "gpuTiming.unit",
      ],
      [
        "quantised",
        (r: Record<string, unknown>) => ({
          ...r,
          gpuTiming: { feature: true, unit: "ns", quantized: true },
        }),
        "quantized",
      ],
      [
        "another case set",
        (r: Record<string, unknown>) => ({ ...r, caseSets: { gemm: "0000" } }),
        "caseSets.gemm",
      ],
      [
        "other candidate kernels",
        (r: Record<string, unknown>) => ({ ...r, candidateKernels: "0000" }),
        "candidateKernels",
      ],
    ] as const) {
      assertThrows(() => deriveGemmGrid([changed(patch)], { table: TABLE }), Error, message, what);
    }
  });

  it("takes records made after a driver update (the description is the driver's under Node)", () => {
    const updated: GeometryProfile = {
      ...TABLE,
      provenance: {
        adapter: { ...GRID_ADAPTER, description: "an older driver" },
        families: FAMILIES,
      },
    };
    assertEquals(deriveGemmGrid([input()], { table: updated }).gemmGrid?.minWorkgroups, 48);
  });

  it("a table of another device or match, and a shared table", () => {
    const other: GeometryProfile = {
      ...TABLE,
      provenance: { adapter: { ...GRID_ADAPTER, device: "0x9999" }, families: FAMILIES },
    };
    assertThrows(
      () => deriveGemmGrid([input()], { table: { ...TABLE, match: { vendor: "apple" } } }),
      Error,
      "is not table 'nvidia-ampere''s match",
    );
    assertThrows(
      () => deriveGemmGrid([input()], { table: other }),
      Error,
      "a table takes the rule of its own device",
    );
    const shared: GeometryProfile = {
      ...TABLE,
      provenance: {
        families: FAMILIES,
        adapters: [
          { ...GRID_ADAPTER, description: "one" },
          { ...GRID_ADAPTER, description: "two" },
        ],
      },
    };
    assertThrows(() => deriveGemmGrid([input()], { table: shared }), Error, "shared table");
  });
});
