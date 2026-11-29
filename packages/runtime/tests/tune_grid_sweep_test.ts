// The geometry sweep's `grid` set (ADR 0157 — the grid-fill rule of the GEMM): its case table,
// its candidates (the rule's ladder), its interleaved rounds and its record.
//
// 1. The case table spans the dispatch grid's workgroup count on every step of the ladder: under
//    the recon's fitted rule every step is some case's tile, 128 × 128's grid goes from 4 to 1,728
//    workgroups, and the storages are those of the presets (f32, f16, bf16, int4 at group 32) with
//    the integer cases past the GEMV family's rows.
// 2. Every case measures the ladder — with the skeleton forms where its kernel takes them —, its
//    default geometry among it, then every registered table's own tile of its row count that is not
//    on the list, as its kernel runs it (488 rows over the registered tables, 23 of them the
//    tables' own tiles); no two arms of a case share a kernel; the candidates enter
//    no fingerprint of the set (the five-tile records of 2026-11-28 stay readable); the
//    palindrome of a round times every arm twice; the set takes no quick look; the field derivation
//    refuses its records.
// 3. On a real GPU, a grid sweep's rows of a case share their reps and their rounds are aligned,
//    every tile, with and without a form, writes the default's words, and the record carries the
//    grid set's own keys.
//
// Fault injection (recorded 2026-11-28 on an RTX 3080 Ti, Dawn / Vulkan): with the dispatch of every
// candidate but the default given one column tile fewer than its geometry needs (`ceil(n / tileN) - 1`
// on the grid's x axis), part 3 turns red at the first candidate row, 128 × 128 on the bmm case: its
// words are not the default's.

import { assert, assertEquals, assertThrows } from "@std/assert";
import { describe, it } from "vite-plus/test";
import {
  DEFAULT_GEOMETRY_PROFILE,
  type GemmGridRule,
  gemmGridStep,
  gemmGridWorkgroups,
  gemmRowsGeometry,
  gemmShapeGeometry,
  type GeometryProfile,
} from "../src/kernels/geometry-profile.ts";
import { BUILTIN_GEOMETRY_PROFILES } from "../src/kernels/geometry-profiles/index.ts";
import { gemmTileM, gemmTileN } from "../src/kernels/gemm-geometry.ts";
import {
  type BmmCase,
  gemmCaseShape,
  GRID_CASES,
  GRID_CENSUS,
  K88_CASES,
  type LinearCase,
  SWEEP_CASES,
  sweepCaseEntries,
} from "../src/tune/cases.ts";
import { parseSweepReport } from "../src/tune/derive.ts";
import { candidateSetCaseSetIds, candidateSetDefaultKernelsIds } from "../src/tune/fingerprint.ts";
import { GEMM_GRID_LADDER, GEMM_GRID_MAX_PADDING, GEMM_GRID_MIN_K } from "../src/tune/gemm-grid.ts";
import {
  gemmCandidate,
  gemmCaseTakesForm,
  gemmGeometryAsRun,
  gridCandidates,
  gridLadderCandidates,
} from "../src/tune/geometries.ts";
import { candidatesFor, casePlan, gridRoundOrder } from "../src/tune/harness.ts";
import { runGeometrySweep } from "../src/tune/sweep.ts";
import { planSweep } from "../src/tune/sweep.ts";

const adapter = navigator.gpu === undefined ? null : await navigator.gpu.requestAdapter();

/** The recon's fitted rule over the code's ladder (keep 128 × 128 at 256 workgroups, else 48). */
const FITTED: GemmGridRule = {
  ladder: GEMM_GRID_LADDER,
  keepLargest: { minWorkgroups: 256, minK: GEMM_GRID_MIN_K },
  minWorkgroups: 48,
  maxPadding: GEMM_GRID_MAX_PADDING,
};

const gemmCases = GRID_CASES.filter(
  (sweepCase): sweepCase is LinearCase | BmmCase =>
    sweepCase.op === "linear" || sweepCase.op === "bmm",
);

describe("the grid set's case table", () => {
  it("holds 33 linears and bmms of their own ids, apart from the sweep's and k88's tables", () => {
    assertEquals(GRID_CASES.length, 33);
    assertEquals(gemmCases.length, GRID_CASES.length);
    const ids = GRID_CASES.map(({ id }) => id);
    assertEquals(new Set(ids).size, ids.length);
    assert(ids.every((id) => id.startsWith("grid-")));
    const others = new Set([...SWEEP_CASES, ...K88_CASES].map(({ id }) => id));
    assert(ids.every((id) => !others.has(id)));
  });

  it("stores the weights as the presets do, the integer cases past the GEMV family's 64 rows", () => {
    const linears = GRID_CASES.filter(
      (sweepCase): sweepCase is LinearCase => sweepCase.op === "linear",
    );
    assertEquals([...new Set(linears.map(({ weight }) => weight))], ["f32", "f16", "bf16", "i4"]);
    for (const linear of linears) {
      if (linear.weight === "i4") {
        assertEquals(linear.groupSize, 32, linear.id);
        assert(linear.m > 64, `${linear.id} would run the GEMV family`);
      } else {
        assertEquals(linear.groupSize, undefined, linear.id);
      }
    }
    assertEquals(GRID_CASES.filter(({ op }) => op === "bmm").length, 7);
  });

  it("counts each case's nodes in a unit of the census, and lists them so", () => {
    const units: readonly string[] = Object.values(GRID_CENSUS);
    for (const sweepCase of gemmCases) {
      assert(sweepCase.censusCount > 0, sweepCase.id);
      assert(units.includes(sweepCase.censusGroup ?? ""), sweepCase.id);
    }
    assertEquals(
      sweepCaseEntries("grid").map(({ id, censusCount, censusGroup }) => [
        id,
        censusCount,
        censusGroup,
      ]),
      gemmCases.map(({ id, censusCount, censusGroup }) => [id, censusCount, censusGroup]),
    );
  });

  it("spans the grid fill: every step of the ladder is some case's tile under the fitted rule, and 128 × 128's grid runs from 4 to 1,728 workgroups", () => {
    const steps = gemmCases.map((sweepCase) => gemmGridStep(FITTED, gemmCaseShape(sweepCase)));
    assertEquals(
      [...new Set(steps)].toSorted((a, b) => a - b),
      [0, 1, 2, 3, 4],
    );
    for (const step of [0, 1, 2, 3, 4]) {
      assert(steps.filter((at) => at === step).length >= 1, `step ${step}`);
    }
    const largest = gemmCases.map((sweepCase) =>
      gemmGridWorkgroups(GEMM_GRID_LADDER[0], gemmCaseShape(sweepCase)),
    );
    assertEquals(Math.min(...largest), 4);
    assertEquals(Math.max(...largest), 1728);
    // Short-K bmm (K < 256) and padded shapes (N ≤ 192 at large M) are among them
    assert(gemmCases.some((sweepCase) => sweepCase.op === "bmm" && sweepCase.k < GEMM_GRID_MIN_K));
    assert(gemmCases.some((sweepCase) => sweepCase.n <= 192 && sweepCase.m >= 4096));
  });
});

describe("the grid set's candidates and rounds", () => {
  const ladder = GEMM_GRID_LADDER.map((geometry) => gemmCandidate(geometry).name);
  const withForms = (tile: string): string[] => [tile, `${tile}:tb-un`, `${tile}:tas-tb-un`];
  const names = (candidates: readonly { readonly name: string }[]): string[] =>
    candidates.map(({ name }) => name);

  it("measures the ladder in every case — each tile plain and, where the case's kernel takes it, with each skeleton form —, the case's default geometry among it", () => {
    assertEquals(names(gridLadderCandidates()), ladder);
    const scalar = gemmCases.filter((sweepCase) => !gemmCaseTakesForm(sweepCase));
    // The three bmms whose K or N is no multiple of 4 run the scalar kernel: no form takes effect
    assertEquals(
      scalar.map(({ id }) => id),
      ["grid-bmm-b6-m1370-n64-k1370", "grid-bmm-b6-m1370-n1370-k64", "grid-bmm-b16-m729-n72-k729"],
    );
    for (const sweepCase of gemmCases) {
      const measured = names(candidatesFor(sweepCase, "grid"));
      const expected = gemmCaseTakesForm(sweepCase) ? ladder.flatMap(withForms) : ladder;
      assertEquals(measured.slice(0, expected.length), expected, sweepCase.id);
      const defaultName = casePlan(sweepCase, Number.POSITIVE_INFINITY, false).defaultCandidate
        .name;
      assert(
        ladder.includes(defaultName),
        `${sweepCase.id}: default ${defaultName} is off the ladder`,
      );
    }
    // The default profile's three bucket tiles are on the ladder
    for (const { geometry } of DEFAULT_GEOMETRY_PROFILE.gemmRows) {
      assert(ladder.includes(gemmCandidate(geometry).name));
    }
  });

  it("then measures each registered table's tile of the case's row count as the kernel runs it, where it is not on the list: every table's choice for a grid case has a row", () => {
    for (const sweepCase of gemmCases) {
      const measured = names(candidatesFor(sweepCase, "grid"));
      assertEquals(new Set(measured).size, measured.length, `${sweepCase.id}: a name twice`);
      const takesForm = gemmCaseTakesForm(sweepCase);
      for (const profile of BUILTIN_GEOMETRY_PROFILES) {
        for (const geometry of [
          gemmRowsGeometry(profile, sweepCase.m),
          gemmShapeGeometry(profile, gemmCaseShape(sweepCase)),
        ]) {
          const name = gemmCandidate(gemmGeometryAsRun(geometry, takesForm)).name;
          assert(measured.includes(name), `${sweepCase.id}: ${profile.id}'s ${name} has no row`);
        }
      }
    }
  });

  it("times 488 rows over the registered tables: 465 of the ladder (30 cases × 15, 3 scalar cases × 5) and 23 of the tables' own tiles", () => {
    // A spurious arm (a table's tile already on the list, a form on the scalar kernel) moves a count
    const counts = gemmCases.map((sweepCase) => ({
      all: candidatesFor(sweepCase, "grid").length,
      ladder: gemmCaseTakesForm(sweepCase) ? 3 * GEMM_GRID_LADDER.length : GEMM_GRID_LADDER.length,
    }));
    const total = counts.reduce((sum, { all }) => sum + all, 0);
    const ladderRows = counts.reduce((sum, { ladder }) => sum + ladder, 0);
    assertEquals(total, 488);
    assertEquals(ladderRows, 465);
    assertEquals(total - ladderRows, 23);
  });

  it("names a table's tile with its form where the kernel takes it and without it elsewhere, and adds no tile the ladder holds (fault: the table's tile taken as it is written)", () => {
    // A table whose rule at every row count is an off-ladder tile with a form, and one whose rule
    // is a ladder tile with a form
    const offLadder: GeometryProfile = {
      ...DEFAULT_GEOMETRY_PROFILE,
      id: "off-ladder",
      gemmRows: [
        {
          maxRows: Number.POSITIVE_INFINITY,
          geometry: { regM: 8, regN: 4, wgX: 8, wgY: 16, form: "tas-tb-un" },
        },
      ],
    };
    const onLadder: GeometryProfile = {
      ...DEFAULT_GEOMETRY_PROFILE,
      id: "on-ladder",
      gemmRows: [
        {
          maxRows: Number.POSITIVE_INFINITY,
          geometry: { regM: 4, regN: 4, wgX: 16, wgY: 16, form: "tb-un" },
        },
      ],
    };
    const vector = gemmCases.find(({ id }) => id === "grid-linear-m512-n1024-k1024-wbf16");
    const scalar = gemmCases.find(({ id }) => id === "grid-bmm-b16-m729-n72-k729");
    assert(vector !== undefined && scalar !== undefined);
    assertEquals(names(gridCandidates(vector, [offLadder, onLadder])), [
      ...ladder.flatMap(withForms),
      "reg128x32r8x4w8:tas-tb-un",
    ]);
    assertEquals(names(gridCandidates(scalar, [offLadder, onLadder])), [
      ...ladder,
      "reg128x32r8x4w8",
    ]);
    assertEquals(names(gridCandidates(vector, [])), ladder.flatMap(withForms));
  });

  it("times no kernel twice in a case: the pipeline keys of a grid case's arms are pairwise different", () => {
    for (const sweepCase of gemmCases) {
      const plan = casePlan(sweepCase, Number.POSITIVE_INFINITY, false);
      const keys = candidatesFor(sweepCase, "grid").map((candidate) => plan.launch(candidate).key);
      assertEquals(new Set(keys).size, keys.length, sweepCase.id);
    }
  });

  it("puts its candidates in no fingerprint of the set: the case-set version and the default kernels are those of the five-tile grid records of 2026-11-28, which stay readable", () => {
    // The two RTX 3080 Ti grid records of 2026-11-28 (outputs/workbench/, outside git) carry these
    assertEquals(candidateSetCaseSetIds("grid", ["gemm"]), { gemm: "09738b90477f3c25" });
    assertEquals(candidateSetDefaultKernelsIds("grid", ["gemm"]), { gemm: "414ea9bb0c42e839" });
  });

  it("times every arm twice a round, in a palindrome that turns round each round", () => {
    assertEquals(gridRoundOrder(3, 0), [0, 1, 2, 2, 1, 0]);
    assertEquals(gridRoundOrder(3, 1), [2, 1, 0, 0, 1, 2]);
    assertEquals(gridRoundOrder(3, 2), [0, 1, 2, 2, 1, 0]);
    for (const round of [0, 1]) {
      const order = gridRoundOrder(5, round);
      for (let arm = 0; arm < 5; arm += 1) {
        assertEquals(order.filter((at) => at === arm).length, 2);
      }
    }
  });

  it("takes no quick look: its plan's margin is 0, and another margin is refused", () => {
    assertEquals(planSweep({ candidateSet: "grid" }).quickLookMargin, 0);
    assertEquals(planSweep({ candidateSet: "grid", quickLookMargin: 0 }).quickLookMargin, 0);
    assertThrows(
      () => planSweep({ candidateSet: "grid", quickLookMargin: 1.25 }),
      Error,
      "takes no quick look",
    );
    assertEquals(planSweep({ candidateSet: "grid" }).cases.length, 33);
  });

  it("gives no field derivation its records", () => {
    assertThrows(
      () =>
        parseSweepReport(
          { format: "karume-geometry-sweep/4", settings: { candidateSet: "grid" } },
          { path: "grid.json", sha256: "0" },
        ),
      Error,
      "is the grid set",
    );
  });
});

describe("a grid sweep on a real GPU", () => {
  it.skipIf(adapter === null)(
    "aligns the rounds of a case's rows at one reps, finds every tile identical to the default, and records the grid set's own keys",
    async () => {
      const ids = ["grid-bmm-b16-m64-n64-k128", "grid-linear-m64-n512-k512-wbf16"];
      const swept = await runGeometrySweep({ candidateSet: "grid", cases: ids, rounds: 3 });
      assertEquals(swept.settings.candidateSet, "grid");
      assertEquals(swept.settings.quickLookMargin, 0);
      assertEquals(swept.caseSets, candidateSetCaseSetIds("grid", ["gemm"]));
      assertEquals(swept.defaultKernels, candidateSetDefaultKernelsIds("grid", ["gemm"]));
      for (const id of ids) {
        const rows = swept.rows.filter((row) => row.caseId === id);
        const sweepCase = gemmCases.find((entry) => entry.id === id);
        assert(sweepCase !== undefined);
        assertEquals(rows.length, candidatesFor(sweepCase, "grid").length, id);
        // Both cases' kernels take the forms: every tile of the ladder with each form
        assertEquals(rows.length, 3 * GEMM_GRID_LADDER.length, id);
        assertEquals(rows[0].isDefault, true, id);
        assertEquals(rows.filter((row) => row.isDefault).length, 1, id);
        for (const row of rows) {
          assertEquals(row.error, undefined, `${id} ${row.geometry}`);
          assertEquals(row.reps, rows[0].reps, `${id} ${row.geometry}: one reps for every arm`);
          assertEquals(row.rounds?.length, 3, `${id} ${row.geometry}`);
          assert(row.perDispatch !== undefined && row.perDispatch > 0);
          if (!row.isDefault) {
            assertEquals(row.identicalToDefault, true, `${id} ${row.geometry}`);
            assert(row.speedupVsDefault !== undefined && row.speedupVsDefault > 0);
          }
        }
        const summary = swept.cases.find((entry) => entry.caseId === id);
        assert(summary !== undefined, id);
        assertEquals(summary.defaultRepeat, undefined, `${id}: no re-measurement`);
        assertEquals(summary.screened, 0);
      }
      // The tiles of a case cover the case's output however they cut it
      for (const row of swept.rows) {
        const [x, y] = row.workgroups ?? [0, 0];
        const sweepCase = gemmCases.find(({ id }) => id === row.caseId);
        assert(sweepCase !== undefined);
        const geometry = row.geometryParams;
        assertEquals(x, Math.ceil(sweepCase.n / gemmTileN(geometry)));
        assertEquals(y, Math.ceil(sweepCase.m / gemmTileM(geometry)));
      }
    },
  );
});
