// The check of the per-bundle census table (`helpers/census-table.ts`) (needs neither a GPU nor
// weights — it reads only the manifests and the table).
//
// ① Consistency of the table itself: each row's bundle holds no reference value, its counts are only
//   for the bundle's non-reference seats (and the built-in fusions, which apply in every bundle), and
//   — on the mirrors — the family's admission accepts the bundle on the graphs of a preset of each of
//   the row's models (the judgement derived from the graphs, over the family's routing).
// ② Where the key comes from: the table's key is determined by the **effective** SessionOptions
//   obtained by passing the manifest's `session` through the family's resolution (before
//   stateAttentionReduce was promoted, gemma added models' defaults outside the resolution, so a
//   table looked up by the manifest's literal text mistook which bundle actually ran — a regression
//   test for that hole).
// ③ Coverage of the distribution mirrors' bundles: every quant preset that has at least one
//   value-changing non-reference value has a row in the table (mechanically stops bundles without a
//   census from growing in the distribution — ADR 0110 decision 5 ①).
//
// On a machine without the mirrors the acceptance part of ① and ③ are **explicitly SKIPped** with a
// reason (the same discipline as `e2e_session_options_mirror_test.ts` — the case where the mirrors
// are missing altogether is made a FAIL by `runtime/tests/distribution_gate_test.ts`).

import { isNotFound, readDir, readTextFile } from "@karume/test-support/fs";
import { assert, assertEquals, assertThrows } from "@std/assert";
import { describe, it } from "vite-plus/test";
import { type Manifest, parseManifest, type SessionSpec } from "@karume/hub";
import type { IrGraph } from "../../runtime/src/format/ir.ts";
import {
  type CensusSeats,
  censusSeats,
  SEAT_REFERENCE,
} from "../../runtime/tests/helpers/pipeline-census.ts";
import { GEMMA_SESSION_ROUTING } from "../src/gemma/pipeline.ts";
import {
  composeSessionOptions,
  receivingSessions,
  resolveSessionOptions,
  type SessionOverrides,
  sessionSpecOptions,
} from "../src/session/options.ts";
import {
  type BundleCensusRow,
  bundleKey,
  CENSUS_TABLE,
  censusRowOf,
  effectiveSessionOptions,
  phaseExpectations,
} from "./helpers/census-table.ts";
import { mirrorRoot, openMirrorComponent } from "./helpers/mirror.ts";
import { familyRouting } from "./helpers/session-routing.ts";

const MODELS_ROOT = new URL("../../../models/", import.meta.url);

/** The two distributions of pipeline `gemma4` (the rows' `distribution`). */
const QAT_Q4_0 = "karume-gemma4-qat";
const REGULAR = "karume-gemma4";

/**
 * The settings a row's bundle comes from: its approximation seats, each its own key of the manifest
 * vocabulary, and the level of `numerics` its resolved seats come from (linear and attention at
 * `reorder` where their reduction is parallel). A row names no other resolved seat.
 */
const rowSettings = (seats: CensusSeats): SessionOverrides => {
  const { linearGemvReduce, stateAttentionReduce, linearGemvPlanes, rmsNormReduce, ...options } =
    seats;
  assert(linearGemvPlanes === undefined && rmsNormReduce === undefined, bundleKey(seats));
  const ops = {
    ...(linearGemvReduce === undefined ? {} : { linear: "reorder" as const }),
    ...(stateAttentionReduce === undefined ? {} : { attention: "reorder" as const }),
  };
  return {
    ...sessionSpecOptions(options),
    ...(Object.keys(ops).length === 0 ? {} : { numerics: { ops } }),
  };
};

/** Lists every (component, phase) of the rows. */
const phasesOf = (row: BundleCensusRow): readonly (readonly [string, string])[] =>
  Object.entries(row.census).flatMap(([component, phases]) =>
    Object.keys(phases ?? {}).map((phase) => [component, phase] as const),
  );

describe("consistency of the census table rows (no GPU, no assets)", () => {
  it("each row's bundle holds no reference value, and is not the reference bundle (empty)", () => {
    for (const row of CENSUS_TABLE) {
      const where = `${row.family} [${bundleKey(row.seats)}]`;
      for (const [seat, value] of Object.entries(row.seats)) {
        assert(
          value !== (SEAT_REFERENCE as Readonly<Record<string, unknown>>)[seat],
          `${where}: seat ${seat} is written at its reference value`,
        );
      }
      assert(bundleKey(row.seats) !== "", `${where}: the reference bundle needs no census row`);
    }
  });

  it("(series, model, bundle) does not repeat", () => {
    const seen = new Set<string>();
    for (const row of CENSUS_TABLE) {
      for (const model of row.models) {
        const key = `${row.family} / ${row.distribution ?? ""} / ${model} / ${bundleKey(row.seats)}`;
        assert(!seen.has(key), `the census table has a duplicate row: ${key}`);
        seen.add(key);
      }
    }
  });

  it("each row has at least one phase, expects only the bundle's non-reference seats, and its counts are non-negative integers", () => {
    for (const row of CENSUS_TABLE) {
      const where = `${row.family} [${bundleKey(row.seats)}]`;
      const phases = phasesOf(row);
      assert(
        phases.length > 0,
        `${where}: no phase at all (if not yet derived, do not write the row)`,
      );
      for (const [component, phase] of phases) {
        const expected = phaseExpectations(row, component, phase);
        assert(expected !== undefined && expected.length > 0, `${where} ${component}/${phase}`);
        for (const one of expected) {
          assert(
            "count" in one && Number.isSafeInteger(one.count) && one.count >= 0,
            `${where} ${component}/${phase}: count of ${one.label}`,
          );
        }
      }
    }
  });

  it("a row that writes a count for a seat not in the bundle fails when the expectation is built", () => {
    const broken: BundleCensusRow = {
      family: "sbv2",
      models: ["F1"],
      seats: { linearCompute: "a8" },
      census: { front: { run: { linearGemvReduce: { variant: 1, reference: 0 } } } },
    };
    assertThrows(() => phaseExpectations(broken, "front", "run"), Error, "linearGemvReduce");
  });

  it("an unfilled phase returns no expectation (it does not turn into an assertion of 0)", () => {
    const row = censusRowOf("gemma4", "12b", { numerics: { level: "reorder" } }, QAT_Q4_0);
    assert(row !== undefined);
    assertEquals(phaseExpectations(row, "target", "verify"), undefined);
  });
});

describe("the table's key is determined by the effective settings obtained by passing the manifest's session through the family's resolution", () => {
  it("gemma's declaration resolves to the same value the entry resolves, and a preset without a declaration is the reference bundle", () => {
    const where = "census: gemma4 e2b";
    const declared: SessionSpec = { numerics: { level: "reorder" } };
    const effective = effectiveSessionOptions("gemma4", declared, {}, where);
    // The composition the table uses is the one gemma's entry (`resolveSessionOptions`) runs before
    // it judges the result on the graphs — the judgement accepts or refuses, it never changes the
    // value.
    assertEquals(effective, composeSessionOptions(declared, {}, where));
    assertEquals(GEMMA_SESSION_ROUTING.model.receives, "all");
    assertEquals(
      bundleKey(censusSeats(effective)),
      "linearGemvReduce=parallel,stateAttentionReduce=parallel-fused",
    );
    // A preset without a declaration (`i4`) is the reference bundle — if the family's code defaults
    // crept into the resolution this would not be empty.
    assertEquals(bundleKey(censusSeats(effectiveSessionOptions("gemma4", {}, {}, where))), "");
    // An explicit reference level beats the declaration for its op kind and drops out of the key
    // (i4-fast, with attention set back to exact, is a GEMV-only bundle).
    const reverted = effectiveSessionOptions(
      "gemma4",
      declared,
      {
        numerics: { ops: { attention: "exact" } },
      },
      where,
    );
    assertEquals(bundleKey(censusSeats(reverted)), "linearGemvReduce=parallel");
    assertEquals(censusRowOf("gemma4", "e2b", reverted, QAT_Q4_0)?.seats, {
      linearGemvReduce: "parallel",
    });
  });

  it("the same bundle of pipeline gemma4 resolves to each distribution's own row, and a lookup without the distribution is refused", () => {
    const where = "census: gemma4 e2b";
    // `bf16-fast` of the regular line and `i4-fast` of the q4_0 QAT line declare the same session.
    const effective = effectiveSessionOptions(
      "gemma4",
      { numerics: { level: "reorder" } },
      {},
      where,
    );
    const regular = censusRowOf("gemma4", "e2b", effective, REGULAR);
    const qat = censusRowOf("gemma4", "e2b", effective, QAT_Q4_0);
    assert(regular?.family === "gemma4" && qat?.family === "gemma4");
    assertEquals(regular.distribution, REGULAR);
    assertEquals(qat.distribution, QAT_Q4_0);
    // The linears differ (bf16 rows against int4 rows), so the counts do.
    assertEquals(regular.census.target?.decode?.linearGemvReduce, { variant: 235, reference: 42 });
    assertEquals(qat.census.target?.decode?.linearGemvReduce, { variant: 276, reference: 1 });
    assertThrows(() => censusRowOf("gemma4", "e2b", effective), Error, "name their distribution");
    // A family with one distribution names none and is looked up with or without it.
    const a8 = { linearCompute: "a8" } as const;
    const sbv2 = censusRowOf("sbv2", "F1", a8);
    assert(sbv2 !== undefined);
    assertEquals(censusRowOf("sbv2", "F1", a8, "karume-sbv2"), sbv2);
  });

  it("a bundle without a row and an unknown series cannot be looked up", () => {
    assertEquals(censusRowOf("irodori", "v4-small", { linearCompute: "f16" }), undefined);
    assertEquals(
      censusRowOf("gemma4", "e4b", { numerics: { ops: { linear: "reorder" } } }, QAT_Q4_0),
      undefined,
    );
    assertThrows(() => effectiveSessionOptions("unknown-family", {}), Error, "unknown-family");
  });
});

/**
 * Reads one mirror's manifest (`undefined` when it is missing).
 *
 * MUST: propagate everything except NotFound — rounding an I/O failure to "no mirror" would make a
 * check that never ran turn green under the guise of a SKIP.
 */
const readMirror = async (dir: URL): Promise<Manifest | undefined> => {
  try {
    return parseManifest(await readTextFile(new URL("karume.json", dir)));
  } catch (cause) {
    if (isNotFound(cause)) return undefined;
    throw cause;
  }
};

const listMirrors = async (): Promise<readonly (readonly [string, Manifest])[]> => {
  const mirrors: (readonly [string, Manifest])[] = [];
  try {
    for await (const entry of readDir(MODELS_ROOT)) {
      if (!entry.isDirectory) continue;
      const manifest = await readMirror(new URL(`${entry.name}/`, MODELS_ROOT));
      if (manifest !== undefined) mirrors.push([entry.name, manifest]);
    }
  } catch (cause) {
    if (!isNotFound(cause)) throw cause;
  }
  return mirrors.toSorted(([a], [b]) => a.localeCompare(b));
};

const MIRRORS = await listMirrors();
if (MIRRORS.length === 0) {
  console.warn(
    `[karume] ${MODELS_ROOT.pathname} has no karume.json of a distribution mirror, so ` +
      "the check that every distributed bundle has a row in the census table is SKIPped",
  );
}

/**
 * The mirror a row's model was counted on: the row's `distribution` when it names one, else the one
 * mirror that has the model under the row's pipeline.
 */
const modelMirror = (row: BundleCensusRow, model: string): readonly [string, Manifest] => {
  const found = MIRRORS.filter(
    ([mirror, manifest]) =>
      (row.distribution === undefined || mirror === row.distribution) &&
      Object.hasOwn(manifest.models, model) &&
      manifest.models[model].pipeline.name === row.family,
  );
  assert(found.length === 1, `${row.family} ${model}: ${found.length} mirrors for the row`);
  return found[0];
};

describe.skipIf(MIRRORS.length === 0)(
  "the census table's bundles on the distribution mirrors",
  () => {
    /**
     * Fault: give a row an approximation its family's graphs have no place for (`convCompute: "a8"`
     * on an anima row) — no preset of the row's models accepts the bundle.
     */
    it("each row's bundle is accepted on the graphs of a preset of each of its models (the family's routing)", async () => {
      const graphs = new Map<string, IrGraph>();
      let judged = 0;
      for (const row of CENSUS_TABLE) {
        const settings = rowSettings(row.seats);
        for (const model of row.models) {
          const [mirror, manifest] = modelMirror(row, model);
          const routing = familyRouting(row.family, mirror);
          const where = `${mirror} ${model} [${bundleKey(row.seats)}]`;
          const refusals: string[] = [];
          for (const [quantName, quant] of Object.entries(manifest.models[model].quants)) {
            const roles = Object.keys(quant.weights).filter((role) => Object.hasOwn(routing, role));
            const opened = new Map<string, IrGraph>();
            for (const role of new Set(
              roles.flatMap((one) => [
                one,
                ...(routing[one].lender === undefined ? [] : [routing[one].lender]),
              ]),
            )) {
              const key = `${mirror}/${model}/${role}/${quant.weights[role]}`;
              let graph = graphs.get(key);
              if (graph === undefined) {
                graph = (
                  await openMirrorComponent(mirrorRoot(mirror), role, { model, quant: quantName })
                ).graph;
                graphs.set(key, graph);
              }
              opened.set(role, graph);
            }
            const receivers = receivingSessions(
              routing,
              (role) => {
                const graph = opened.get(role);
                assert(graph !== undefined, role);
                return { graph };
              },
              roles,
            );
            try {
              resolveSessionOptions(receivers, {}, settings, `${where} '${quantName}'`);
              refusals.length = 0;
              break;
            } catch (error) {
              refusals.push(error instanceof Error ? error.message : String(error));
            }
          }
          assertEquals(refusals, [], where);
          judged += 1;
        }
      }
      assert(judged > 0, "mirrors exist but not a single row was judged");
    });
  },
);

describe.skipIf(MIRRORS.length === 0)(
  "the distribution mirrors' bundles have rows in the census table",
  () => {
    it("every quant preset with non-reference values has a row for its (series, model, effective SessionOptions)", () => {
      const missing: string[] = [];
      let bundles = 0;
      for (const [mirror, manifest] of MIRRORS) {
        for (const [modelName, entry] of Object.entries(manifest.models)) {
          const family = entry.pipeline.name;
          for (const [quantName, quant] of Object.entries(entry.quants)) {
            const where = `${mirror} ${modelName} '${quantName}'`;
            const effective = effectiveSessionOptions(family, quant.session, {}, where);
            const key = bundleKey(censusSeats(effective));
            if (key === "") continue;
            bundles++;
            if (censusRowOf(family, modelName, effective, mirror) === undefined) {
              missing.push(`${where}: ${family} [${key}]`);
            }
          }
        }
      }
      assertEquals(
        missing,
        [],
        "bundles without a row in the census table (helpers/census-table.ts)",
      );
      // Does not let through the shape that is green with zero items (mirrors exist but not a single
      // non-reference bundle was read).
      assert(bundles > 0, "mirrors exist but not a single non-reference bundle was checked");
    });
  },
);
