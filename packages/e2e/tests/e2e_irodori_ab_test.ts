/**
 * Irodori's **self A/B check** (real GPU, ADR 0110 decision 5). It compares the practical seat
 * `i8-a8` (the default seat — `linearCompute: "a8"`, which runs `dit`'s linears with integer dot
 * products down to the activations) with the reference seat whose `session` is empty (derived from
 * the manifest — {@link referencePartnerOf}; `i8` in today's distribution) **on the same machine
 * with the same i8 weights**.
 *
 * The shape is the same as `e2e_anima_ab_test.ts` (the procedure, the checks and the fault
 * injection mapping are in that module's doc). The differences:
 *
 * - The observation point is **the step-1 latent** (`copyLatents()` of `denoise-step` — the latent
 *   `[frames, latentDim]` after one step completes, not a forward count inside CFG).
 *   `durationSeconds` fixes S and the `duration` graph does not run (the quant's `session` reaches
 *   only `dit`, so deciding S does not depend on the seat).
 * - The bundle has a single knob, `linearCompute`, so there are 2 fault injections: ① (a manifest
 *   with `session` emptied → floor) and ② (a different seed only for the second run →
 *   determinism). ③ "remove just one knob" takes the same shape as ① on a one-knob seat, so it is
 *   not included.
 * - The exact key census of the practical seat lives here too (the "key census" test below): over
 *   one full generation on the resident DiT path, every `dit` / `dit_context` run dispatches
 *   exactly the census-table number of i8a8 GEMMs and `quantize_rows`, zero f32 linear kernels,
 *   and `dit_context` runs once per generation. There is no band against the `i8` torch golden:
 *   activation quantization cannot be a numeric-parity gate (ADR 0025 decision 6 / ADR 0026), and
 *   the silent-f32-fallback floor that band guarded is covered by the census and fault injection ①.
 *
 * The band derivation rule is the same as the doc of `CASES` in `e2e_anima_ab_test.ts` (ceiling =
 * about measured × 2, floor = MUST differ by at least 1 bit + a coefficient only when it can be
 * shown).
 *
 * Every check runs once per model in {@link SUBJECTS} — `v4.1-small` (the distribution the
 * examples' scripts default to), `v4-large` (ADR 0151 — 24 DiT blocks of width 2048) and
 * `v4.1-small-mf` (ADR 0150 — the MeanFlow student of v4.1-small) — through the same code; what
 * differs per model (its mirror, its bands, its census-table row, its `quantize_rows` counts) is
 * that model's own measurement, never borrowed from another.
 *
 * The MeanFlow model runs every check unchanged: its loop is the same DiT loop with one conditional
 * forward per step and no CFG (4 steps), so its step-1 latent is the first of 4 updates (where the
 * RF models' is the first of their CFG loop), every `dit` run of the census is that one conditional
 * forward, and its `dit_context` runs once per generation as the RF models' does.
 *
 * MUST: the assets are `models/karume-irodori-v4.1-small/`, `models/karume-irodori-v4-large/` and
 * `models/karume-irodori-v4.1-small-mf/` (untracked, local assets of the real-GPU machine), each with
 * the sibling mirrors it reads its borrowed files from (v4-small's; v4.1-small's too for the
 * MeanFlow model's `duration`). A model whose mirror or a borrowed mirror is absent, or an
 * environment without a GPU, **SKIPs explicitly** with the reason (ADR 0005).
 */

import { test } from "vite-plus/test";
import { assert, assertEquals, assertThrows } from "@std/assert";
import { type DistributionSource, type Manifest, parseManifest } from "@karume/hub";
import type { SessionDiagnostics } from "@karume/runtime";
import { Pipeline, type RunComponent } from "../../models/irodori.ts";
import {
  assertSeatsApplied,
  type CensusRow,
  mergeCensus,
  requireCensus,
  SEAT_SIGNATURES,
} from "../../runtime/tests/helpers/pipeline-census.ts";
import { openResults, runRecordedCase } from "../../runtime/tests/helpers/results.ts";
import {
  type AbBand,
  assertBitIdentical,
  captureThenAbort,
  comparisonOf,
  describeAb,
  describeBundleCensus,
  judgeAb,
  measureAb,
  overrideQuantSession,
  quantOf,
  referencePartnerOf,
} from "./helpers/ab-gate.ts";
import {
  assertRowCensus,
  censusRowOf,
  effectiveSessionOptions,
} from "../../models/tests/helpers/census-table.ts";
import { GPU_AVAILABLE } from "../../models/tests/helpers/gpu.ts";
import { withManifestOverride } from "../../models/tests/helpers/manifest-override.ts";
import {
  mirrorCrossRepo,
  mirrorDirectory,
  mirrorHasModel,
  mirrorRoot,
} from "../../models/tests/helpers/mirror.ts";
import { readTextIfPresent } from "../../models/tests/helpers/read-if-present.ts";

/**
 * Where the measurements and settlements go (`outputs/verify/<environment key>/<date>_irodori-ab/`
 * — safe to delete).
 */
const results = openResults("irodori-ab");

const PRACTICAL = "i8-a8";
const OBSERVATION = "step1-latent";
/** Utterance length (seconds). S is fixed so the `duration` graph does not run. */
const DURATION_SECONDS = 3;
const SEED = 1235;

/** The case names (the keys of each model's bands). */
type CaseName = "no-ref" | "caption";

/** One case's input. */
type AbCase = {
  readonly name: CaseName;
  readonly text: string;
  readonly caption?: string;
};

/**
 * Cases. The text and caption are the same sentences as `e2e_irodori_wav_test.ts` (no reference
 * audio — the speaker path does not depend on the seat). The bands are per model
 * ({@link ModelSpec.bands}).
 */
const CASES: readonly AbCase[] = [
  {
    name: "no-ref",
    text: "本日はお越しいただき、誠にありがとうございます。",
  },
  {
    name: "caption",
    text: "今日は近くの店まで歩いて行きました。とても良い天気でしたね。",
    caption:
      "若く元気な女性の声。カフェの店員のように、明るくハキハキとした少し高めのトーンで話している。",
  },
];

/** The case the fault injection runs (no-ref, the minimal setup). */
const FAULT_CASE = CASES[0];

/**
 * The components the census is taken from (the 2 the quant's `session` reaches — spelled as the
 * observer names them).
 */
type CensusComponent = Extract<RunComponent, "dit" | "dit-context">;

/** What one model under test declares (each value is that model's own derivation). */
type ModelSpec = {
  readonly model: string;
  /** Where the distribution lives. */
  readonly assetsDir: URL;
  /** The command that builds the mirror (printed when it is absent). */
  readonly distHint: string;
  /**
   * The band per case (`undefined` = not derived yet — the check prints the measurement and stops
   * red).
   */
  readonly bands: Readonly<Record<CaseName, AbBand | undefined>>;
  /**
   * The `quantize_rows` dispatch count per run of each component (`dit` = one forward,
   * `dit_context` = the single run of one generation).
   *
   * An i8a8 linear runs as the pair "`quantize_rows`, which drops the activations to per-token i8
   * → the integer dot-product GEMM", so the expectation can be written as a function of the
   * count. The GEMM side's count (the variant key of the seat `linearCompute: "a8"`) is held by the
   * bundle census table (`helpers/census-table.ts`) — to keep one source of truth for the seat's
   * counts. No check on the total over both components is kept (pinning each component exactly is
   * enough, and a total could cancel out a mix-up on one side).
   *
   * To re-derive after a graph change, read the measured counts from the census log line the key
   * census test prints (the source is `lastRunPipelines`, which does not depend on timing).
   */
  readonly quantizeRowsPerRun: Readonly<Record<CensusComponent, number>>;
};

/**
 * The models under test.
 *
 * `v4.1-small` — bands, derivation table (2026-09-26, Intel Arc B570 / Deno, reference seat `i8`,
 * ceiling = measured × 2 to 2 significant digits):
 *
 * | Case    | relRMS      | maxAbs      | floor | ceiling | Date, machine   |
 * | ------- | ----------- | ----------- | ----- | ------- | --------------- |
 * | no-ref  | 3.5879e-3   | 1.4885e-2   | 0     | 7.2e-3  | 2026-09-26 B570 |
 * | caption | 5.8457e-3   | 2.2464e-2   | 0     | 1.2e-2  | 2026-09-26 B570 |
 *
 * `v4.1-small` — `quantize_rows`: the DiT has 317 linears in the single graph before the split (k ∈
 * {32, 192, 512, 768, 1280, 3680} — all multiples of 4, so i8-a8 eligible; the sizeBreakdown of the
 * quantization recon). ADR 0114 split the 72 condition-side K/V projections (12 blocks × text /
 * speaker / caption × K / V) out into `dit_context`, giving `dit` 245 + `dit_context` 72 — **an
 * expected value changed because the graph changed**, not a loosened count.
 *
 * `v4-large` — bands, derivation table (2026-11-14, `node-nvidia-geforce-rtx-3080-ti` / Node,
 * reference seat `i8`, ceiling = measured × 2 to 2 significant digits; the three runs of the day
 * printed the same measurement):
 *
 * | Case    | relRMS      | maxAbs      | floor | ceiling | Date, machine          |
 * | ------- | ----------- | ----------- | ----- | ------- | ---------------------- |
 * | no-ref  | 2.7579e-3   | 1.1572e-2   | 0     | 5.5e-3  | 2026-11-14 RTX 3080 Ti |
 * | caption | 4.2834e-3   | 1.5276e-2   | 0     | 8.6e-3  | 2026-11-14 RTX 3080 Ti |
 *
 * `v4-large` — `quantize_rows`: one per i8a8 linear, as on v4.1-small — `dit` 485 (24 blocks of
 * width 2048) + `dit_context` 144 (24 blocks × text / speaker / caption × K / V), measured from the
 * census log line of the key census test on the mirror (2026-11-14, the same machine), equal to the
 * census table's GEMM counts.
 *
 * `v4.1-small-mf` — bands, derivation table (2026-11-30, `node-nvidia-geforce-rtx-3080-ti` / Node,
 * reference seat `i8`, ceiling = measured × 2 to 2 significant digits; the three runs of the day
 * printed the same measurement):
 *
 * | Case    | relRMS      | maxAbs      | floor | ceiling | Date, machine          |
 * | ------- | ----------- | ----------- | ----- | ------- | ---------------------- |
 * | no-ref  | 1.2920e-2   | 5.1325e-2   | 0     | 2.6e-2  | 2026-11-30 RTX 3080 Ti |
 * | caption | 9.9454e-3   | 3.1476e-2   | 0     | 2.0e-2  | 2026-11-30 RTX 3080 Ti |
 *
 * Its step-1 latent is the first of 4 updates, each over a quarter of the trajectory, where the RF
 * models' is the first of 40; its difference is larger than theirs, and the band is this model's
 * own, not compared with theirs.
 *
 * `v4.1-small-mf` — `quantize_rows`: one per i8a8 linear — `dit` 248 (the RF `dit`'s 245 plus the 3
 * of the interval embedding's `delta_cond_module`) + `dit_context` 72, measured from the census log
 * line of the key census test on the mirror (2026-11-30, the same machine), equal to the census
 * table's GEMM counts.
 */
const SUBJECTS: readonly ModelSpec[] = [
  {
    model: "v4.1-small",
    assetsDir: mirrorRoot("karume-irodori-v4.1-small"),
    distHint:
      "cd tools/export-recipes && uv run python dist.py --pipeline irodori --model v4.1-small --resolve-refs hf",
    bands: {
      "no-ref": { floor: 0, ceiling: 7.2e-3 },
      caption: { floor: 0, ceiling: 1.2e-2 },
    },
    quantizeRowsPerRun: { dit: 245, "dit-context": 72 },
  },
  {
    model: "v4-large",
    assetsDir: mirrorRoot("karume-irodori-v4-large"),
    distHint:
      "cd tools/export-recipes && uv run python dist.py --pipeline irodori-large --resolve-refs hf",
    bands: {
      "no-ref": { floor: 0, ceiling: 5.5e-3 },
      caption: { floor: 0, ceiling: 8.6e-3 },
    },
    quantizeRowsPerRun: { dit: 485, "dit-context": 144 },
  },
  {
    model: "v4.1-small-mf",
    assetsDir: mirrorRoot("karume-irodori-v4.1-small-mf"),
    distHint:
      "cd tools/export-recipes && uv run python dist.py --pipeline irodori --model v4.1-small-mf --resolve-refs hf",
    bands: {
      "no-ref": { floor: 0, ceiling: 2.6e-2 },
      caption: { floor: 0, ceiling: 2.0e-2 },
    },
    quantizeRowsPerRun: { dit: 248, "dit-context": 72 },
  },
];

/** A model under test with its distribution read (or found absent) at module evaluation. */
type Subject = ModelSpec & {
  /** The manifest text (`undefined` = the mirror is absent). */
  readonly manifestText: string | undefined;
  /**
   * Whether this model's checks run (GPU + its mirror + the sibling mirrors it borrows from —
   * without one the check SKIPs explicitly instead of failing on the first file it cannot read: a
   * missing asset, not a defect).
   */
  readonly runnable: boolean;
};

const openSubject = async (spec: ModelSpec): Promise<Subject> => {
  const present = mirrorHasModel(spec.assetsDir, spec.model);
  if (!present) {
    console.warn(
      `[karume] the mirror ${spec.assetsDir.pathname} with model '${spec.model}' is absent (or a mirror it` +
        ` borrows from is), so Irodori ${spec.model}'s self A/B check SKIPs (${spec.distHint})`,
    );
  }
  return {
    ...spec,
    manifestText: present
      ? await readTextIfPresent(new URL("karume.json", spec.assetsDir))
      : undefined,
    runnable: GPU_AVAILABLE && present,
  };
};

const subjects: readonly Subject[] = await Promise.all(SUBJECTS.map(openSubject));

const readManifest = (subject: Subject): Manifest => parseManifest(subject.manifestText as string);

/**
 * The distribution, whose cross-repository references (v4-small's shared components and codec
 * pair — ADR 0038 §7 addendum 2026-10-28, ADR 0151; v4.1-small's `duration` for the MeanFlow model
 * — ADR 0150) resolve to the sibling mirrors.
 */
const assetsSource = (subject: Subject): DistributionSource => mirrorDirectory(subject.assetsDir);

type Observation = {
  readonly latent: Float32Array<ArrayBuffer>;
  readonly census: readonly CensusRow[];
};

/**
 * Builds the `quant` pipeline, takes the step-1 latent and aborts. The census covers `dit`'s runs
 * only (passing `onEvent` makes the DiT loop take the host path, delivering to the observer per
 * forward).
 */
const observeStep1 = async (
  source: DistributionSource,
  model: string,
  quant: string,
  input: AbCase,
  seed: number,
): Promise<Observation> => {
  const where = `${model}/${quant} / ${input.name} / seed ${seed}`;
  const runs: SessionDiagnostics["lastRunPipelines"][] = [];
  await using pipeline = await Pipeline.fromPretrained(source, {
    model,
    quant,
    onRunDiagnostics: (component, diagnostics) => {
      if (component === "dit") runs.push(diagnostics.lastRunPipelines);
    },
  });
  const latent = await captureThenAbort<Float32Array<ArrayBuffer>>(where, (capture) =>
    pipeline.generateLatent({
      text: input.text,
      ...(input.caption === undefined ? {} : { caption: input.caption }),
      seed,
      durationSeconds: DURATION_SECONDS,
      onEvent: (event) => {
        if (event.kind === "denoise-step" && event.step === 1) capture(event.copyLatents().data);
      },
    }),
  );
  return { latent, census: mergeCensus(runs, `dit of ${where}`) };
};

const errorText = (cause: unknown): string =>
  cause instanceof Error ? cause.message : String(cause);

for (const subject of subjects) {
  const { model } = subject;
  for (const input of CASES) {
    const id = `${model}-${PRACTICAL}-${input.name}`;
    const band = subject.bands[input.name];
    test.skipIf(!subject.runnable)(
      `e2e (real GPU): ${id}'s step-1 latent agrees with the reference seat on determinism, census and band (self A/B)`,
      async () => {
        await runRecordedCase(results, { id, failureNote: errorText }, async (recorded) => {
          const manifest = readManifest(subject);
          const reference = referencePartnerOf(manifest, model, PRACTICAL);
          const declared = quantOf(manifest, model, PRACTICAL).session;
          const source = assetsSource(subject);
          const referenceRun = await observeStep1(source, model, reference, input, SEED);
          const first = await observeStep1(source, model, PRACTICAL, input, SEED);
          const second = await observeStep1(source, model, PRACTICAL, input, SEED);
          const measured = measureAb(first.latent, referenceRun.latent);
          recorded.comparisons.push(
            comparisonOf({ output: OBSERVATION, reference, practical: PRACTICAL }, measured, band),
          );
          const census = describeBundleCensus(first.census, declared);
          console.log(
            `[e2e] irodori A/B ${id}: ${reference} → ${PRACTICAL} ${describeAb(measured)} ` +
              `/ census ${census}`,
          );
          assertBitIdentical(first.latent, second.latent, `${id}: two runs of the practical seat`);
          assertSeatsApplied(first.census, declared, `${id}: dit of the practical seat`);
          judgeAb(measured, band, id);
          return { status: "pass", note: `census ${census}` };
        });
      },
    );
  }
}

// --- Key census of the practical seat (exact dispatch counts per run) -----------------

/**
 * The utterance length (seconds) of the census generation. S is fixed small without running
 * `duration`.
 */
const CENSUS_SECONDS = 1;

const CENSUS_COMPONENTS: readonly CensusComponent[] = ["dit", "dit-context"];
const isCensusComponent = (component: RunComponent): component is CensusComponent =>
  (CENSUS_COMPONENTS as readonly RunComponent[]).includes(component);
/**
 * The census table's phases (`dit` per denoise step, `dit_context` one run per generation).
 */
const PHASE_OF: Readonly<Record<CensusComponent, string>> = { dit: "step", "dit-context": "run" };

/**
 * Classification of pipeline keys (the spelling's source of truth is
 * `src/kernels/linear{,-i8a8}.ts` / `quantize-rows.ts`).
 */
const isLinearKey = (key: string): boolean => key.startsWith("linear:");
const isI8a8 = SEAT_SIGNATURES.linearCompute.a8;
const isQuantizeRows = (key: string): boolean => key.startsWith("quantize_rows:");

/** The classified dispatch counts of one run. */
type KeyCensus = {
  readonly i8a8Linear: number;
  readonly quantizeRows: number;
  readonly plainLinear: number;
};

const censusOf = (diagnostics: SessionDiagnostics, component: CensusComponent): KeyCensus => {
  // MUST: do not count a run without a census as "0" — the key check would silently pass vacuously
  // (requireCensus fails on undefined / empty).
  const entries = requireCensus(diagnostics.lastRunPipelines, component);
  let i8a8Linear = 0;
  let quantizeRows = 0;
  let plainLinear = 0;
  for (const entry of entries) {
    if (isLinearKey(entry.key)) {
      if (isI8a8(entry.key)) i8a8Linear += entry.dispatchCount;
      else plainLinear += entry.dispatchCount;
    } else if (isQuantizeRows(entry.key)) {
      quantizeRows += entry.dispatchCount;
    }
  }
  return { i8a8Linear, quantizeRows, plainLinear };
};

for (const subject of subjects) {
  const { model } = subject;
  test.skipIf(!subject.runnable)(
    `e2e (real GPU): ${model}'s dit / dit_context runs use only i8a8 GEMMs and quantize_rows (key census)`,
    async () => {
      const manifest = readManifest(subject);
      // The bundle census table's row (the key is the effective setting: the quant seat's
      // declaration passed through the family's composition). This check is the check of the
      // `i8-a8` seat itself, so a missing row fails as a gap in the table.
      const where = `irodori ${model}/${PRACTICAL}`;
      const row = censusRowOf(
        "irodori",
        model,
        effectiveSessionOptions("irodori", quantOf(manifest, model, PRACTICAL).session, {}, where),
      );
      assert(
        row !== undefined,
        `${where}: no row in the bundle census table (helpers/census-table.ts)`,
      );
      const observed: Record<CensusComponent, KeyCensus[]> = { dit: [], "dit-context": [] };
      const runs: Record<CensusComponent, SessionDiagnostics["lastRunPipelines"][]> = {
        dit: [],
        "dit-context": [],
      };
      // No `onEvent` and no timing device: the DiT loop takes the resident path (the production
      // path), whose diagnostics arrive once per `enqueue` — the A/B cases above observe the host
      // path instead.
      await using pipeline = await Pipeline.fromPretrained(assetsSource(subject), {
        model,
        quant: PRACTICAL,
        onRunDiagnostics: (component, diagnostics) => {
          if (!isCensusComponent(component)) return;
          observed[component].push(censusOf(diagnostics, component));
          runs[component].push(diagnostics.lastRunPipelines);
        },
      });
      // S is fixed with `durationSeconds` to keep it short without running `duration` (what
      // matters is "what ran", not the length). The minimal setup without a reference or a caption
      // is enough.
      await pipeline.generateLatent({
        text: FAULT_CASE.text,
        seed: SEED,
        durationSeconds: CENSUS_SECONDS,
      });

      if (observed.dit.length === 0) throw new Error("no dit run was observed");
      // The condition-side K/V is one run per generation (if it ran per forward, ADR 0114's hoist
      // has come off).
      assertEquals(
        observed["dit-context"].length,
        1,
        "dit_context does not run exactly once per generation",
      );
      for (const component of CENSUS_COMPONENTS) {
        const first = observed[component][0];
        const count = observed[component].length;
        console.log(
          `[e2e] irodori ${model}/${PRACTICAL} census: ${component} runs ${count} / ` +
            `i8a8 linear ${first.i8a8Linear} / quantize_rows ${first.quantizeRows} / ` +
            `f32 linear ${first.plainLinear}`,
        );
        // Every forward runs the same plan (uncond is a mask reduction — ADR 0047 decision 1; the
        // MeanFlow model runs the conditional forward alone), so the counts do not vary per run. A
        // variation is direct evidence that "only some runs fell to another path".
        for (const [index, census] of observed[component].entries()) {
          assertEquals(
            census,
            first,
            `${component}: only run ${index} has a different dispatch breakdown`,
          );
        }
        assertEquals(
          first.plainLinear,
          0,
          `${component}: f32-skeleton linears are running (eligibility came off and some silently fell to the f32 path)`,
        );
      }
      // Checks the seat's variant (i8a8 GEMM) and the linears left on the reference path at the
      // exact count per run (phase → component is spelled as the census table's axis — `dit` is
      // step, `dit_context` is run).
      const checked = assertRowCensus(
        row,
        new Map(CENSUS_COMPONENTS.map((component) => [PHASE_OF[component], runs[component]])),
        (phase) => (phase === PHASE_OF.dit ? "dit" : "dit-context"),
        where,
      );
      assert(checked > 0, `${where}: no run was compared against the table's expectation`);
      for (const component of CENSUS_COMPONENTS) {
        assertEquals(
          observed[component][0].quantizeRows,
          subject.quantizeRowsPerRun[component],
          `${component}'s quantize_rows dispatch count differs from the expectation (the DiT's linear count or fusion moved)`,
        );
      }
    },
  );
}

// --- Fault injection (ADR 0110 decision 5-5 — asserts that the checks go red) -------------------

for (const subject of subjects) {
  const { model } = subject;
  const band = subject.bands[FAULT_CASE.name];
  test.skipIf(!subject.runnable)(
    `e2e (real GPU): fault injection ① a ${model} manifest with the practical seat's session emptied goes red on the floor`,
    async () => {
      const id = `${model}-fault1-empty-session-${FAULT_CASE.name}`;
      await runRecordedCase(results, { id, failureNote: errorText }, async (recorded) => {
        const manifest = readManifest(subject);
        const reference = referencePartnerOf(manifest, model, PRACTICAL);
        const injected = overrideQuantSession(
          JSON.parse(subject.manifestText as string),
          model,
          PRACTICAL,
          {},
        );
        const referenceRun = await observeStep1(
          assetsSource(subject),
          model,
          reference,
          FAULT_CASE,
          SEED,
        );
        const faulty = await withManifestOverride(
          subject.assetsDir,
          injected,
          (source) => observeStep1(source, model, PRACTICAL, FAULT_CASE, SEED),
          mirrorCrossRepo(subject.assetsDir),
        );
        const measured = measureAb(faulty.latent, referenceRun.latent);
        recorded.comparisons.push(
          comparisonOf(
            { output: OBSERVATION, reference, practical: `${PRACTICAL} (empty session)` },
            measured,
            band,
          ),
        );
        console.log(`[e2e] irodori ${model} fault injection ① ${describeAb(measured)}`);
        assertThrows(() => judgeAb(measured, band, id), Error, "floor failure");
      });
    },
  );

  test.skipIf(!subject.runnable)(
    `e2e (real GPU): fault injection ② a different seed for only ${model}'s practical seat's second run turns the determinism check red`,
    async () => {
      const source = assetsSource(subject);
      const first = await observeStep1(source, model, PRACTICAL, FAULT_CASE, SEED);
      const second = await observeStep1(source, model, PRACTICAL, FAULT_CASE, SEED + 1);
      assertThrows(
        () => assertBitIdentical(first.latent, second.latent, "fault injection ②"),
        Error,
        "not bit-identical",
      );
    },
  );
}
