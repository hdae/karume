// The applicability check of admission (`resolveSessionOptions`,
// `packages/models/src/session/options.ts`, over `sessionOptionApplicability`,
// `runtime/src/runtime/option-applicability.ts`) on **every preset of the distribution mirrors**
// (`models/*/karume.json`): only part 0 of each component's container is read (the graph and its
// binding table), no weight block and no GPU.
//
// Each preset is judged as its family's admission judges it: on the receiving Sessions the family's
// own routing gives (`*_SESSION_ROUTING`, by pipeline name in
// `packages/models/tests/helpers/session-routing.ts`), every component of the preset that the routing
// lists — as a load that opens all of them — a borrower with its lender's graph, under the union
// rule: an option is refused when any receiving Session cannot run it, and accepted when at least
// one has a place for it. It pins:
//
// - every distributed preset's declared `session` is accepted (a refusal here would make an asset
//   already published unreadable);
// - per family and per option case, how many presets admission accepts, finds no place for, or
//   refuses structurally. The rows are grouped by how they stand against the per-family acceptance
//   tables the derived check replaced (2026-11-28 — a table accepted or refused a key for every
//   preset of a family): {@link NEWLY_ACCEPTED} (the table refused the key, the check accepts at
//   least one preset), {@link NEWLY_REJECTED} (the table accepted the key, the check refuses at least
//   one) and {@link UNCHANGED};
// - a borrower's own places: true on its graph alone, not only through the union with its lender;
// - the same on the Sessions a **default load** opens (no option that opens a component —
//   `OPENED_ON_REQUEST` in `helpers/preset-receivers.ts`): every declared `session` is accepted
//   there too, and the cells where its verdicts differ from those with every component opened are
//   pinned in {@link DEFAULT_LOAD} (Gemma 4 opens its drafter only under `speculative`, so its
//   float-target presets accept `linearCompute: "a8"` only with the int8 drafter, and accept `"f16"`
//   without it).
//
// `numerics` is not judged (a level admits strategies and demands none), so `numerics: "reorder"`
// is accepted by every family, where the tables accepted it for Gemma 4 only.
//
// On a machine without the mirrors it **SKIPs explicitly** with a reason (the shape with no mirror
// at all is FAILed by `runtime/tests/distribution_gate_test.ts`).

import { isNotFound, readDir, readTextFile } from "@karume/test-support/fs";
import { test } from "vite-plus/test";
import { assertEquals } from "@std/assert";
import type { IrGraph } from "../../runtime/src/format/ir.ts";
import { sessionOptionApplicability } from "../../runtime/src/runtime/option-applicability.ts";
import type { SessionOptions } from "../../runtime/src/runtime/session-types.ts";
import { planWeightResidency } from "../../runtime/src/runtime/weight-residency.ts";
import type { ContainerManifest } from "../../runtime/tests/helpers/container-graph.ts";
import {
  assertExplicitOptionsApplicable,
  type ReceivingSession,
  resolveSessionOptions,
} from "../../models/src/session/options.ts";
import { type PresetLoad, presetReceivers } from "./helpers/preset-receivers.ts";

const MODELS_ROOT = new URL("../../../models/", import.meta.url);

/** The owner of the published distributions: a cross-repo reference `hdae/<name>` is `models/<name>`. */
const MIRROR_OWNER = "hdae";

/** The borrowing components on i8 weights, and the option whose own places they are held to. */
const BORROWER_OPTIONS: Readonly<Record<string, "linearCompute" | "convCompute">> = {
  dit_skip22: "linearCompute",
  vae_decoder_first_32: "convCompute",
  vae_decoder_next_32: "convCompute",
};

/**
 * The option cases: each sets one option at a value other than its reference value, with what that
 * value requires. `fullStateStorage` is an explicit option of Gemma 4 alone, outside the manifest
 * vocabulary (`resolveSessionOptions` does not take it), so it is judged there only, as Gemma 4's
 * admission judges it (`assertExplicitOptionsApplicable`, the same union rule).
 */
const CASES: Readonly<Record<string, SessionOptions>> = {
  "linearCompute=a8": { linearCompute: "a8" },
  "linearCompute=f16": { linearCompute: "f16" },
  "convCompute=a8": { convCompute: "a8" },
  "attentionCompute=a8": { attentionCompute: "a8" },
  "attentionCompute=f16": { attentionCompute: "f16" },
  "attentionScoreStorage=f16": { attentionScoreStorage: "f16" },
  "attentionScoreStorage=none": { attentionCompute: "a8", attentionScoreStorage: "none" },
  "packedStaticQuantize=true": { numerics: { level: "reorder" }, packedStaticQuantize: true },
  "integerGemv=true": {
    numerics: { level: "reorder" },
    packedStaticQuantize: true,
    integerGemv: true,
  },
  "fullStateStorage=f16": { fullStateStorage: "f16" },
};
const EXPLICIT_ONLY: Readonly<Record<string, readonly string[]>> = {
  "fullStateStorage=f16": ["gemma4", "gemma4-qat"],
};

/** One row: family, case, then the presets accepted, without a place, and refused structurally. */
type Row = readonly [
  family: string,
  option: string,
  accepted: number,
  noPlace: number,
  structural: number,
];

/** The table refuses the key; the check accepts at least one preset. */
const NEWLY_ACCEPTED: readonly Row[] = [
  ["birefnet", "linearCompute=f16", 6, 0, 0],
  ["depth-anything", "linearCompute=f16", 1, 0, 0],
  ["embeddinggemma", "linearCompute=a8", 1, 1, 0],
  ["embeddinggemma", "linearCompute=f16", 1, 0, 1],
  ["embeddinggemma", "attentionCompute=f16", 2, 0, 0],
  ["embeddinggemma", "attentionScoreStorage=f16", 2, 0, 0],
  ["gemma4", "linearCompute=a8", 12, 0, 0],
  ["siglip2", "linearCompute=f16", 2, 0, 0],
  ["umt5-encoder", "linearCompute=a8", 1, 0, 0],
];

/**
 * The table accepts the key; the check refuses at least one preset: a value with no place (it would
 * change nothing) or one that fails at the first run today (linearCompute `"f16"` on i8 / i4
 * weights).
 */
const NEWLY_REJECTED: readonly Row[] = [
  ["anima", "linearCompute=a8", 32, 16, 0],
  ["anima", "linearCompute=f16", 16, 0, 32],
  ["gemma4", "packedStaticQuantize=true", 0, 12, 0],
  ["gemma4", "integerGemv=true", 0, 12, 0],
  ["gemma4-qat", "integerGemv=true", 3, 3, 0],
  ["irodori", "linearCompute=a8", 12, 7, 0],
  ["irodori", "linearCompute=f16", 7, 0, 12],
  ["moss-image", "linearCompute=f16", 0, 0, 2],
  ["sbv2", "linearCompute=a8", 16, 4, 0],
  ["sbv2", "linearCompute=f16", 4, 0, 16],
  ["wan-ti2v", "linearCompute=f16", 0, 0, 5],
  ["wan-ti2v", "convCompute=a8", 2, 3, 0],
];

/** The check agrees with the table for every preset of the family. */
const UNCHANGED: readonly Row[] = [
  ["anima", "convCompute=a8", 0, 48, 0],
  ["anima", "attentionCompute=a8", 48, 0, 0],
  ["anima", "attentionCompute=f16", 48, 0, 0],
  ["anima", "attentionScoreStorage=f16", 48, 0, 0],
  ["anima", "attentionScoreStorage=none", 48, 0, 0],
  ["anima", "packedStaticQuantize=true", 0, 48, 0],
  ["anima", "integerGemv=true", 0, 48, 0],
  ["birefnet", "linearCompute=a8", 0, 6, 0],
  ["birefnet", "convCompute=a8", 0, 6, 0],
  ["birefnet", "attentionCompute=a8", 0, 6, 0],
  ["birefnet", "attentionCompute=f16", 0, 6, 0],
  ["birefnet", "attentionScoreStorage=f16", 0, 6, 0],
  ["birefnet", "attentionScoreStorage=none", 0, 6, 0],
  ["birefnet", "packedStaticQuantize=true", 0, 6, 0],
  ["birefnet", "integerGemv=true", 0, 6, 0],
  ["depth-anything", "linearCompute=a8", 0, 1, 0],
  ["depth-anything", "convCompute=a8", 0, 1, 0],
  ["depth-anything", "attentionCompute=a8", 0, 1, 0],
  ["depth-anything", "attentionCompute=f16", 0, 1, 0],
  ["depth-anything", "attentionScoreStorage=f16", 0, 1, 0],
  ["depth-anything", "attentionScoreStorage=none", 0, 1, 0],
  ["depth-anything", "packedStaticQuantize=true", 0, 1, 0],
  ["depth-anything", "integerGemv=true", 0, 1, 0],
  ["embeddinggemma", "convCompute=a8", 0, 2, 0],
  ["embeddinggemma", "attentionCompute=a8", 0, 0, 2],
  ["embeddinggemma", "attentionScoreStorage=none", 0, 0, 2],
  ["embeddinggemma", "packedStaticQuantize=true", 0, 2, 0],
  ["embeddinggemma", "integerGemv=true", 0, 2, 0],
  ["gemma4", "linearCompute=f16", 0, 0, 12],
  ["gemma4", "convCompute=a8", 0, 12, 0],
  ["gemma4", "attentionCompute=a8", 0, 0, 12],
  ["gemma4", "attentionCompute=f16", 0, 0, 12],
  ["gemma4", "attentionScoreStorage=f16", 0, 0, 12],
  ["gemma4", "attentionScoreStorage=none", 0, 0, 12],
  ["gemma4", "fullStateStorage=f16", 12, 0, 0],
  ["gemma4-qat", "linearCompute=a8", 0, 0, 6],
  ["gemma4-qat", "linearCompute=f16", 0, 0, 6],
  ["gemma4-qat", "convCompute=a8", 0, 6, 0],
  ["gemma4-qat", "attentionCompute=a8", 0, 0, 6],
  ["gemma4-qat", "attentionCompute=f16", 0, 0, 6],
  ["gemma4-qat", "attentionScoreStorage=f16", 0, 0, 6],
  ["gemma4-qat", "attentionScoreStorage=none", 0, 0, 6],
  ["gemma4-qat", "packedStaticQuantize=true", 6, 0, 0],
  ["gemma4-qat", "fullStateStorage=f16", 6, 0, 0],
  ["irodori", "convCompute=a8", 0, 19, 0],
  ["irodori", "attentionCompute=a8", 0, 19, 0],
  ["irodori", "attentionCompute=f16", 0, 19, 0],
  ["irodori", "attentionScoreStorage=f16", 0, 19, 0],
  ["irodori", "attentionScoreStorage=none", 0, 19, 0],
  ["irodori", "packedStaticQuantize=true", 0, 19, 0],
  ["irodori", "integerGemv=true", 0, 19, 0],
  ["moss-image", "linearCompute=a8", 2, 0, 0],
  ["moss-image", "convCompute=a8", 0, 2, 0],
  ["moss-image", "attentionCompute=a8", 2, 0, 0],
  ["moss-image", "attentionCompute=f16", 2, 0, 0],
  ["moss-image", "attentionScoreStorage=f16", 2, 0, 0],
  ["moss-image", "attentionScoreStorage=none", 2, 0, 0],
  ["moss-image", "packedStaticQuantize=true", 0, 2, 0],
  ["moss-image", "integerGemv=true", 0, 2, 0],
  ["sbv2", "convCompute=a8", 0, 20, 0],
  ["sbv2", "attentionCompute=a8", 0, 20, 0],
  ["sbv2", "attentionCompute=f16", 0, 20, 0],
  ["sbv2", "attentionScoreStorage=f16", 0, 20, 0],
  ["sbv2", "attentionScoreStorage=none", 0, 20, 0],
  ["sbv2", "packedStaticQuantize=true", 0, 20, 0],
  ["sbv2", "integerGemv=true", 0, 20, 0],
  ["siglip2", "linearCompute=a8", 0, 2, 0],
  ["siglip2", "convCompute=a8", 0, 2, 0],
  ["siglip2", "attentionCompute=a8", 0, 2, 0],
  ["siglip2", "attentionCompute=f16", 0, 2, 0],
  ["siglip2", "attentionScoreStorage=f16", 0, 2, 0],
  ["siglip2", "attentionScoreStorage=none", 0, 2, 0],
  ["siglip2", "packedStaticQuantize=true", 0, 2, 0],
  ["siglip2", "integerGemv=true", 0, 2, 0],
  ["umt5-encoder", "linearCompute=f16", 0, 0, 1],
  ["umt5-encoder", "convCompute=a8", 0, 1, 0],
  ["umt5-encoder", "attentionCompute=a8", 0, 1, 0],
  ["umt5-encoder", "attentionCompute=f16", 0, 1, 0],
  ["umt5-encoder", "attentionScoreStorage=f16", 0, 1, 0],
  ["umt5-encoder", "attentionScoreStorage=none", 0, 1, 0],
  ["umt5-encoder", "packedStaticQuantize=true", 0, 1, 0],
  ["umt5-encoder", "integerGemv=true", 0, 1, 0],
  ["wan-ti2v", "linearCompute=a8", 5, 0, 0],
  ["wan-ti2v", "attentionCompute=a8", 5, 0, 0],
  ["wan-ti2v", "attentionCompute=f16", 5, 0, 0],
  ["wan-ti2v", "attentionScoreStorage=f16", 5, 0, 0],
  ["wan-ti2v", "attentionScoreStorage=none", 5, 0, 0],
  ["wan-ti2v", "packedStaticQuantize=true", 0, 5, 0],
  ["wan-ti2v", "integerGemv=true", 0, 5, 0],
];

/**
 * The cells whose counts on the Sessions a default load opens differ from the ones above (every
 * component opened). Every other cell counts the same on both loads.
 */
const DEFAULT_LOAD: readonly Row[] = [
  // Without the drafter: the 4 presets with a float target have no place for "a8" and accept "f16";
  // the 8 with an int target take "a8" and refuse "f16". With it, the int8 drafter gives every preset
  // an "a8" place and refuses "f16".
  ["gemma4", "linearCompute=a8", 8, 4, 0],
  ["gemma4", "linearCompute=f16", 4, 0, 8],
];

type Verdict = "accepted" | "noPlace" | "structural";

/** The verdict of one admission call, read from what it throws. */
const verdictOfCall = (call: () => unknown): Verdict => {
  try {
    call();
    return "accepted";
  } catch (error) {
    if (!(error instanceof Error)) throw error;
    if (error.message.includes(" cannot run on '")) return "structural";
    if (error.message.includes(" has no effect: ")) return "noPlace";
    throw error;
  }
};

/**
 * The verdict admission gives one case on one preset: `resolveSessionOptions` with the case as the
 * explicit settings (and `declared` as the declaration).
 */
const verdictOf = (
  receivers: readonly ReceivingSession[],
  declared: SessionOptions,
  explicit: SessionOptions,
  where: string,
): Verdict => verdictOfCall(() => resolveSessionOptions(receivers, declared, explicit, where));

/** The verdict of a key outside the vocabulary (`fullStateStorage`), as Gemma 4's admission judges it. */
const explicitVerdictOf = (
  receivers: readonly ReceivingSession[],
  options: SessionOptions,
  where: string,
): Verdict => verdictOfCall(() => assertExplicitOptionsApplicable(receivers, options, where));

/**
 * Reads one mirror's manifest (`undefined` when there is none).
 *
 * MUST: anything other than NotFound propagates — folding an I/O failure into "no mirror" would
 * turn a check that never ran green under the guise of a SKIP.
 */
const readMirror = async (dir: URL): Promise<MirrorManifest | undefined> => {
  try {
    return JSON.parse(await readTextFile(new URL("karume.json", dir)));
  } catch (cause) {
    if (isNotFound(cause)) return undefined;
    throw cause;
  }
};

type MirrorManifest = ContainerManifest & {
  readonly models: Readonly<
    Record<
      string,
      {
        readonly pipeline: string;
        readonly quants: Readonly<
          Record<
            string,
            {
              readonly weights: Readonly<Record<string, string>>;
              readonly session?: SessionOptions;
            }
          >
        >;
      }
    >
  >;
};

const listMirrors = async (): Promise<readonly (readonly [string, MirrorManifest])[]> => {
  const mirrors: (readonly [string, MirrorManifest])[] = [];
  try {
    for await (const entry of readDir(MODELS_ROOT)) {
      if (!entry.isDirectory) continue;
      const manifest = await readMirror(new URL(`${entry.name}/`, MODELS_ROOT));
      if (manifest !== undefined) mirrors.push([entry.name, manifest]);
    }
  } catch (cause) {
    if (!isNotFound(cause)) throw cause;
  }
  return mirrors.sort(([a], [b]) => a.localeCompare(b));
};

const MIRRORS = await listMirrors();
if (MIRRORS.length === 0) {
  console.warn(
    `[karume] ${MODELS_ROOT.pathname} has no distribution-mirror karume.json, so the applicability` +
      " check on every distributed preset is SKIPped",
  );
}

test.skipIf(MIRRORS.length === 0)(
  "every distributed preset is accepted, and each option case stands as pinned per family",
  async () => {
    const roots = new Map<string, URL>(
      MIRRORS.map(([name]) => [`${MIRROR_OWNER}/${name}`, new URL(`${name}/`, MODELS_ROOT)]),
    );
    const counts: Readonly<Record<PresetLoad, Map<string, [number, number, number]>>> = {
      "every component": new Map(),
      default: new Map(),
    };
    const declaredRefusals: string[] = [];
    // A borrower's own a8 places (the DiT pair's `dit_skip22`, the Wan `_32` decoders): true on its
    // own graph, not only through the union with its lender.
    const borrowerPlaces: string[] = [];
    let presets = 0;
    for (const [mirror, manifest] of MIRRORS) {
      const source = {
        root: new URL(`${mirror}/`, MODELS_ROOT),
        manifest,
        mirrors: roots,
        cache: new Map<string, IrGraph>(),
      };
      for (const [model, entry] of Object.entries(manifest.models)) {
        const family = entry.pipeline.split("/")[0];
        for (const [quantName, quant] of Object.entries(entry.quants)) {
          presets += 1;
          const where = `${mirror} ${model} '${quantName}'`;
          // The family's routing (an unknown pipeline name fails there rather than SKIPs).
          const receivers = await presetReceivers(source, family, model, quant.weights);
          const loads: Readonly<Record<PresetLoad, readonly ReceivingSession[]>> = {
            "every component": receivers,
            default: await presetReceivers(source, family, model, quant.weights, "default"),
          };
          for (const receiver of receivers) {
            const option = Object.hasOwn(BORROWER_OPTIONS, receiver.role)
              ? BORROWER_OPTIONS[receiver.role]
              : undefined;
            if (option === undefined || quant.weights[receiver.role] !== "i8") continue;
            const [judgement] = sessionOptionApplicability(
              receiver.graph,
              planWeightResidency(receiver.graph),
              { [option]: "a8" },
              receiver.lender,
            );
            borrowerPlaces.push(
              `${where} ${receiver.role} ${option}=a8 places=${judgement.places}`,
            );
          }
          for (const load of ["every component", "default"] as const) {
            const loaded = loads[load];
            const declared = verdictOf(loaded, quant.session ?? {}, {}, where);
            if (declared !== "accepted") declaredRefusals.push(`${where} (${load}): ${declared}`);
            for (const [name, options] of Object.entries(CASES)) {
              if (Object.hasOwn(EXPLICIT_ONLY, name) && !EXPLICIT_ONLY[name].includes(family))
                continue;
              const cell = `${family}\t${name}`;
              const count = counts[load].get(cell) ?? [0, 0, 0];
              const verdict = Object.hasOwn(EXPLICIT_ONLY, name)
                ? explicitVerdictOf(loaded, options, `${where} ${name}`)
                : verdictOf(loaded, {}, options, `${where} ${name}`);
              count[verdict === "accepted" ? 0 : verdict === "noPlace" ? 1 : 2] += 1;
              counts[load].set(cell, count);
            }
          }
        }
      }
    }
    assertEquals(declaredRefusals, []);
    // Do not let a run that read no preset go green.
    if (presets === 0) throw new Error("mirrors exist but not one preset was judged");
    // Every borrower on i8 weights has places of its own (the two MOSS-Image presets' `dit_skip22`,
    // the two `_32` decoders of Wan's two i8 presets).
    assertEquals(
      borrowerPlaces.filter((line) => line.endsWith("places=0")),
      [],
      borrowerPlaces.join("\n"),
    );
    assertEquals(borrowerPlaces.length, 6, borrowerPlaces.join("\n"));
    const lines = (rows: readonly Row[]) =>
      rows.map(([family, option, ...count]) => `${family}\t${option}\t${count.join("/")}`);
    const every = [...NEWLY_ACCEPTED, ...NEWLY_REJECTED, ...UNCHANGED];
    assertEquals(
      [...counts["every component"]].map(([cell, count]) => `${cell}\t${count.join("/")}`).sort(),
      lines(every).sort(),
    );
    // The default load: the cells of DEFAULT_LOAD, and every other cell as with every component.
    const differing = new Set(DEFAULT_LOAD.map(([family, option]) => `${family}\t${option}`));
    assertEquals(
      [...counts.default].map(([cell, count]) => `${cell}\t${count.join("/")}`).sort(),
      lines([
        ...every.filter(([family, option]) => !differing.has(`${family}\t${option}`)),
        ...DEFAULT_LOAD,
      ]).sort(),
    );
    // A row of DEFAULT_LOAD states a difference, not a copy of the row above.
    assertEquals(
      lines(DEFAULT_LOAD).filter((line) => lines(every).includes(line)),
      [],
    );
  },
);
