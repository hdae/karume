// The applicability check of admission (`sessionOptionApplicability`,
// `runtime/src/runtime/option-applicability.ts`) on **every preset of the distribution mirrors**
// (`models/*/karume.json`): only part 0 of each component's container is read (the graph and its
// binding table), no weight block and no GPU.
//
// Each preset is judged as a family admits options: per receiving Session (the components a family
// hands a preset's options to — {@link RECEIVERS}), under the union rule — an option is refused when
// any receiving Session refuses it, and accepted when at least one has a place for it. It pins:
//
// - every distributed preset's declared `session` is accepted (a refusal here would make an asset
//   already published unreadable);
// - per family and per option case, how many presets the check accepts, finds no place for, or
//   refuses structurally. The rows are grouped by how they stand against the per-family acceptance
//   tables (`FamilySessionPolicy` in `packages/models/src/session/options.ts`, which accept or refuse
//   a key for every preset of a family): {@link NEWLY_ACCEPTED} (the table refuses the key, the check
//   accepts at least one preset), {@link NEWLY_REJECTED} (the table accepts the key, the check
//   refuses at least one) and {@link UNCHANGED}.
//
// `numerics` is not judged (a level admits strategies and demands none), so `numerics: "reorder"`
// is accepted by every family, where the tables accept it for Gemma 4 only.
//
// On a machine without the mirrors it **SKIPs explicitly** with a reason (the shape with no mirror
// at all is FAILed by `runtime/tests/distribution_gate_test.ts`).

import { isNotFound, readDir, readTextFile } from "@karume/test-support/fs";
import { test } from "vite-plus/test";
import { assertEquals } from "@std/assert";
import type { IrGraph } from "../../runtime/src/format/ir.ts";
import {
  type ApplicabilityKey,
  sessionOptionApplicability,
} from "../../runtime/src/runtime/option-applicability.ts";
import type { SessionOptions } from "../../runtime/src/runtime/session-types.ts";
import {
  planWeightResidency,
  type WeightResidency,
} from "../../runtime/src/runtime/weight-residency.ts";
import type { ContainerManifest } from "../../runtime/tests/helpers/container-graph.ts";
import { readDistributionGraph } from "./helpers/fusion-counts.ts";

const MODELS_ROOT = new URL("../../../models/", import.meta.url);

/** The owner of the published distributions: a cross-repo reference `hdae/<name>` is `models/<name>`. */
const MIRROR_OWNER = "hdae";

/** What a receiving component is handed: every option, or only the keys listed. */
type Received = "all" | readonly ApplicabilityKey[];

/**
 * The manifest's pipeline name → the options each of its components receives (absent: none), as
 * the family's pipeline routes them: anima's transformer, BiRefNet's matte, Depth Anything's depth,
 * EmbeddingGemma's three encoders, Gemma 4's model and drafter, Irodori's two DiT graphs, MOSS-Image's
 * DiT pair (its text refiner runs in f32), SBV2's front and voice (its text encoder takes none),
 * SigLIP2's vision tower, the umT5 encoder, and Wan's DiT with `convCompute` alone for its VAE
 * decoders.
 *
 * MUST: an unknown pipeline name fails rather than SKIPs — a family added without its routing would
 * otherwise go unjudged.
 */
const RECEIVERS: Readonly<Record<string, (component: string) => Received | undefined>> = {
  anima: (component) => (component === "transformer" ? "all" : undefined),
  birefnet: (component) => (component === "matte" ? "all" : undefined),
  "depth-anything": (component) => (component === "depth" ? "all" : undefined),
  embeddinggemma: (component) =>
    ["model", "vision", "audio"].includes(component) ? "all" : undefined,
  gemma4: (component) => (component === "model" || component === "drafter" ? "all" : undefined),
  "gemma4-qat": (component) =>
    component === "model" || component === "drafter" ? "all" : undefined,
  irodori: (component) => (component === "dit" || component === "dit_context" ? "all" : undefined),
  "moss-image": (component) =>
    component === "dit" || component === "dit_skip22" ? "all" : undefined,
  sbv2: (component) => (component === "front" || component === "voice" ? "all" : undefined),
  siglip2: (component) => (component === "vision" ? "all" : undefined),
  "umt5-encoder": (component) => (component === "text_encoder" ? "all" : undefined),
  "wan-ti2v": (component) =>
    component === "transformer"
      ? "all"
      : component.startsWith("vae_decoder")
        ? ["convCompute"]
        : undefined,
};

/**
 * The component that lends each borrowing component its shared initializers (the same preset's): a
 * borrower is judged with its lender's graph, as it runs with its lender's weights.
 */
const LENDERS: Readonly<Record<string, string>> = {
  drafter: "model",
  dit_skip22: "dit",
  vae_decoder_first_32: "vae_decoder_first",
  vae_decoder_next_32: "vae_decoder_next",
};

/** The borrowing components on i8 weights, and the option whose own places they are held to. */
const BORROWER_OPTIONS: Readonly<Record<string, "linearCompute" | "convCompute">> = {
  dit_skip22: "linearCompute",
  vae_decoder_first_32: "convCompute",
  vae_decoder_next_32: "convCompute",
};

/**
 * The option cases: each sets one option at a value other than its reference value, with what that
 * value requires. `fullStateStorage` is an explicit option of Gemma 4 alone, so it is judged there
 * only.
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

/** One receiving Session of a preset: its graph, residency plans and the options it is handed. */
type Receiver = {
  readonly component: string;
  readonly graph: IrGraph;
  readonly residency: ReadonlyMap<string, WeightResidency>;
  /** The lender's graph, for a component that borrows weights. */
  readonly lender: IrGraph | undefined;
  readonly received: Received;
};

/** The verdict of one case on one preset under the union rule (a structural refusal outranks). */
const verdictOf = (
  receivers: readonly Receiver[],
  options: SessionOptions,
): "accepted" | "noPlace" | "structural" => {
  const keys = new Set<ApplicabilityKey>();
  const judgements = receivers.flatMap((receiver) =>
    sessionOptionApplicability(receiver.graph, receiver.residency, options, receiver.lender).filter(
      (judgement) => receiver.received === "all" || receiver.received.includes(judgement.key),
    ),
  );
  for (const judgement of judgements) keys.add(judgement.key);
  if (judgements.some((judgement) => judgement.refusal !== undefined)) return "structural";
  const placed = [...keys].every((key) =>
    judgements.some((judgement) => judgement.key === key && judgement.places > 0),
  );
  return placed ? "accepted" : "noPlace";
};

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
    const graphs = new Map<string, IrGraph>();
    const counts = new Map<string, [number, number, number]>();
    const declaredRefusals: string[] = [];
    // A borrower's own a8 places (the DiT pair's `dit_skip22`, the Wan `_32` decoders): true on its
    // own graph, not only through the union with its lender.
    const borrowerPlaces: string[] = [];
    let presets = 0;
    for (const [mirror, manifest] of MIRRORS) {
      const root = new URL(`${mirror}/`, MODELS_ROOT);
      for (const [model, entry] of Object.entries(manifest.models)) {
        const family = entry.pipeline.split("/")[0];
        if (!Object.hasOwn(RECEIVERS, family)) {
          throw new Error(`${mirror}: no routing for pipeline '${family}' (add it to RECEIVERS)`);
        }
        for (const [quantName, quant] of Object.entries(entry.quants)) {
          presets += 1;
          const graphOf = async (component: string): Promise<IrGraph> => {
            const key = `${mirror}/${model}/${component}/${quant.weights[component]}`;
            const cached = graphs.get(key);
            if (cached !== undefined) return cached;
            const graph = await readDistributionGraph(
              root,
              manifest,
              model,
              component,
              quant.weights[component],
              roots,
            );
            graphs.set(key, graph);
            return graph;
          };
          const sessions: Receiver[] = [];
          for (const component of Object.keys(quant.weights)) {
            const received = RECEIVERS[family](component);
            if (received === undefined) continue;
            const graph = await graphOf(component);
            const lender = Object.hasOwn(LENDERS, component) ? LENDERS[component] : undefined;
            sessions.push({
              component,
              graph,
              residency: planWeightResidency(graph),
              lender: lender === undefined ? undefined : await graphOf(lender),
              received,
            });
          }
          const where = `${mirror} ${model} '${quantName}'`;
          for (const session of sessions) {
            const option = Object.hasOwn(BORROWER_OPTIONS, session.component)
              ? BORROWER_OPTIONS[session.component]
              : undefined;
            if (option === undefined || quant.weights[session.component] !== "i8") continue;
            const [judgement] = sessionOptionApplicability(
              session.graph,
              session.residency,
              { [option]: "a8" },
              session.lender,
            );
            borrowerPlaces.push(
              `${where} ${session.component} ${option}=a8 places=${judgement.places}`,
            );
          }
          const declared = verdictOf(sessions, quant.session ?? {});
          if (declared !== "accepted") declaredRefusals.push(`${where}: ${declared}`);
          for (const [name, options] of Object.entries(CASES)) {
            if (Object.hasOwn(EXPLICIT_ONLY, name) && !EXPLICIT_ONLY[name].includes(family))
              continue;
            const cell = `${family}\t${name}`;
            const count = counts.get(cell) ?? [0, 0, 0];
            const verdict = verdictOf(sessions, options);
            count[verdict === "accepted" ? 0 : verdict === "noPlace" ? 1 : 2] += 1;
            counts.set(cell, count);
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
    assertEquals(
      [...counts].map(([cell, count]) => `${cell}\t${count.join("/")}`).sort(),
      [...NEWLY_ACCEPTED, ...NEWLY_REJECTED, ...UNCHANGED]
        .map(([family, option, ...count]) => `${family}\t${option}\t${count.join("/")}`)
        .sort(),
    );
  },
);
