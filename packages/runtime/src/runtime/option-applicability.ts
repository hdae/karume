/**
 * Whether a Session's numerics options can act on a graph — decided before any weight is read, from
 * the graph's declaration and its weight residency plan alone.
 *
 * For each named option a Session is given at a value other than its reference value, the check
 * returns how many ops of the graph the value selects a kernel for **at some binding** (its places)
 * and, when the graph cannot run the value at all, why (its refusal). A caller that admits options
 * before fetching weights rejects a value with a refusal, and a value without a place (it would
 * change nothing, silently).
 *
 * - **The same predicates as execution.** Every rule is read from the function the recipe builders
 *   and the memory estimate call: `linearComputeViolation` and `linearTakesI8a8` for linear,
 *   `fusedAttentionViolation`, `stateAttentionVariantViolation` and the stage predicates of
 *   `attentionRoute` for attention, `conv3dTapMajorInitializers` for conv3d, the packed and integer
 *   GEMV eligibility (`linearGemvPackedEligible`, `integerGemvVariantFor`) for the packed pairing,
 *   and `slotStateStorage` with `stateStorageDepthViolation` for the full state slots. Nothing here
 *   restates a rule.
 * - **Static facts only.** Op kinds, weight storage, n / k / group and the dimensions the
 *   declaration fixes. A dimension that is symbolic can take any value at some binding: the place
 *   counts where some value of it gives one, and a refusal that reads it is left to the first run
 *   (the rule "falls back silently at the binding of a given run" stays the run's).
 * - **The same on every device.** A predicate that reads a geometry profile (the packed pairing reads
 *   the profile's parallel GEMV rows) counts a place when the default profile or any built-in
 *   profile gives one, so no adapter accepts what another rejects.
 * - **A fusion adds no place and no refusal of its own.** The linear prologue (perf-ledger F-4) folds
 *   a producer only into a linear the selection sends to the i8a8 path and declines elsewhere; the
 *   packed pairing is counted from its own conditions ({@link packedPairing}).
 * - `numerics` is not judged: a level admits strategies and demands none
 *   (SPEC: docs/spec/numerics.md#the-declaration), and what it admits depends on the device's
 *   geometry profile. A reference value (`"f32"`, `false`) selects nothing and is not judged either.
 *
 * Borrowed weights (`seat: "shared"`) have the lender's storage, which the graph does not hold: a
 * rule that reads the storage skips them, and a caller judges them on the lender's graph.
 *
 * NOTE: pure and device-free (no import touches the GPU). Not part of the public surface of mod.ts
 * (ADR 0008).
 */

import { attentionPvI8a8Eligible, attentionQkI8a8Eligible } from "../kernels/attention-i8a8.ts";
import { attentionOnlineI8a8Eligible } from "../kernels/attention-online-i8a8.ts";
import { DEFAULT_GEOMETRY_PROFILE, resolveGeometryProfile } from "../kernels/geometry-profile.ts";
import { BUILTIN_GEOMETRY_PROFILES } from "../kernels/geometry-profiles/index.ts";
import {
  isFloatStorage,
  LINEAR_GEMV_PARALLEL_MAX_ROWS,
  type LinearGemvChoices,
  linearGemvPackedEligible,
} from "../kernels/linear-gemv.ts";
import { integerGemvVariantFor } from "../kernels/linear-gemv-integer.ts";
import { attentionScoreUsesF16 } from "../kernels/score-storage.ts";
import { slotStateStorage, stateStorageDepthViolation } from "../kernels/state-storage.ts";
import type { IrDim, IrDtype, IrGraph, IrNode } from "../format/ir.ts";
import { attentionBand, staticQuantizeScale, stateReadonly } from "../ops/attrs.ts";
import { ATTENTION_OP, CONV3D_OP, LINEAR_OP, STATIC_QUANTIZE_OP } from "../ops/names.ts";
import { type AttentionSeats, attentionRoute, UNREAD_ATTENTION_DEVICE } from "./attention-route.ts";
import { slidingSlotWindows } from "./generation-context.ts";
import { linearTakesI8a8 } from "./linear-route.ts";
import { linearComputeViolation, type LinearComputeFacts } from "./linear-strategies.ts";
import { conv3dTapMajorInitializers } from "./plan.ts";
import {
  fusedAttentionViolation,
  stateAttentionVariantViolation,
} from "./recipe-builders/attention.ts";
import { plannedResidentWeights } from "./session-fusion-context.ts";
import { executionKnobDefaults } from "./session-options-check.ts";
import type { SessionOptions } from "./session-types.ts";
import type { WeightResidency } from "./weight-residency.ts";

/** The options the check judges: the named approximations of `SessionOptions`. */
export type ApplicabilityKey =
  | "linearCompute"
  | "convCompute"
  | "attentionCompute"
  | "attentionScoreStorage"
  | "fullStateStorage"
  | "packedStaticQuantize"
  | "integerGemv";

/** The judgement of one option at one value on one graph. */
export type OptionApplicability = {
  readonly key: ApplicabilityKey;
  readonly value: string | boolean;
  /** The ops the value selects a kernel for at some binding (0: none at any binding). */
  readonly places: number;
  /** Why the graph cannot run the value at all, at any binding (absent: it can). */
  readonly refusal?: string;
};

/**
 * How many values a symbolic dimension is tried at (1 to this). The predicates read a dimension
 * modulo 4 or 64, its sign, or a bound of 128 (the online kernel's head depth), so these cover every
 * value they tell apart.
 */
const SYMBOLIC_SAMPLES = 128;

/** A declared dimension as a number, `undefined` when it is symbolic. */
const staticDim = (dim: IrDim | undefined): number | undefined =>
  typeof dim === "number" ? dim : undefined;

/** The values a declared dimension takes at some binding: itself, or the samples. */
const dimValues = (dim: IrDim | undefined): readonly number[] =>
  typeof dim === "number"
    ? [dim]
    : Array.from({ length: SYMBOLIC_SAMPLES }, (_, index) => index + 1);

/** The row counts `numel(shape[:-1])` reaches in the parallel GEMV's range 1..8 at some binding. */
const gemvRows = (shape: readonly IrDim[]): readonly number[] => {
  const lead = shape.slice(0, -1);
  const fixed = lead.reduce<number>(
    (product, dim) => product * (typeof dim === "number" ? dim : 1),
    1,
  );
  const rows = Array.from({ length: LINEAR_GEMV_PARALLEL_MAX_ROWS }, (_, index) => index + 1);
  return lead.every((dim) => typeof dim === "number")
    ? rows.filter((m) => m === fixed)
    : rows.filter((m) => m % fixed === 0);
};

/** The GEMV choices of the default profile and of every built-in one. */
const gemvChoicesOfEveryProfile = (): readonly LinearGemvChoices[] => [
  DEFAULT_GEOMETRY_PROFILE.linearGemv,
  ...BUILTIN_GEOMETRY_PROFILES.map((profile) => resolveGeometryProfile(profile).linearGemv),
];

/** One linear node as the rules read it. */
type LinearSite = {
  readonly node: IrNode;
  /** `[x] × [weight]` with the declared dimensions. */
  readonly operands: string;
  /** Its weight's storage, or `undefined` for a borrowed weight (the lender's, unknown here). */
  readonly weight: LinearComputeFacts | undefined;
  readonly n: number;
  /** The row counts of the parallel GEMV's range its input reaches. */
  readonly rows: readonly number[];
  /** Every operand f32 and the bias present (what a packed reader needs besides its weight). */
  readonly plain: boolean;
};

/** One attention node as the rules read it. */
type AttentionSite = {
  readonly where: string;
  readonly form: "fused" | "states" | "readonly";
  readonly heads: IrDim | undefined;
  readonly kvHeads: IrDim | undefined;
  readonly depth: IrDim | undefined;
  readonly cols: IrDim | undefined;
  readonly mask: boolean;
  readonly band: boolean;
};

/** The graph facts every judgement reads, gathered once. */
type GraphFacts = {
  readonly graph: IrGraph;
  /** The declared dtype of a value (an input or an entry of `values`). */
  readonly dtypeOf: (name: string) => IrDtype;
  readonly linears: readonly LinearSite[];
  readonly attentions: readonly AttentionSite[];
  /** The conv3d nodes whose weight the w8a8 kernel takes (reordered at upload under `"a8"`). */
  readonly conv3dW8a8: number;
};

const graphFacts = (
  graph: IrGraph,
  residency: ReadonlyMap<string, WeightResidency>,
): GraphFacts => {
  const declared = (
    name: string,
  ): { readonly dtype: IrDtype; readonly shape: readonly IrDim[] } => {
    const input = graph.inputs.find((spec) => spec.name === name);
    return input ?? graph.values[name];
  };
  const resident = plannedResidentWeights(residency);
  const storageOf = (name: string): LinearComputeFacts["weightStorage"] | "borrowed" => {
    if (residency.get(name)?.seat === "shared") return "borrowed";
    const weight = resident.get(name);
    if (weight === undefined || weight.storage === "i4f16") return "f32";
    return weight.storage;
  };
  const groupOf = (name: string): number | undefined => {
    const weight = resident.get(name);
    return weight?.storage === "i4" ? weight.groupSize : undefined;
  };
  const shapeText = (name: string): string => `[${declared(name).shape.join(",")}]`;
  const tapMajor = conv3dTapMajorInitializers(graph);
  const linears: LinearSite[] = [];
  const attentions: AttentionSite[] = [];
  let conv3dW8a8 = 0;
  for (const node of graph.nodes) {
    if (node.op === LINEAR_OP) {
      const [n, k] = declared(node.ins[1]).shape.map(Number);
      const storage = storageOf(node.ins[1]);
      linears.push({
        node,
        operands: `${shapeText(node.ins[0])} × ${shapeText(node.ins[1])}`,
        weight:
          storage === "borrowed"
            ? undefined
            : { weightStorage: storage, groupSize: groupOf(node.ins[1]), k },
        n,
        rows: gemvRows(declared(node.ins[0]).shape),
        plain:
          node.ins.length === 3 &&
          [...node.ins, ...node.outs].every((name) => declared(name).dtype === "f32"),
      });
    } else if (node.op === ATTENTION_OP) {
      const where = `nodes (${node.op})`;
      const fused = Object.keys(node.states).length === 0;
      const q = declared(node.ins[0]).shape;
      const k = fused ? declared(node.ins[1]).shape : undefined;
      const readonly = !fused && stateReadonly(node.attrs, where);
      attentions.push({
        where: fused
          ? `attention ${node.ins.slice(0, 3).map(shapeText).join(" × ")}`
          : readonly
            ? `attention (readonly) ${shapeText(node.ins[0])}`
            : `attention (states) ${shapeText(node.ins[0])} × ${shapeText(node.ins[1])}`,
        form: fused ? "fused" : readonly ? "readonly" : "states",
        heads: q[1],
        kvHeads: k?.[1],
        depth: q[3],
        cols: k?.[2],
        mask: fused && node.ins.length >= 4,
        band: fused && attentionBand(node.attrs, where) !== undefined,
      });
    } else if (node.op === CONV3D_OP) {
      const weight = node.ins[1];
      if (tapMajor.has(weight) && storageOf(weight) === "i8") conv3dW8a8 += 1;
    }
  }
  return {
    graph,
    dtypeOf: (name) => declared(name).dtype,
    linears,
    attentions,
    conv3dW8a8,
  };
};

/** The first refusal of a list (sites in graph order). */
const firstRefusal = (refusals: readonly (string | undefined)[]): string | undefined =>
  refusals.find((refusal) => refusal !== undefined);

const judged = (
  key: ApplicabilityKey,
  value: string | boolean,
  places: number,
  refusal: string | undefined,
): OptionApplicability => ({ key, value, places, ...(refusal === undefined ? {} : { refusal }) });

/** `linearCompute` `"a8"` / `"f16"`: the linears it moves, and the weights it cannot run with. */
const linearComputeApplicability = (
  facts: GraphFacts,
  compute: "a8" | "f16",
): OptionApplicability => {
  const sites = facts.linears.flatMap((site) => (site.weight === undefined ? [] : [site.weight]));
  const refusal = firstRefusal(
    facts.linears.map((site) =>
      site.weight === undefined
        ? undefined
        : linearComputeViolation(site.operands, site.weight, compute),
    ),
  );
  const places = sites.filter((weight) =>
    compute === "a8"
      ? linearTakesI8a8(compute, weight.weightStorage, weight.k)
      : isFloatStorage(weight.weightStorage),
  ).length;
  return judged("linearCompute", compute, places, refusal);
};

/**
 * The states-form refusal of one seat, for the attentions that have that form. Each option is judged
 * on a seat with the other attention option at f32, so a refusal names the option it is about.
 */
const stateFormRefusal = (facts: GraphFacts, seats: AttentionSeats): string | undefined =>
  firstRefusal(
    facts.attentions.map((site) =>
      site.form === "fused"
        ? undefined
        : stateAttentionVariantViolation(site.where, site.form, seats),
    ),
  );

/** Whether `predicate` holds at some binding of the two declared dimensions. */
const atSomeBinding = (
  depth: IrDim | undefined,
  cols: IrDim | undefined,
  predicate: (depth: number, cols: number) => boolean,
): boolean => dimValues(depth).some((d) => dimValues(cols).some((n) => predicate(d, n)));

/** The a8 seat with S in f32 — a seat on which `attentionRoute` reads no device fact. */
const A8_SEAT: AttentionSeats = { attentionCompute: "a8", attentionScoreStorage: "f32" };

/**
 * `attentionCompute` `"a8"` / `"f16"`: the fused attentions it moves, and the forms and shapes it
 * cannot run with.
 *
 * Under `"a8"` an attention is a place where ①QK or ③PV takes the i8a8 stage at some binding (the
 * stage predicates of `attentionRoute`). The combination guard of fused attention is asked with the
 * requested mode and the static dimensions; the reduction guard reads the route of the static ones
 * (a seat with S in f32, on which `attentionRoute` reads no device fact).
 */
const attentionComputeApplicability = (
  facts: GraphFacts,
  compute: "a8" | "f16",
): OptionApplicability => {
  const fused = facts.attentions.filter((site) => site.form === "fused");
  const places =
    compute === "f16"
      ? fused.length
      : fused.filter((site) =>
          atSomeBinding(
            site.depth,
            site.cols,
            (d, n) => attentionQkI8a8Eligible(d) || attentionPvI8a8Eligible(n),
          ),
        ).length;
  const shapeRefusal =
    compute !== "a8"
      ? undefined
      : firstRefusal(
          fused.map((site) => {
            const depth = staticDim(site.depth);
            const cols = staticDim(site.cols);
            return fusedAttentionViolation(
              site.where,
              { heads: staticDim(site.heads), kvHeads: staticDim(site.kvHeads), depth, cols },
              {
                i8a8: true,
                mask: site.mask,
                band: site.band,
                // A dimension that is symbolic is not read by its guard, whatever the route says.
                route: attentionRoute(A8_SEAT, depth ?? 0, cols ?? 0, UNREAD_ATTENTION_DEVICE),
              },
            );
          }),
        );
  return judged(
    "attentionCompute",
    compute,
    places,
    firstRefusal([
      stateFormRefusal(facts, { attentionCompute: compute, attentionScoreStorage: "f32" }),
      shapeRefusal,
    ]),
  );
};

/**
 * `attentionScoreStorage` `"f16"` / `"none"`: the fused attentions whose S it stores in f16 or never
 * stores (the online kernel, a place where its shape condition holds at some binding — the device
 * decides between its forms and the fallback, so a device is not consulted), and the forms it cannot
 * run with. The guards of the a8 compute it requires are `attentionCompute`'s.
 */
const scoreStorageApplicability = (
  facts: GraphFacts,
  storage: "f16" | "none",
): OptionApplicability => {
  const eligible = storage === "f16" ? attentionScoreUsesF16 : attentionOnlineI8a8Eligible;
  const places = facts.attentions.filter(
    (site) => site.form === "fused" && atSomeBinding(site.depth, site.cols, eligible),
  ).length;
  return judged(
    "attentionScoreStorage",
    storage,
    places,
    stateFormRefusal(facts, { attentionCompute: "f32", attentionScoreStorage: storage }),
  );
};

/**
 * `fullStateStorage` `"f16"`: the full slots the Session allocates (a sliding slot stays f32, a
 * borrowed one is the lender's), and a slot whose static depth the f16 storage cannot hold.
 */
const fullStateStorageApplicability = (facts: GraphFacts): OptionApplicability => {
  const sliding = slidingSlotWindows(facts.graph);
  const slots = Object.entries(facts.graph.states).filter(
    ([name, slot]) => !slot.external && slotStateStorage("f16", sliding.has(name)) === "f16",
  );
  const refusal = firstRefusal(
    slots.map(([name, slot]) => {
      const depth = staticDim(slot.shape[slot.shape.length - 1]);
      return depth === undefined
        ? undefined
        : stateStorageDepthViolation(`state '${name}'`, depth, "f16");
    }),
  );
  return judged("fullStateStorage", "f16", slots.length, refusal);
};

/**
 * The packed pairing (ADR 0105) on the declaration: the `static_quantize` nodes whose every consumer
 * would read packed int8 words, and, among those consumers, the integer GEMV linears.
 *
 * A consumer reads packed words when it is the activation of a linear on an integer-resident weight
 * whose shape, at a row count its input reaches, takes the packed form of the parallel GEMV
 * (`linearGemvPackedEligible`, on some profile) or, under `integerGemv`, the integer GEMV
 * (`integerGemvVariantFor`) — the two choices the selection reads packed words with. The pairing
 * holds for one profile and one row count at a time, as a Session runs one of each. The other
 * conditions are the pass's (`packedStaticQuantizeValues` in fusion.ts) read from the declaration: not
 * a graph output, f32, a last dimension that is a multiple of 16 and a positive finite scale.
 *
 * NOTE: the pass also leaves out a `static_quantize` a fusion rule takes into its window, which
 * depends on the plan; counting it here errs toward a place.
 */
const packedPairing = (
  facts: GraphFacts,
  integerGemv: boolean,
): { readonly pairs: number; readonly integerLinears: number } => {
  const { graph } = facts;
  const choices = gemvChoicesOfEveryProfile();
  const outputs = new Set(graph.outputs);
  let pairs = 0;
  let integerLinears = 0;
  for (const node of graph.nodes) {
    if (node.op !== STATIC_QUANTIZE_OP) continue;
    const [output] = node.outs;
    const value = graph.values[output];
    const k = staticDim(value.shape[value.shape.length - 1]);
    const scale = staticQuantizeScale(node.attrs, `nodes (${node.op})`);
    const f32 = [...node.ins, ...node.outs].every((name) => facts.dtypeOf(name) === "f32");
    if (outputs.has(output) || !f32 || k === undefined || k <= 0 || k % 16 !== 0) continue;
    if (!Number.isFinite(scale) || scale <= 0) continue;
    const uses = graph.nodes.filter((use) => use.ins.includes(output));
    const readers = facts.linears.filter((site) => site.node.ins[0] === output);
    if (uses.length === 0 || readers.length !== uses.length) continue;
    const integerOf = (site: LinearSite, m: number): boolean =>
      integerGemv &&
      site.weight !== undefined &&
      integerGemvVariantFor(
        site.weight.weightStorage,
        site.weight.groupSize,
        m,
        site.n,
        site.weight.k,
      ) !== undefined;
    const reads = (site: LinearSite, choice: LinearGemvChoices, m: number): boolean => {
      const weight = site.weight;
      if (weight === undefined || !site.plain || isFloatStorage(weight.weightStorage)) return false;
      if (site.node.ins.indexOf(output) !== 0 || site.node.ins.lastIndexOf(output) !== 0)
        return false;
      return (
        integerOf(site, m) ||
        linearGemvPackedEligible(
          choice,
          weight.weightStorage,
          m,
          site.n,
          weight.k,
          weight.groupSize,
        ) !== undefined
      );
    };
    // The readers share their input, so they reach the same row counts.
    const bindings = choices.flatMap((choice) =>
      readers[0].rows.flatMap((m) => (readers.every((site) => reads(site, choice, m)) ? [m] : [])),
    );
    if (bindings.length === 0) continue;
    pairs += 1;
    integerLinears += readers.filter((site) => bindings.some((m) => integerOf(site, m))).length;
  }
  return { pairs, integerLinears };
};

/**
 * The applicability of every named option `options` sets to a value other than its reference value,
 * on one graph (module doc).
 *
 * MUST: `options` has passed `sessionOptionsViolation` (the values are read as checked ones, and the
 * combinations it refuses are not restated here). The judgement of one option reads the others only
 * where its kernels do: the packed pairing reads `integerGemv`.
 *
 * @param residency The graph's weight residency plan (`planWeightResidency`).
 */
export const sessionOptionApplicability = (
  graph: IrGraph,
  residency: ReadonlyMap<string, WeightResidency>,
  options: SessionOptions,
): readonly OptionApplicability[] => {
  const knobs = executionKnobDefaults(options);
  const facts = graphFacts(graph, residency);
  const judgements: OptionApplicability[] = [];
  if (knobs.linearCompute !== "f32") {
    judgements.push(linearComputeApplicability(facts, knobs.linearCompute));
  }
  if (knobs.convCompute !== "f32") {
    judgements.push(judged("convCompute", knobs.convCompute, facts.conv3dW8a8, undefined));
  }
  if (knobs.attentionCompute !== "f32") {
    judgements.push(attentionComputeApplicability(facts, knobs.attentionCompute));
  }
  if (knobs.attentionScoreStorage !== "f32") {
    judgements.push(scoreStorageApplicability(facts, knobs.attentionScoreStorage));
  }
  if (knobs.fullStateStorage !== "f32") judgements.push(fullStateStorageApplicability(facts));
  if (options.packedStaticQuantize === true || options.integerGemv === true) {
    const integerGemv = options.integerGemv === true;
    const { pairs, integerLinears } = packedPairing(facts, integerGemv);
    if (options.packedStaticQuantize === true) {
      judgements.push(judged("packedStaticQuantize", true, pairs, undefined));
    }
    if (integerGemv) judgements.push(judged("integerGemv", true, integerLinears, undefined));
  }
  return judgements;
};
