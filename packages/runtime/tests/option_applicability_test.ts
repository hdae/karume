/**
 * The applicability check of admission (`src/runtime/option-applicability.ts`): for each named
 * option a Session is given, how many ops of a graph it moves at some binding and why the graph
 * cannot run it at all — read from the declaration and the weight residency plan, with execution's
 * own predicates. No GPU and no weight byte.
 *
 * Each case names in its doc comment the one-line fault that turns it red.
 */

import { assert, assertEquals, assertThrows } from "@std/assert";
import { describe, it } from "vite-plus/test";
import { DEFAULT_GEOMETRY_PROFILE } from "../src/kernels/geometry-profile.ts";
import { QUANTIZE_ROWS_PROLOGUE_MAX_DIM } from "../src/kernels/quantize-rows.ts";
import { LINEAR_I8A8_MAX_K, LINEAR_W4A8_MAX_GROUP } from "../src/kernels/linear-i8a8.ts";
import type { IrGraph } from "../src/format/ir.ts";
import { FUSION_RULES, type FusionWeightLayout, planFusions } from "../src/runtime/fusion.ts";
import {
  type ApplicabilityKey,
  memoizedOptionApplicability,
  type OptionApplicability,
  sessionOptionApplicability,
} from "../src/runtime/option-applicability.ts";
import { countUses, ExecutionError, planGraph } from "../src/runtime/plan.ts";
import type { SessionOptions } from "../src/runtime/session-types.ts";
import { planWeightResidency } from "../src/runtime/weight-residency.ts";
import { fullStateGraph } from "./helpers/full-state-graph.ts";
import { mergeGraph, type StorageMap } from "./helpers/merged-graph.ts";
import type { DeclarationJson } from "./helpers/model-fixture.ts";

type Dim = number | string;

/** Every judgement the check returns for `options` on the graph. */
const judgementsOf = (graph: IrGraph, options: SessionOptions): readonly OptionApplicability[] =>
  sessionOptionApplicability(graph, planWeightResidency(graph), options);

/** The judgement of one key, failing when the check returned none for it. */
const judgementOf = (
  graph: IrGraph,
  options: SessionOptions,
  key: ApplicabilityKey,
): OptionApplicability => {
  const found = judgementsOf(graph, options).find((judgement) => judgement.key === key);
  assert(found !== undefined, `no judgement of ${key}`);
  return found;
};

/** The refusal of one key, failing when there is none. */
const refusalOf = (graph: IrGraph, options: SessionOptions, key: ApplicabilityKey): string => {
  const { refusal } = judgementOf(graph, options, key);
  assert(refusal !== undefined, `${key} was not refused`);
  return refusal;
};

/** One linear `y_i = x · w_iᵀ + b_i` per entry of `weights`, all reading the input `x` of shape `x`. */
const linearsDeclaration = (
  x: readonly Dim[],
  weights: readonly { readonly n: number; readonly k: number }[],
): DeclarationJson => ({
  format: "karume-ir",
  version: 2,
  requires: { ops: ["linear"] },
  symbols: [...new Set(x.filter((dim): dim is string => typeof dim === "string"))].sort(),
  inputs: [{ name: "x", dtype: "f32", shape: [...x] }],
  outputs: weights.map((_, index) => `y${index}`),
  initializers: Object.fromEntries(
    weights.flatMap((_, index) => [
      [`w${index}`, {}],
      [`b${index}`, {}],
    ]),
  ),
  values: Object.fromEntries(
    weights.flatMap(({ n, k }, index) => [
      [`w${index}`, { dtype: "f32", shape: [n, k] }],
      [`b${index}`, { dtype: "f32", shape: [n] }],
      [`y${index}`, { dtype: "f32", shape: [...x.slice(0, -1), n] }],
    ]),
  ),
  nodes: weights.map((_, index) => ({
    op: "linear",
    ins: ["x", `w${index}`, `b${index}`],
    outs: [`y${index}`],
    attrs: {},
  })),
});

/** One linear on a weight of `[n, k]` stored as `codec` (a group codec takes `groupSize`). */
const linearGraph = (
  storage: StorageMap["w0"],
  shape: { readonly m?: Dim; readonly n: number; readonly k: number } = { n: 64, k: 64 },
): IrGraph =>
  mergeGraph(linearsDeclaration([shape.m ?? 1, shape.k], [{ n: shape.n, k: shape.k }]), {
    w0: storage,
  });

describe("linearCompute", () => {
  /**
   * Fault: drop the i2 rule from `linearComputeViolation` — both values pass, and the first run of
   * the Session refuses instead.
   */
  it("refuses a8 and f16 on an i2-resident weight, naming the rule", () => {
    const graph = linearGraph({ codec: "int2-off" });
    for (const linearCompute of ["a8", "f16"] as const) {
      assertEquals(
        refusalOf(graph, { linearCompute }, "linearCompute"),
        "linear: i2 residency supports only linearCompute 'f32'",
      );
    }
  });

  /**
   * Fault: count every linear as an f16 place — the i8 linear counts too and the places read 3.
   */
  it("under f16 counts the float-stored linears and refuses an i8 one (w8a16)", () => {
    const declaration = linearsDeclaration(
      [1, 64],
      [
        { n: 64, k: 64 },
        { n: 32, k: 64 },
        { n: 16, k: 64 },
      ],
    );
    const graph = mergeGraph(declaration, { w0: "f32", w1: "bf16", w2: "int8-sym" });
    const judgement = judgementOf(graph, { linearCompute: "f16" }, "linearCompute");
    assertEquals(judgement.places, 2);
    assert(
      judgement.refusal?.startsWith(
        "linear [1,64] × [16,64]: linearCompute 'f16' cannot be combined with i8-resident weights (w8a16",
      ),
      judgement.refusal,
    );
  });

  /** Fault: drop the i4 half of the f16 rule — an i4 weight passes under f16. */
  it("refuses f16 on an i4-resident weight (w4a16)", () => {
    const refusal = refusalOf(
      linearGraph({ codec: "int4-sym-g", groupSize: 32 }),
      { linearCompute: "f16" },
      "linearCompute",
    );
    assert(refusal.includes("i4-resident weights (w4a16 is not implemented)"), refusal);
  });

  /**
   * Fault: count a8 places with `isFloatStorage` instead of `linearTakesI8a8` — the f32 linear is
   * counted and the i8 / i4 ones are not.
   */
  it("under a8 counts the i8 and i4 linears, and only those", () => {
    const declaration = linearsDeclaration(
      [1, 64],
      [
        { n: 64, k: 64 },
        { n: 32, k: 64 },
        { n: 16, k: 64 },
      ],
    );
    const graph = mergeGraph(declaration, {
      w0: "f32",
      w1: "int8-sym",
      w2: { codec: "int4-sym-g", groupSize: 32 },
    });
    assertEquals(judgementsOf(graph, { linearCompute: "a8" }), [
      { key: "linearCompute", value: "a8", places: 2 },
    ]);
    assertEquals(judgementOf(mergeGraph(declaration), { linearCompute: "a8" }, "linearCompute"), {
      key: "linearCompute",
      value: "a8",
      places: 0,
    });
  });

  /**
   * Fault: compare `k >= LINEAR_I8A8_MAX_K` in `linearComputeViolation` — the largest admitted k is
   * refused too.
   */
  it("refuses a8 on an i8 linear whose k passes the i32 reduction guard, and admits the guard itself", () => {
    const at = (k: number) => linearGraph("int8-sym", { n: 4, k });
    assertEquals(
      judgementOf(at(LINEAR_I8A8_MAX_K), { linearCompute: "a8" }, "linearCompute").refusal,
      undefined,
    );
    const k = LINEAR_I8A8_MAX_K + 4;
    assertEquals(
      refusalOf(at(k), { linearCompute: "a8" }, "linearCompute"),
      `linear i8a8 [1,${k}] × [4,${k}]: k=${k} exceeds the i32 reduction guard ${LINEAR_I8A8_MAX_K}` +
        " of the i8a8 path (set linearCompute to 'f32', or take this linear off i8 residency)",
    );
  });

  /** Fault: drop the group rule from `linearComputeViolation` — the w4a8 weight passes. */
  it("refuses a8 on an i4 linear whose group passes the w4a8 reduction guard", () => {
    // The smallest group length a container stores (a power of two) past the guard.
    const group = 2 ** Math.ceil(Math.log2(LINEAR_W4A8_MAX_GROUP + 1));
    const refusal = refusalOf(
      linearGraph({ codec: "int4-sym-g", groupSize: group }, { n: 1, k: group }),
      { linearCompute: "a8" },
      "linearCompute",
    );
    assert(
      refusal.includes(
        `group_size ${group} exceeds the i32 reduction guard ${LINEAR_W4A8_MAX_GROUP}`,
      ),
      refusal,
    );
  });

  /**
   * A borrower runs with its lender's weights (Session construction refuses any other class), so its
   * judgement reads the lender's residency plan and is true on its own.
   *
   * Fault: read a borrowed weight as f32 instead of in its lender's class — the a8 place reads 0 and
   * f16 passes.
   */
  it("judges a borrowed weight in its lender's class, and fails loudly without it", () => {
    const declaration = linearsDeclaration([1, 64], [{ n: 64, k: 64 }]);
    declaration.initializers.w0 = { shared: true };
    const borrower = mergeGraph(declaration);
    const lender = linearGraph("int8-sym");
    const judge = (options: SessionOptions) =>
      sessionOptionApplicability(borrower, planWeightResidency(borrower), options, lender);
    assertEquals(judge({ linearCompute: "a8" }), [
      { key: "linearCompute", value: "a8", places: 1 },
    ]);
    const [f16] = judge({ linearCompute: "f16" });
    assert(f16.refusal?.includes("i8-resident weights (w8a16 is not implemented)"), f16.refusal);
    assertThrows(
      () => judgementsOf(borrower, { linearCompute: "a8" }),
      ExecutionError,
      "initializer 'w0' is borrowed (shared), and no lender graph declares it",
    );
  });

  /** Fault: drop the element-count rule from `linearComputeViolation` — the w4a8 weight passes. */
  it("refuses a8 on an i4 linear whose n · k passes the w4a8 element index, and admits the bound", () => {
    // A graph whose weight is planned, never read: the residency plan reads the declaration only.
    const judge = (n: number, k: number) => {
      const small = linearGraph({ codec: "int4-sym-g", groupSize: 32 }, { n: 1, k: 32 });
      const graph: IrGraph = {
        ...small,
        inputs: [{ name: "x", dtype: "f32", shape: [1, k] }],
        values: {
          ...small.values,
          w0: { dtype: "f32", shape: [n, k] },
          b0: { dtype: "f32", shape: [n] },
          y0: { dtype: "f32", shape: [1, n] },
        },
      };
      return judgementOf(graph, { linearCompute: "a8" }, "linearCompute").refusal;
    };
    assertEquals(judge(131071, 32768), undefined);
    assertEquals(
      judge(131072, 32768),
      "linear i8a8 [1,32768] × [131072,32768]: the weight's 4294967296 elements exceed the u32 element" +
        " index of the w4a8 path (4294967295; set linearCompute to 'f32')",
    );
  });

  /**
   * The linear prologue (perf-ledger F-4) folds a producer only into a linear the selection sends to
   * the i8a8 path and declines elsewhere, so it adds neither a place nor a refusal: the fold count is
   * at most the places, and a row the prologue kernel cannot take is a place without a fold.
   *
   * Fault: count a8 places with `quantizeRowsPrologueEligible(k)` — the long row's linear is not
   * counted although the selection takes it to the i8a8 path.
   */
  it("under a8 counts a linear whether or not the prologue folds its producer", () => {
    for (const k of [64, QUANTIZE_ROWS_PROLOGUE_MAX_DIM + 4]) {
      const declaration = linearsDeclaration([1, k], [{ n: 8, k }]);
      declaration.requires.ops = ["gelu_tanh", "linear"];
      declaration.inputs[0].name = "src";
      declaration.values.x = { dtype: "f32", shape: [1, k] };
      declaration.nodes.unshift({ op: "gelu_tanh", ins: ["src"], outs: ["x"], attrs: {} });
      const graph = mergeGraph(declaration, { w0: "int8-sym" });
      assertEquals(judgementsOf(graph, { linearCompute: "a8" }), [
        { key: "linearCompute", value: "a8", places: 1 },
      ]);
      const folds = planFusions(planGraph(graph, {}).nodes, {
        rules: FUSION_RULES,
        linearGemv: DEFAULT_GEOMETRY_PROFILE.linearGemv,
        useCounts: countUses(graph),
        outputNames: new Set(graph.outputs),
        limits: { maxStorageBufferBindingSize: 2 ** 27, maxComputeWorkgroupsPerDimension: 65535 },
        linearCompute: "a8",
        weightLayouts: new Map<string, FusionWeightLayout>([["w0", { storage: "i8" }]]),
      }).counts.linearPrologue;
      assertEquals(folds, k === 64 ? 1 : 0, `k=${k}`);
    }
  });
});

/** One fused attention of `q [1, H, M, D]`, `k` / `v [1, Hkv, N, D]`, with an optional mask or band. */
const attentionGraph = (shape: {
  readonly heads?: Dim;
  readonly kvHeads?: Dim;
  readonly depth?: Dim;
  readonly cols?: Dim;
  readonly mask?: boolean;
  readonly band?: number;
}): IrGraph => {
  const { heads = 2, kvHeads = heads, depth = 8, cols = "N", mask = false, band } = shape;
  const dims = [heads, kvHeads, depth, cols];
  return mergeGraph({
    format: "karume-ir",
    version: 2,
    requires: { ops: ["attention"] },
    symbols: [
      ...new Set(["M", ...dims.filter((dim): dim is string => typeof dim === "string")]),
    ].sort(),
    inputs: [
      { name: "q", dtype: "f32", shape: [1, heads, "M", depth] },
      { name: "k", dtype: "f32", shape: [1, kvHeads, cols, depth] },
      { name: "v", dtype: "f32", shape: [1, kvHeads, cols, depth] },
      ...(mask ? [{ name: "mask", dtype: "f32", shape: [1, 1, "M", cols] }] : []),
    ],
    outputs: ["o"],
    initializers: {},
    values: { o: { dtype: "f32", shape: [1, heads, "M", depth] } },
    nodes: [
      {
        op: "attention",
        ins: ["q", "k", "v", ...(mask ? ["mask"] : [])],
        outs: ["o"],
        attrs: { scale: 0.5, ...(band === undefined ? {} : { band }) },
      },
    ],
  });
};

/** The readonly states form: one attention over two borrowed slots (a drafter's cross-attention). */
const readonlyAttentionGraph = (): IrGraph =>
  mergeGraph({
    format: "karume-ir",
    version: 2,
    requires: { ops: ["attention"] },
    symbols: ["C"],
    inputs: [{ name: "q", dtype: "f32", shape: [1, 4, 1, 8] }],
    outputs: ["o"],
    initializers: {},
    values: { o: { dtype: "f32", shape: [1, 4, 1, 8] } },
    states: {
      kslot: { dtype: "f32", shape: [1, 2, "C", 8], external: true },
      vslot: { dtype: "f32", shape: [1, 2, "C", 8], external: true },
    },
    nodes: [
      {
        op: "attention",
        ins: ["q"],
        outs: ["o"],
        attrs: { scale: 0.5, readonly: true },
        states: { k: "kslot", v: "vslot" },
      },
    ],
  });

describe("attentionCompute and attentionScoreStorage", () => {
  /**
   * Fault: check the mask against the route instead of the requested mode — D = 6 takes no i8a8
   * stage at ①QK, and the masked attention passes.
   */
  it("refuses a8 on a masked attention, whatever its shape, and admits f16 there", () => {
    for (const depth of [8, 6]) {
      const graph = attentionGraph({ depth, mask: true });
      assert(
        refusalOf(graph, { attentionCompute: "a8" }, "attentionCompute").includes(
          "attention with an additive mask cannot be combined with attentionCompute 'a8'",
        ),
      );
      assertEquals(judgementsOf(graph, { attentionCompute: "f16" }), [
        { key: "attentionCompute", value: "f16", places: 1 },
      ]);
    }
  });

  /** Fault: pass `band: false` to `fusedAttentionViolation` — the band attention passes. */
  it("refuses a8 on an attention with a band", () => {
    assert(
      refusalOf(
        attentionGraph({ band: 2 }),
        { attentionCompute: "a8" },
        "attentionCompute",
      ).includes("attention with attrs.band cannot be combined with attentionCompute 'a8'"),
    );
  });

  /**
   * Fault: pass the q side's heads as `kvHeads` — GQA is never seen. A symbolic head count is left
   * to the first run.
   */
  it("refuses a8 on a GQA attention whose head counts are static", () => {
    assert(
      refusalOf(
        attentionGraph({ heads: 4, kvHeads: 2 }),
        { attentionCompute: "a8" },
        "attentionCompute",
      ).includes("GQA (H=4 / Hkv=2 → r=2) × i8a8 is not supported"),
    );
    assertEquals(
      judgementOf(
        attentionGraph({ heads: 4, kvHeads: "Hkv" }),
        { attentionCompute: "a8" },
        "attentionCompute",
      ).refusal,
      undefined,
    );
  });

  /**
   * The reduction guards read the route of the static dimensions: a head depth D or a static key
   * length N past the guard is refused at admission, as at the first run, and a symbolic one is left
   * to the first run.
   *
   * Fault: pass `route: { qk: "f32", pv: "f32" }` to `fusedAttentionViolation` — neither guard is
   * read and both shapes pass.
   */
  it("refuses a8 where D or a static N passes the i32 reduction guard, and leaves a symbolic N", () => {
    const past = LINEAR_I8A8_MAX_K + 4;
    assert(
      refusalOf(
        attentionGraph({ depth: past }),
        { attentionCompute: "a8" },
        "attentionCompute",
      ).includes(`D=${past} exceeds the i32 reduction guard ${LINEAR_I8A8_MAX_K}`),
    );
    assert(
      refusalOf(
        attentionGraph({ cols: past }),
        { attentionCompute: "a8" },
        "attentionCompute",
      ).includes(`N=${past} exceeds the i32 reduction guard ${LINEAR_I8A8_MAX_K}`),
    );
    assertEquals(
      judgementOf(
        attentionGraph({ cols: LINEAR_I8A8_MAX_K }),
        { attentionCompute: "a8" },
        "attentionCompute",
      ).refusal,
      undefined,
    );
    assertEquals(
      judgementOf(attentionGraph({ cols: "N" }), { attentionCompute: "a8" }, "attentionCompute")
        .refusal,
      undefined,
    );
  });

  /**
   * Fault: count every fused attention as an a8 place — D = 6 with N = 6 takes the i8a8 stage at
   * neither ①QK nor ③PV, and counts.
   */
  it("under a8 counts an attention where some stage takes the i8a8 kernels at some binding", () => {
    const places = (depth: Dim, cols: Dim) =>
      judgementOf(attentionGraph({ depth, cols }), { attentionCompute: "a8" }, "attentionCompute")
        .places;
    assertEquals(places(8, "N"), 1);
    assertEquals(places(6, "N"), 1);
    assertEquals(places(6, 6), 0);
    assertEquals(places(6, 8), 1);
  });

  /**
   * Fault: count every fused attention as an S-storage place — D = 6 can never store S in f16, and
   * D = 32 never takes the online kernel.
   */
  it("counts an S-storage place where its shape condition holds at some binding", () => {
    const places = (depth: number, storage: "f16" | "none") =>
      judgementOf(
        attentionGraph({ depth }),
        { attentionCompute: storage === "none" ? "a8" : "f32", attentionScoreStorage: storage },
        "attentionScoreStorage",
      ).places;
    assertEquals([places(8, "f16"), places(6, "f16")], [1, 0]);
    assertEquals([places(64, "none"), places(32, "none")], [1, 0]);
  });

  /**
   * Fault: skip the states-form check for the readonly form — the readonly attention passes every
   * value.
   */
  it("refuses every value but f32 on the states form and the readonly form, naming the option", () => {
    const states = fullStateGraph({ heads: 4, kvHeads: 2, depth: 8, slots: "full" });
    for (const graph of [mergeGraph(states), readonlyAttentionGraph()]) {
      for (const attentionCompute of ["a8", "f16"] as const) {
        assert(
          refusalOf(graph, { attentionCompute }, "attentionCompute").includes(
            `cannot be combined with attentionCompute '${attentionCompute}'`,
          ),
        );
      }
      for (const options of [
        { attentionScoreStorage: "f16" },
        { attentionCompute: "a8", attentionScoreStorage: "none" },
      ] as const) {
        assert(
          refusalOf(graph, options, "attentionScoreStorage").includes(
            `cannot be combined with attentionScoreStorage '${options.attentionScoreStorage}'`,
          ),
        );
      }
    }
  });
});

describe("convCompute", () => {
  /** One conv3d `[1, Cin, 4, 4, 4] * [8, Cin, 3, 3, 3]` with its weight stored as `codec`. */
  const conv3dGraph = (channelsIn: number, codec: "int8-sym" | "f16" | "f32" | "shared"): IrGraph =>
    mergeGraph(
      {
        format: "karume-ir",
        version: 2,
        requires: { ops: ["conv3d"] },
        symbols: [],
        inputs: [{ name: "x", dtype: "f32", shape: [1, channelsIn, 4, 4, 4] }],
        outputs: ["y"],
        initializers: { w: codec === "shared" ? { shared: true } : {}, b: {} },
        values: {
          w: { dtype: "f32", shape: [8, channelsIn, 3, 3, 3] },
          b: { dtype: "f32", shape: [8] },
          y: { dtype: "f32", shape: [1, 8, 4, 4, 4] },
        },
        nodes: [
          {
            op: "conv3d",
            ins: ["x", "w", "b"],
            outs: ["y"],
            attrs: { stride: [1, 1, 1], padding: [1, 1, 1], dilation: [1, 1, 1], groups: 1 },
          },
        ],
      },
      codec === "shared" ? {} : { w: codec },
    );

  /**
   * Fault: count every i8 conv3d as an a8 place — Cin = 6 cannot take the w8a8 kernel and counts.
   */
  it("counts a conv3d whose i8 weight the w8a8 kernel takes, and no other", () => {
    const places = (channelsIn: number, codec: "int8-sym" | "f16" | "f32") =>
      judgementOf(conv3dGraph(channelsIn, codec), { convCompute: "a8" }, "convCompute").places;
    assertEquals(places(8, "int8-sym"), 1);
    assertEquals(places(6, "int8-sym"), 0);
    assertEquals(places(8, "f16"), 0);
    assertEquals(places(8, "f32"), 0);
  });

  /**
   * A borrower binds its lender's resident record, with the layout the lender's upload gave it.
   *
   * Fault: read a borrowed weight's layout from the borrower's own graph (where it has no storage)
   * — the borrower on an int8 lender reads 0.
   */
  it("counts a borrowed conv3d weight where its lender's upload reorders it", () => {
    const borrower = conv3dGraph(8, "shared");
    const places = (codec: "int8-sym" | "f16") =>
      sessionOptionApplicability(
        borrower,
        planWeightResidency(borrower),
        { convCompute: "a8" },
        conv3dGraph(8, codec),
      )[0].places;
    assertEquals([places("int8-sym"), places("f16")], [1, 0]);
  });
});

describe("fullStateStorage", () => {
  /**
   * Fault: count the slots without `slotStateStorage` — the sliding slots count too, and the places
   * of the graph with both kinds read 4.
   */
  it("counts the full slots the Session allocates, and refuses an odd depth", () => {
    const places = (slots: "full" | "sliding" | "both") =>
      judgementOf(
        mergeGraph(fullStateGraph({ heads: 2, kvHeads: 2, depth: 8, slots })),
        { fullStateStorage: "f16" },
        "fullStateStorage",
      ).places;
    assertEquals([places("full"), places("sliding"), places("both")], [2, 0, 2]);
    assertEquals(
      refusalOf(
        mergeGraph(fullStateGraph({ heads: 2, kvHeads: 2, depth: 7, slots: "full" })),
        { fullStateStorage: "f16" },
        "fullStateStorage",
      ),
      "state 'kf': f16 KV storage needs an even depth (D = 7)",
    );
    assertEquals(
      judgementOf(readonlyAttentionGraph(), { fullStateStorage: "f16" }, "fullStateStorage").places,
      0,
    );
  });
});

describe("packedStaticQuantize and integerGemv", () => {
  /**
   * `src → static_quantize → x → linear(x, w0)`, plus a `neg` consuming `x` or `x` among the graph
   * outputs when asked.
   */
  const packedGraph = (
    weight: { readonly n: number; readonly k: number; readonly group: number },
    shape: {
      readonly m?: Dim;
      readonly extraConsumer?: boolean;
      readonly publicQuantized?: boolean;
    } = {},
  ): IrGraph => {
    const m = shape.m ?? 1;
    const declaration = linearsDeclaration([m, weight.k], [weight]);
    declaration.requires.ops = [
      "linear",
      "static_quantize",
      ...(shape.extraConsumer ? ["neg"] : []),
    ];
    declaration.inputs[0].name = "src";
    declaration.values.x = { dtype: "f32", shape: [m, weight.k] };
    declaration.nodes.unshift({
      op: "static_quantize",
      ins: ["src"],
      outs: ["x"],
      attrs: { scale: Math.fround(0.00071) },
    });
    if (shape.extraConsumer) {
      declaration.values.copy = { dtype: "f32", shape: [m, weight.k] };
      declaration.nodes.push({ op: "neg", ins: ["x"], outs: ["copy"], attrs: {} });
      declaration.outputs.push("copy");
    }
    if (shape.publicQuantized) declaration.outputs.push("x");
    return mergeGraph(declaration, { w0: { codec: "int4-sym-g", groupSize: weight.group } });
  };
  /** A row with `packedActivations` (in every profile) and a shape of the integer GEMV. */
  const BOTH = { n: 1536, k: 2048, group: 2048 } as const;
  /** A row with `packedActivations` (in every profile) and no integer GEMV shape. */
  const PACKED_ONLY = { n: 2560, k: 2048, group: 2048 } as const;
  /** A row of the parallel GEMV without `packedActivations` (in every profile). */
  const PLAIN = { n: 1536, k: 2048, group: 32 } as const;
  const PACKED: SessionOptions = { numerics: { level: "reorder" }, packedStaticQuantize: true };
  const INTEGER: SessionOptions = { ...PACKED, integerGemv: true };

  /**
   * The profiles' packed rows are the same seven in the default and every built-in table today, so
   * reading the built-in ones beside the default changes no count yet (it keeps a table that gains a
   * row of its own from making admission depend on the adapter).
   *
   * Fault: read the parallel GEMV's eligibility (`linearGemvParallelEligible`) for the packed form —
   * the row without `packedActivations` counts.
   */
  it("counts a pairing on a row with packedActivations, and an integer GEMV place on its shapes", () => {
    assertEquals(judgementsOf(packedGraph(BOTH), INTEGER), [
      { key: "packedStaticQuantize", value: true, places: 1 },
      { key: "integerGemv", value: true, places: 1 },
    ]);
    assertEquals(judgementsOf(packedGraph(PACKED_ONLY), INTEGER), [
      { key: "packedStaticQuantize", value: true, places: 1 },
      { key: "integerGemv", value: true, places: 0 },
    ]);
    assertEquals(judgementsOf(packedGraph(PLAIN), INTEGER), [
      { key: "packedStaticQuantize", value: true, places: 0 },
      { key: "integerGemv", value: true, places: 0 },
    ]);
  });

  /**
   * Fault: drop the "every consumer reads packed" condition — the pairing with a `neg` consumer
   * counts.
   */
  it("counts no pairing where a consumer would not read packed words or the rows leave 1..8", () => {
    assertEquals(
      judgementOf(packedGraph(BOTH, { extraConsumer: true }), PACKED, "packedStaticQuantize")
        .places,
      0,
    );
    assertEquals(
      judgementOf(packedGraph(BOTH, { m: 16 }), PACKED, "packedStaticQuantize").places,
      0,
    );
    assertEquals(
      judgementOf(packedGraph(BOTH, { m: "M" }), PACKED, "packedStaticQuantize").places,
      1,
    );
  });

  /**
   * A `static_quantize` whose producer is an integer linear on a parallel GEMV row is taken into the
   * linear→static_quantize fusion, so the pass hands it over as f32 words and pairs nothing.
   *
   * Fault: read the pairing without the pass's first scan (every `static_quantize` as a plain node)
   * — the folded one counts.
   */
  it("counts no pairing for a static_quantize the linear→static_quantize fusion folds", () => {
    /** `src → linear(src, wp) → h → static_quantize → x → linear(x, w0)`, with `wp` as `producer`. */
    const graphOf = (producer: StorageMap["wp"]): IrGraph => {
      const declaration = linearsDeclaration([1, BOTH.k], [BOTH]);
      declaration.requires.ops = ["linear", "static_quantize"];
      declaration.inputs[0] = { name: "src", dtype: "f32", shape: [1, 3840] };
      declaration.initializers.wp = {};
      declaration.initializers.bp = {};
      Object.assign(declaration.values, {
        wp: { dtype: "f32", shape: [BOTH.k, 3840] },
        bp: { dtype: "f32", shape: [BOTH.k] },
        h: { dtype: "f32", shape: [1, BOTH.k] },
        x: { dtype: "f32", shape: [1, BOTH.k] },
      });
      declaration.nodes.unshift(
        { op: "linear", ins: ["src", "wp", "bp"], outs: ["h"], attrs: {} },
        { op: "static_quantize", ins: ["h"], outs: ["x"], attrs: { scale: Math.fround(0.00071) } },
      );
      return mergeGraph(declaration, {
        wp: producer,
        w0: { codec: "int4-sym-g", groupSize: BOTH.group },
      });
    };
    // `[2048, 3840]` at group 32 has a parallel row on every profile, so the fusion takes it.
    const places = (producer: StorageMap["wp"]) =>
      judgementOf(graphOf(producer), PACKED, "packedStaticQuantize").places;
    assertEquals(places({ codec: "int4-sym-g", groupSize: 32 }), 0);
    // A float-stored producer keeps its own dispatch, and the static_quantize pairs.
    assertEquals(places("f32"), 1);
  });

  /**
   * The weight fixes the last dimension of a linear's activation at every binding, so a symbolic
   * one pairs where the weight's k does.
   *
   * Fault: bind the activation's last dimension like the others (to a row count) — the plan cannot
   * be made at any binding (the linear's k differs) and the check refuses the option.
   */
  it("counts a pairing whose last dimension is symbolic at the binding its reader fixes", () => {
    const declaration = linearsDeclaration([1, "H"], [BOTH]);
    declaration.requires.ops = ["linear", "static_quantize"];
    declaration.inputs[0].name = "src";
    declaration.values.x = { dtype: "f32", shape: [1, "H"] };
    declaration.nodes.unshift({
      op: "static_quantize",
      ins: ["src"],
      outs: ["x"],
      attrs: { scale: Math.fround(0.00071) },
    });
    const graph = mergeGraph(declaration, {
      w0: { codec: "int4-sym-g", groupSize: BOTH.group },
    });
    assertEquals(judgementOf(graph, PACKED, "packedStaticQuantize").places, 1);
  });

  /**
   * The count is the fusion pass's own pairing on the default profile at one row (the pass a
   * Session runs), so the two cannot drift.
   *
   * Fault: drop the graph-output condition — a `static_quantize` whose output is also a graph output
   * counts here and not in the pass.
   */
  it("agrees with the fusion pass's pairing at one row", () => {
    for (const publicQuantized of [false, true]) {
      const weight = BOTH;
      const graph = packedGraph(weight, { publicQuantized });
      const pass = planFusions(planGraph(graph, {}).nodes, {
        rules: FUSION_RULES,
        linearGemv: DEFAULT_GEOMETRY_PROFILE.linearGemv,
        useCounts: countUses(graph),
        outputNames: new Set(graph.outputs),
        limits: { maxStorageBufferBindingSize: 2 ** 27, maxComputeWorkgroupsPerDimension: 65535 },
        packedStaticQuantize: true,
        linearGemvReduce: "parallel",
        linearCompute: "f32",
        weightLayouts: new Map<string, FusionWeightLayout>([
          ["w0", { storage: "i4", groupSize: weight.group }],
        ]),
      }).counts.packedStaticQuantize;
      assertEquals(
        judgementOf(graph, PACKED, "packedStaticQuantize").places,
        pass,
        `publicQuantized: ${publicQuantized}`,
      );
    }
  });
});

describe("memoizedOptionApplicability", () => {
  /** `src → static_quantize → x → linear(x, w0)`, `w0` an int4 `[n, 2048]` at group `group`. */
  const packed = (n: number, group: number): IrGraph => {
    const declaration = linearsDeclaration([1, 2048], [{ n, k: 2048 }]);
    declaration.requires.ops = ["linear", "static_quantize"];
    declaration.inputs[0].name = "src";
    declaration.values.x = { dtype: "f32", shape: [1, 2048] };
    declaration.nodes.unshift({
      op: "static_quantize",
      ins: ["src"],
      outs: ["x"],
      attrs: { scale: Math.fround(0.00071) },
    });
    return mergeGraph(declaration, { w0: { codec: "int4-sym-g", groupSize: group } });
  };
  /**
   * The activation `[1, H]` takes the first reader's k, and the second reader cannot be planned on
   * it.
   */
  const unplannable = (): IrGraph =>
    mergeGraph({
      format: "karume-ir",
      version: 2,
      requires: { ops: ["linear", "static_quantize"] },
      symbols: ["H"],
      inputs: [{ name: "src", dtype: "f32", shape: [1, "H"] }],
      outputs: ["y0", "y1"],
      initializers: { w0: {}, b0: {}, w1: {}, b1: {} },
      values: {
        x: { dtype: "f32", shape: [1, "H"] },
        w0: { dtype: "f32", shape: [16, 2048] },
        b0: { dtype: "f32", shape: [16] },
        y0: { dtype: "f32", shape: [1, 16] },
        w1: { dtype: "f32", shape: [16, 1024] },
        b1: { dtype: "f32", shape: [16] },
        y1: { dtype: "f32", shape: [1, 16] },
      },
      nodes: [
        { op: "static_quantize", ins: ["src"], outs: ["x"], attrs: { scale: Math.fround(0.01) } },
        { op: "linear", ins: ["x", "w0", "b0"], outs: ["y0"], attrs: {} },
        { op: "linear", ins: ["x", "w1", "b1"], outs: ["y1"], attrs: {} },
      ],
    });
  const PACKED: SessionOptions = { numerics: { level: "reorder" }, packedStaticQuantize: true };
  /** Option sets a query judges one after another: the packed pairing under two sets of knobs. */
  const SETS: readonly SessionOptions[] = [
    PACKED,
    { ...PACKED, integerGemv: true },
    { ...PACKED, attentionCompute: "a8" },
    { ...PACKED, integerGemv: false },
    { numerics: { level: "reorder", ops: { linear: "reorder" } }, packedStaticQuantize: true },
    { linearCompute: "a8" },
    { ...PACKED, integerGemv: true },
    PACKED,
  ];

  /**
   * One memo across many option sets on the same graphs gives each set the judgement a fresh call
   * gives, a refusal at a binding included. Fault: keep the pairing by graph alone, not by the
   * fusion knobs — the integer GEMV set reads the packed set's pairing and counts no integer GEMV
   * place.
   */
  it("gives every option set the judgement a fresh call gives", () => {
    const judge = memoizedOptionApplicability();
    let packedPlaces = 0;
    for (const graph of [packed(1536, 2048), packed(2560, 2048), unplannable()]) {
      const residency = planWeightResidency(graph);
      for (const options of SETS) {
        const kept = judge(graph, residency, options);
        assertEquals(kept, sessionOptionApplicability(graph, planWeightResidency(graph), options));
        packedPlaces += kept.reduce((sum, { places }) => sum + places, 0);
      }
    }
    // Not vacuous: places and refusals are among the judgements compared.
    assert(packedPlaces > 0);
    const refused = judge(unplannable(), planWeightResidency(unplannable()), PACKED);
    assert(
      refused[0].refusal?.startsWith("the packed pairing cannot be judged:"),
      refused[0].refusal,
    );
    assertEquals(
      judge(packed(1536, 2048), planWeightResidency(packed(1536, 2048)), SETS[1]).map(
        ({ places }) => places,
      ),
      [1, 1],
    );
  });
});

describe("the options it judges", () => {
  /**
   * Fault: judge the reference values — `linearCompute: "f32"` on a graph without linears comes
   * back with no place.
   */
  it("judges no reference value and never numerics", () => {
    const graph = attentionGraph({});
    assertEquals(
      judgementsOf(graph, {
        numerics: { level: "reorder" },
        linearCompute: "f32",
        convCompute: "f32",
        attentionCompute: "f32",
        attentionScoreStorage: "f32",
        fullStateStorage: "f32",
        packedStaticQuantize: false,
        integerGemv: false,
      }),
      [],
    );
  });
});
