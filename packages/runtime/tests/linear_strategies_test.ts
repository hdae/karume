/**
 * The selection of a linear's strategy (`src/runtime/linear-strategies.ts`): which kernel a linear
 * takes for its shape, the storage of its weight, the Session's options and what the fusion pass
 * declared for it; that the order of the table decides between strategies whose cases overlap; and
 * that a combination nothing implements is refused instead of falling to another path.
 */

import { assertEquals, assertThrows } from "@std/assert";
import { describe, it } from "vite-plus/test";
import type { GemmGeometry } from "../src/kernels/gemm-geometry.ts";
import { DEFAULT_GEOMETRY_PROFILE, type GeometryProfile } from "../src/kernels/geometry-profile.ts";
import type { WeightStorage } from "../src/kernels/weight-storage.ts";
import {
  LINEAR_SPLITK_RULE_MAX_K,
  LINEAR_SPLITK_RULE_MAX_THREADS,
  LINEAR_STRATEGIES,
  type LinearFacts,
  type LinearKnobs,
  linearKnobsOf,
  type LinearSplitKDevice,
  linearSplitKRuleSlices,
  resolveLinearStrategy,
  selectLinearStrategy,
} from "../src/runtime/linear-strategies.ts";
import { ExecutionError, type NodePlan, planGraph } from "../src/runtime/plan.ts";
import { mergeGraph } from "./helpers/merged-graph.ts";

/** The plan of one `linear` node `[m, k] × [n, k]ᵀ + [n]`. */
const linearPlan = (m: number, n: number, k: number): NodePlan => {
  const ir = mergeGraph({
    format: "karume-ir",
    version: 2,
    requires: { ops: ["linear"] },
    symbols: [],
    inputs: [{ name: "x", dtype: "f32", shape: [m, k] }],
    outputs: ["y"],
    initializers: { w: {}, b: {} },
    values: {
      w: { dtype: "f32", shape: [n, k] },
      b: { dtype: "f32", shape: [n] },
      y: { dtype: "f32", shape: [m, n] },
    },
    nodes: [{ op: "linear", ins: ["x", "w", "b"], outs: ["y"], attrs: {} }],
  });
  const [plan] = planGraph(ir, {}).nodes;
  return plan;
};

/** The Session's omitted values. */
const DEFAULTS: LinearKnobs = {
  linearCompute: "f32",
  linearGemvReduce: "sequential",
  integerGemv: false,
  linearGemvPlanes: false,
  linearGemvRowsThreadTarget: undefined,
  linearSplitK: false,
};

const facts = (
  shape: { readonly m: number; readonly n: number; readonly k: number },
  weightStorage: WeightStorage,
  overrides: Partial<Omit<LinearFacts, "plan" | "weightStorage" | "knobs">> & {
    readonly knobs?: Partial<LinearKnobs>;
  } = {},
): LinearFacts => ({
  plan: linearPlan(shape.m, shape.n, shape.k),
  weightStorage,
  groupSize: overrides.groupSize,
  knobs: { ...DEFAULTS, ...overrides.knobs },
  linearGemv: overrides.linearGemv ?? DEFAULT_GEOMETRY_PROFILE.linearGemv,
  packed: overrides.packed,
  prologue: overrides.prologue,
});

const idOf = (...args: Parameters<typeof facts>): string => selectLinearStrategy(facts(...args)).id;

/** Rows of the measured tables of the kernels (the strategies that take measured shapes only). */
const PARALLEL_I4 = { m: 1, n: 8960, k: 1536 } as const;
/** A bf16 row of the default table (regular E2B's q projection): plain, 16 lanes. */
const PARALLEL_BF16 = { m: 1, n: 2048, k: 1536 } as const;
const INTEGER_I2 = { m: 1, n: 12288, k: 1536 } as const;
const LM_HEAD_I2 = { m: 1, n: 262144, k: 1536 } as const;

describe("with every option omitted", () => {
  it("takes the default GEMM for many rows, whatever the weight's storage", () => {
    for (const storage of ["f32", "f16", "bf16", "i8"] as const) {
      assertEquals(idOf({ m: 128, n: 64, k: 64 }, storage), "gemm-f32");
    }
    assertEquals(idOf({ m: 128, n: 64, k: 64 }, "i4", { groupSize: 32 }), "gemm-f32");
  });

  it("takes the sequential GEMV for one row of a float-stored weight, and the GEMM for more rows", () => {
    assertEquals(idOf({ m: 1, n: 64, k: 64 }, "f32"), "gemv-m1");
    assertEquals(idOf({ m: 1, n: 64, k: 64 }, "f16"), "gemv-m1");
    assertEquals(idOf({ m: 2, n: 64, k: 64 }, "f32"), "gemm-f32");
  });

  it("takes the GEMV family for 1 to 64 rows of an integer-stored weight: the column form at M = 1, row blocks above", () => {
    assertEquals(idOf({ m: 1, n: 64, k: 64 }, "i8"), "gemv-m1");
    assertEquals(idOf({ m: 8, n: 64, k: 64 }, "i8"), "gemv-rows");
    assertEquals(idOf({ m: 64, n: 64, k: 64 }, "i4", { groupSize: 32 }), "gemv-rows");
    assertEquals(idOf({ m: 65, n: 64, k: 64 }, "i8"), "gemm-f32");
  });

  it("keeps a shape the GEMV's weight binding cannot take on the GEMM", () => {
    // k is not a multiple of the 16 elements of one i8 weight word.
    assertEquals(idOf({ m: 1, n: 64, k: 60 }, "i8"), "gemm-f32");
    // An i4 group shorter than one weight word (32 elements) would need two scales per word.
    assertEquals(idOf({ m: 1, n: 64, k: 64 }, "i4", { groupSize: 16 }), "gemm-f32");
    // n is not a multiple of 4: outside the measured (vec4) range.
    assertEquals(idOf({ m: 1, n: 62, k: 64 }, "f32"), "gemm-f32");
  });

  it("never leaves the strategies whose level is exact", () => {
    for (const shape of [PARALLEL_I4, { m: 4, n: 64, k: 64 }, { m: 128, n: 64, k: 64 }]) {
      const { id } = selectLinearStrategy(facts(shape, "i4", { groupSize: 32 }));
      assertEquals(LINEAR_STRATEGIES[id].level, "exact");
    }
  });

  it("keeps a bf16 shape the default table has a parallel row of on the sequential GEMV at one row and the GEMM above", () => {
    assertEquals(idOf(PARALLEL_BF16, "bf16"), "gemv-m1");
    for (const m of [4, 8]) {
      assertEquals(idOf({ ...PARALLEL_BF16, m }, "bf16"), "gemm-f32", `M${m}`);
    }
  });
});

describe("with an option that asks for another kernel", () => {
  it('takes the parallel GEMV for a measured shape under linearGemvReduce "parallel", and stays sequential elsewhere', () => {
    const parallel = { knobs: { linearGemvReduce: "parallel" }, groupSize: 32 } as const;
    assertEquals(idOf(PARALLEL_I4, "i4", parallel), "gemv-parallel");
    assertEquals(idOf({ m: 1, n: 64, k: 64 }, "i4", parallel), "gemv-m1");
  });

  it('takes the parallel GEMV for a bf16 shape of the default table under linearGemvReduce "parallel", at 1 to 8 rows, with the row\'s lanes', () => {
    const parallel = { knobs: { linearGemvReduce: "parallel" } } as const;
    for (const m of [1, 4, 8]) {
      const choice = selectLinearStrategy(facts({ ...PARALLEL_BF16, m }, "bf16", parallel));
      assertEquals(choice.id, "gemv-parallel", `M${m}`);
      assertEquals("lanes" in choice ? choice.lanes : undefined, 16, `M${m}`);
      assertEquals(LINEAR_STRATEGIES[choice.id].level, "reorder");
    }
    assertEquals(idOf({ m: 1, n: 64, k: 64 }, "bf16", parallel), "gemv-m1");
  });

  it('takes the subgroup form under "parallel-subgroup32"', () => {
    assertEquals(
      idOf(PARALLEL_I4, "i4", {
        knobs: { linearGemvReduce: "parallel-subgroup32" },
        groupSize: 32,
      }),
      "gemv-parallel-subgroup32",
    );
  });

  it('takes the integer dot products under linearCompute "a8" for an i8 or i4 weight, and not for a float one', () => {
    const a8 = { knobs: { linearCompute: "a8" } } as const;
    assertEquals(idOf({ m: 128, n: 64, k: 64 }, "i8", a8), "i8a8");
    assertEquals(idOf({ m: 1, n: 64, k: 64 }, "i4", { ...a8, groupSize: 32 }), "i8a8");
    assertEquals(idOf({ m: 128, n: 64, k: 64 }, "f32", a8), "gemm-f32");
    // k % 4 != 0 has no dot-product words.
    assertEquals(idOf({ m: 128, n: 64, k: 62 }, "i8", a8), "gemm-f32");
  });

  it('takes the f16 GEMM under linearCompute "f16" for a float-stored weight, even at one row', () => {
    const f16 = { knobs: { linearCompute: "f16" } } as const;
    assertEquals(idOf({ m: 128, n: 64, k: 64 }, "f16", f16), "gemm-f16");
    assertEquals(idOf({ m: 1, n: 64, k: 64 }, "f32", f16), "gemm-f16");
  });

  it("takes the byte-plane GEMV for the measured i2 shape under linearGemvPlanes, in place of the i2 GEMV", () => {
    assertEquals(idOf(LM_HEAD_I2, "i2"), "gemv-m1");
    assertEquals(idOf(LM_HEAD_I2, "i2", { knobs: { linearGemvPlanes: true } }), "planes-gemv");
  });
});

/** A grid-fill ladder (largest first): 128×128, 64×64 / 256, 64×32 / 128, 32×32 / 128, 16×16 / 64. */
const LADDER: readonly GemmGeometry[] = [
  { regM: 8, regN: 8, wgX: 16, wgY: 16 },
  { regM: 4, regN: 4, wgX: 16, wgY: 16 },
  { regM: 4, regN: 4, wgX: 8, wgY: 16 },
  { regM: 2, regN: 4, wgX: 8, wgY: 16 },
  { regM: 1, regN: 4, wgX: 4, wgY: 16 },
];

/** The default profile with a grid-fill rule (an injected test table). */
const GRID_PROFILE: GeometryProfile = {
  ...DEFAULT_GEOMETRY_PROFILE,
  id: "grid-test",
  gemmGrid: {
    ladder: LADDER,
    keepLargest: { minWorkgroups: 256, minK: 256 },
    minWorkgroups: 48,
    maxPadding: 1.5,
  },
};

/** A device with that profile and the WebGPU core default binding limit. */
const GRID_DEVICE: LinearSplitKDevice = {
  geometryProfile: GRID_PROFILE,
  maxStorageBufferBindingSize: 128 * 1024 * 1024,
};

describe("rule E of the split-K selection", () => {
  it("splits a shape whose grid-fill tile is not the largest, at the kernel's count for K", () => {
    // 16 × 64 takes the 16×16 tile (4 workgroups of 64 threads).
    assertEquals(linearSplitKRuleSlices(GRID_DEVICE, 16, 64, 1536), 4);
    assertEquals(linearSplitKRuleSlices(GRID_DEVICE, 16, 64, 1000), 2);
    assertEquals(linearSplitKRuleSlices(GRID_DEVICE, 16, 64, 497), 2);
  });

  it("caps the count at 4 where the kernel allows more", () => {
    // The kernel's own count is 16 for both.
    assertEquals(linearSplitKRuleSlices(GRID_DEVICE, 16, 64, 4304), 4);
    assertEquals(linearSplitKRuleSlices(GRID_DEVICE, 16, 64, 8960), 4);
  });

  it("keeps a shape that keeps the ladder's largest tile on the reference GEMM", () => {
    // 2048 × 2048 keeps 128×128: 256 workgroups, 65536 threads (under the thread bound).
    assertEquals(linearSplitKRuleSlices(GRID_DEVICE, 2048, 2048, 1536), undefined);
  });

  it("splits up to the thread bound of the reference grid and not past it", () => {
    // 768 rows take the 64×64 tile: 12 × 24 workgroups × 256 threads = 73728, then 12 × 32 × 256.
    assertEquals(LINEAR_SPLITK_RULE_MAX_THREADS, 73728);
    assertEquals(linearSplitKRuleSlices(GRID_DEVICE, 768, 1536, 1536), 4);
    assertEquals(linearSplitKRuleSlices(GRID_DEVICE, 768, 2048, 1536), undefined);
  });

  it("splits up to K = 10240 and not past it, nor a reduction too short to cut", () => {
    assertEquals(LINEAR_SPLITK_RULE_MAX_K, 10240);
    assertEquals(linearSplitKRuleSlices(GRID_DEVICE, 16, 64, 10240), 4);
    assertEquals(linearSplitKRuleSlices(GRID_DEVICE, 16, 64, 10256), undefined);
    assertEquals(linearSplitKRuleSlices(GRID_DEVICE, 16, 64, 496), undefined);
  });

  it("keeps the reference GEMM where the partial sums pass the binding limit", () => {
    // 4 slices × 16 × 64 × 4 B = 16384 B.
    const limited = (bytes: number): LinearSplitKDevice => ({
      ...GRID_DEVICE,
      maxStorageBufferBindingSize: bytes,
    });
    assertEquals(linearSplitKRuleSlices(limited(16384), 16, 64, 1536), 4);
    assertEquals(linearSplitKRuleSlices(limited(16383), 16, 64, 1536), undefined);
  });

  it("never splits on a profile without the grid-fill rule", () => {
    const device = { ...GRID_DEVICE, geometryProfile: DEFAULT_GEOMETRY_PROFILE };
    for (const [m, n, k] of [
      [16, 64, 1536],
      [128, 64, 1536],
      [768, 1536, 1536],
    ] as const) {
      assertEquals(linearSplitKRuleSlices(device, m, n, k), undefined, `${m} × ${n} × ${k}`);
    }
  });
});

describe("with the private option that allows the split-K GEMM", () => {
  const splitK = { knobs: { linearSplitK: GRID_DEVICE } } as const;

  it("cuts the reduction of an f32-stored weight into the slices rule E gives", () => {
    const choice = selectLinearStrategy(facts({ m: 16, n: 64, k: 1536 }, "f32", splitK));
    assertEquals(choice, { id: "gemm-splitk", slices: 4, v4: true, groupSize: undefined });
    assertEquals(LINEAR_STRATEGIES["gemm-splitk"].level, "reorder");
  });

  it("takes every storage the GEMM skeleton reads under f32 compute, with the reference GEMM's form and group length", () => {
    const shape = { m: 128, n: 64, k: 1536 };
    for (const storage of ["f16", "bf16", "i8", "i2"] as const) {
      assertEquals(
        selectLinearStrategy(facts(shape, storage, splitK)),
        { id: "gemm-splitk", slices: 4, v4: true, groupSize: undefined },
        storage,
      );
    }
    assertEquals(selectLinearStrategy(facts(shape, "i4", { ...splitK, groupSize: 32 })), {
      id: "gemm-splitk",
      slices: 4,
      v4: true,
      groupSize: 32,
    });
    // The scalar form where n is not a multiple of 4.
    assertEquals(selectLinearStrategy(facts({ m: 128, n: 37, k: 1536 }, "bf16", splitK)), {
      id: "gemm-splitk",
      slices: 4,
      v4: false,
      groupSize: undefined,
    });
  });

  it("leaves a short reduction and f16 compute on their kernels", () => {
    assertEquals(idOf({ m: 16, n: 64, k: 448 }, "f32", splitK), "gemm-f32");
    const f16 = { knobs: { linearSplitK: GRID_DEVICE, linearCompute: "f16" } } as const;
    assertEquals(idOf({ m: 16, n: 64, k: 1536 }, "f32", f16), "gemm-f16");
    assertEquals(idOf({ m: 128, n: 64, k: 1536 }, "f16", f16), "gemm-f16");
  });

  it("leaves the linears the i8a8 path and the packed pairing take on their kernels", () => {
    const a8 = { knobs: { linearSplitK: GRID_DEVICE, linearCompute: "a8" } } as const;
    assertEquals(idOf({ m: 128, n: 64, k: 1536 }, "i8", a8), "i8a8");
    assertEquals(idOf({ m: 128, n: 64, k: 1536 }, "i4", { ...a8, groupSize: 32 }), "i8a8");
    // Under a8 a float-stored weight computes in f32, so the option applies to it.
    assertEquals(idOf({ m: 128, n: 64, k: 1536 }, "bf16", a8), "gemm-splitk");
    const parallel = {
      linearSplitK: GRID_DEVICE,
      linearGemvReduce: "parallel",
      integerGemv: true,
    } as const;
    assertEquals(
      idOf(INTEGER_I2, "i2", { knobs: parallel, packed: { role: "read" } }),
      "integer-gemv",
    );
    assertThrows(
      () => selectLinearStrategy(facts(INTEGER_I2, "i2", { ...splitK, packed: { role: "read" } })),
      ExecutionError,
      "lands on neither the parallel GEMV nor the integer GEMV",
    );
  });

  it("comes after the GEMV family: one row keeps the sequential GEMV, and few rows of an integer storage the row-block GEMV", () => {
    assertEquals(idOf({ m: 1, n: 64, k: 1536 }, "f32", splitK), "gemv-m1");
    assertEquals(idOf({ m: 16, n: 64, k: 1536 }, "i8", splitK), "gemv-rows");
    assertEquals(idOf({ m: 64, n: 64, k: 1536 }, "i4", { ...splitK, groupSize: 32 }), "gemv-rows");
  });

  it("takes the count rule E gives and keeps the reference GEMM where rule E does not split", () => {
    const slicesOf = (m: number, n: number, k: number): number | undefined => {
      const choice = selectLinearStrategy(facts({ m, n, k }, "f32", splitK));
      return choice.id === "gemm-splitk" ? choice.slices : undefined;
    };
    assertEquals(slicesOf(16, 64, 4304), 4);
    assertEquals(slicesOf(16, 64, 1000), 2);
    assertEquals(slicesOf(16, 64, 496), undefined);
    assertEquals(slicesOf(2048, 2048, 1536), undefined);
    assertEquals(slicesOf(768, 2048, 1536), undefined);
  });

  it("is not taken without the option, nor on a profile without the grid-fill rule", () => {
    assertEquals(idOf({ m: 16, n: 64, k: 1536 }, "f32"), "gemm-f32");
    const ungridded = {
      knobs: { linearSplitK: { ...GRID_DEVICE, geometryProfile: DEFAULT_GEOMETRY_PROFILE } },
    } as const;
    assertEquals(idOf({ m: 16, n: 64, k: 1536 }, "f32", ungridded), "gemm-f32");
  });
});

describe("with packed activations declared by the fusion pass", () => {
  const packed = { role: "read" } as const;
  const parallel = { linearGemvReduce: "parallel" } as const;

  it("takes the integer GEMV before anything else when integerGemv names a variant for the shape", () => {
    const choice = selectLinearStrategy(
      facts(INTEGER_I2, "i2", { knobs: { ...parallel, integerGemv: true }, packed }),
    );
    assertEquals(choice.id, "integer-gemv");
  });

  it("keeps the same linear on the parallel GEMV that reads f32 activations when its producer was not packed", () => {
    assertEquals(
      idOf(INTEGER_I2, "i2", { knobs: { ...parallel, integerGemv: true } }),
      "gemv-parallel",
    );
  });

  it("refuses a packed linear that lands on no kernel reading packed words", () => {
    // Sequential reduction: neither the packed parallel GEMV nor the integer GEMV.
    assertThrows(
      () => selectLinearStrategy(facts(INTEGER_I2, "i2", { packed })),
      ExecutionError,
      "lands on neither the parallel GEMV nor the integer GEMV",
    );
  });

  it("refuses a packed linear that is a byte-plane GEMV linear, which reads f32 activations", () => {
    assertThrows(
      () =>
        selectLinearStrategy(
          facts(LM_HEAD_I2, "i2", { knobs: { ...parallel, linearGemvPlanes: true }, packed }),
        ),
      ExecutionError,
      "is a byte-plane GEMV linear",
    );
  });
});

describe("combinations that are not implemented", () => {
  it("refuses an i2 weight under any compute but f32, naming the rule", () => {
    assertThrows(
      () =>
        selectLinearStrategy(
          facts({ m: 1, n: 64, k: 64 }, "i2", { knobs: { linearCompute: "a8" } }),
        ),
      ExecutionError,
      "i2 residency supports only linearCompute 'f32'",
    );
  });

  it("refuses f16 compute on an i8 or i4 weight instead of dropping to f32", () => {
    const f16 = { knobs: { linearCompute: "f16" } } as const;
    assertThrows(
      () => selectLinearStrategy(facts({ m: 128, n: 64, k: 64 }, "i8", f16)),
      ExecutionError,
      "w8a16 is not implemented",
    );
    assertThrows(
      () => selectLinearStrategy(facts({ m: 128, n: 64, k: 64 }, "i4", { ...f16, groupSize: 32 })),
      ExecutionError,
      "w4a16 is not implemented",
    );
  });

  it("refuses a folded producer on a linear that does not take the integer dot products", () => {
    assertThrows(
      () =>
        selectLinearStrategy(
          facts({ m: 128, n: 64, k: 64 }, "i8", { prologue: { op: "gelu_tanh" } }),
        ),
      ExecutionError,
      "declared with a gelu_tanh prologue",
    );
  });
});

describe("resolveLinearStrategy (the same decision, for a caller that asks before it declares)", () => {
  it("returns the refusal's message instead of throwing", () => {
    const resolution = resolveLinearStrategy(
      facts({ m: 1, n: 64, k: 64 }, "i2", { knobs: { linearCompute: "a8" } }),
    );
    assertEquals(resolution, {
      refusal: "linear: i2 residency supports only linearCompute 'f32'",
    });
  });

  it("answers the fusion pass's question 'would this linear read packed words?'", () => {
    const asked = (shape: Parameters<typeof facts>[0], knobs: Partial<LinearKnobs>): boolean => {
      const resolution = resolveLinearStrategy(
        facts(shape, "i2", { knobs, packed: { role: "read" } }),
      );
      return (
        "choice" in resolution &&
        (resolution.choice.id === "integer-gemv" || resolution.choice.id === "gemv-parallel-packed")
      );
    };
    const parallel = { linearGemvReduce: "parallel" } as const;
    assertEquals(asked(INTEGER_I2, { ...parallel, integerGemv: true }), true);
    // Not a measured packed row and no integer variant: the pairing would be refused.
    assertEquals(asked({ m: 1, n: 64, k: 64 }, parallel), false);
    // A byte-plane GEMV linear reads f32 activations.
    assertEquals(asked(LM_HEAD_I2, { ...parallel, linearGemvPlanes: true }), false);
  });

  it("answers the fusion pass's question 'would this linear absorb its producer?'", () => {
    const asked = (storage: "i8" | "f32", knobs: Partial<LinearKnobs>): boolean => {
      const resolution = resolveLinearStrategy(
        facts({ m: 128, n: 64, k: 64 }, storage, { knobs, prologue: { op: "gelu_tanh" } }),
      );
      return "choice" in resolution && resolution.choice.id === "i8a8";
    };
    assertEquals(asked("i8", { linearCompute: "a8" }), true);
    assertEquals(asked("i8", {}), false);
    assertEquals(asked("f32", { linearCompute: "a8" }), false);
  });
});

describe("linearKnobsOf", () => {
  it("fills in the Session's omitted values", () => {
    assertEquals(linearKnobsOf({}), DEFAULTS);
    assertEquals(linearKnobsOf({ linearCompute: "a8", integerGemv: true }), {
      ...DEFAULTS,
      linearCompute: "a8",
      integerGemv: true,
    });
  });
});
