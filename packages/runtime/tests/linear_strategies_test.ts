/**
 * The selection of a linear's strategy (`src/runtime/linear-strategies.ts`): which kernel a linear
 * takes for its shape, the storage of its weight, the Session's options and what the fusion pass
 * declared for it; that the order of the table decides between strategies whose cases overlap; and
 * that a combination nothing implements is refused instead of falling to another path.
 */

import { assertEquals, assertThrows } from "@std/assert";
import { describe, it } from "vite-plus/test";
import { CodegenError } from "../src/codegen/errors.ts";
import { DEFAULT_GEOMETRY_PROFILE } from "../src/kernels/geometry-profile.ts";
import { linearWgsl } from "../src/kernels/linear.ts";
import {
  LINEAR_I8A8_MAX_K,
  LINEAR_W4A8_MAX_GROUP,
  linearI8a8Params,
} from "../src/kernels/linear-i8a8.ts";
import type { WeightStorage } from "../src/kernels/weight-storage.ts";
import {
  LINEAR_STRATEGIES,
  linearComputeViolation,
  type LinearFacts,
  type LinearKnobs,
  linearKnobsOf,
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

describe("with the private option that allows the split-K GEMM", () => {
  const splitK = { knobs: { linearSplitK: true } } as const;

  it("cuts the reduction of an f32-stored weight into the most slices that leave 256 terms each", () => {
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
    const f16 = { knobs: { linearSplitK: true, linearCompute: "f16" } } as const;
    assertEquals(idOf({ m: 16, n: 64, k: 1536 }, "f32", f16), "gemm-f16");
    assertEquals(idOf({ m: 128, n: 64, k: 1536 }, "f16", f16), "gemm-f16");
  });

  it("leaves the linears the i8a8 path and the packed pairing take on their kernels", () => {
    const a8 = { knobs: { linearSplitK: true, linearCompute: "a8" } } as const;
    assertEquals(idOf({ m: 128, n: 64, k: 1536 }, "i8", a8), "i8a8");
    assertEquals(idOf({ m: 128, n: 64, k: 1536 }, "i4", { ...a8, groupSize: 32 }), "i8a8");
    // Under a8 a float-stored weight computes in f32, so the option applies to it.
    assertEquals(idOf({ m: 128, n: 64, k: 1536 }, "bf16", a8), "gemm-splitk");
    const parallel = {
      linearSplitK: true,
      linearGemvReduce: "parallel",
      integerGemv: true,
    } as const;
    assertEquals(
      idOf(INTEGER_I2, "i2", { knobs: parallel, packed: { role: "read" } }),
      "integer-gemv",
    );
    assertThrows(
      () =>
        selectLinearStrategy(
          facts(INTEGER_I2, "i2", { knobs: { linearSplitK: true }, packed: { role: "read" } }),
        ),
      ExecutionError,
      "lands on neither the parallel GEMV nor the integer GEMV",
    );
  });

  it("comes after the GEMV family: one row keeps the sequential GEMV, and few rows of an integer storage the row-block GEMV", () => {
    assertEquals(idOf({ m: 1, n: 64, k: 1536 }, "f32", splitK), "gemv-m1");
    assertEquals(idOf({ m: 16, n: 64, k: 1536 }, "i8", splitK), "gemv-rows");
    assertEquals(idOf({ m: 64, n: 64, k: 1536 }, "i4", { ...splitK, groupSize: 32 }), "gemv-rows");
  });

  it("cuts a tile count no slice count divides and a K off the K tile, and never below 16 K tiles a slice", () => {
    const slicesOf = (k: number): number | undefined => {
      const choice = selectLinearStrategy(facts({ m: 16, n: 64, k }, "f32", splitK));
      return choice.id === "gemm-splitk" ? choice.slices : undefined;
    };
    // 269 tiles: 16 slices of 16 and 17 tiles.
    assertEquals(slicesOf(4304), 16);
    // 63 tiles, the last of 8 terms: 2 slices (4 would leave 15 tiles a slice).
    assertEquals(slicesOf(1000), 2);
    // 32 tiles, the last of one term: 2 slices of 16 tiles.
    assertEquals(slicesOf(497), 2);
    // 31 tiles: K is smaller than 2 slices × 16 tiles, so the reference GEMM keeps it.
    assertEquals(slicesOf(496), undefined);
  });

  it("is not taken without the option", () => {
    assertEquals(idOf({ m: 16, n: 64, k: 1536 }, "f32"), "gemm-f32");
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

  /**
   * The kernels keep their own guards on these combinations as internal assertions; the selection
   * and admission refuse through `linearComputeViolation`. Fault: relax one side only (drop the i4
   * half of the f16 rule) — the two verdicts differ for i4.
   */
  it("matches the f16 GEMM's own refusals storage for storage", () => {
    for (const storage of ["f32", "f16", "bf16", "i8", "i4", "i2"] as const) {
      const groupSize = storage === "i4" ? 32 : undefined;
      const refused =
        linearComputeViolation(
          "[1,64] × [64,64]",
          { weightStorage: storage, groupSize, n: 64, k: 64 },
          "f16",
        ) !== undefined;
      let thrown = false;
      try {
        linearWgsl(storage, true, "f16", undefined, groupSize);
      } catch (error) {
        if (!(error instanceof CodegenError)) throw error;
        thrown = true;
      }
      assertEquals(thrown, refused, storage);
    }
  });

  /** Fault: move one bound of the i8a8 params (k, the group or n · k) — that pair's verdicts differ. */
  it("matches the i8a8 params' own refusals on each side of each bound", () => {
    const cases = [
      { storage: "i8", n: 4, k: LINEAR_I8A8_MAX_K, groupSize: undefined },
      { storage: "i8", n: 4, k: LINEAR_I8A8_MAX_K + 4, groupSize: undefined },
      { storage: "i4", n: 1, k: LINEAR_W4A8_MAX_GROUP, groupSize: LINEAR_W4A8_MAX_GROUP },
      { storage: "i4", n: 1, k: LINEAR_W4A8_MAX_GROUP + 4, groupSize: LINEAR_W4A8_MAX_GROUP + 4 },
      { storage: "i4", n: 131071, k: 32768, groupSize: 32 },
      { storage: "i4", n: 131072, k: 32768, groupSize: 32 },
    ] as const;
    const verdicts = cases.map(({ storage, n, k, groupSize }) => {
      const refused =
        linearComputeViolation(
          `[1,${k}] × [${n},${k}]`,
          { weightStorage: storage, groupSize, n, k },
          "a8",
        ) !== undefined;
      let thrown = false;
      try {
        linearI8a8Params(1, n, k, groupSize);
      } catch (error) {
        if (!(error instanceof CodegenError)) throw error;
        thrown = true;
      }
      assertEquals(thrown, refused, `${storage} n=${n} k=${k} group=${groupSize}`);
      return refused;
    });
    // Each bound is crossed: the first of each pair passes, the second is refused.
    assertEquals(verdicts, [false, true, false, true, false, true]);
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
