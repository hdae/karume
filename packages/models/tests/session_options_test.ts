// The mapping from the manifest's `session` (manifest-owned vocabulary) to runtime
// `SessionOptions`, its composition with explicit settings, and the judgement of the result on the
// graphs of the Sessions that receive it. The mapping is the spelling contract of ADR 0038 §3 itself,
// and a gap is a **silent degradation** (runtime silently ignores unknown keys). Every family uses the
// same functions, so their checks are gathered here in one place too (originally they were split
// into two, in the anima / sbv2 pipeline tests, and the other families had no check that called the
// mapping directly).

import { assert, assertEquals, assertThrows } from "@std/assert";
import { describe, it, test } from "vite-plus/test";
import type { SessionSpec } from "@karume/hub";
import { sessionOptionsViolation } from "@karume/runtime";
import { numericLevels } from "../../runtime/src/runtime/numerics.ts";
import { mergeGraph } from "../../runtime/tests/helpers/merged-graph.ts";
import type { DeclarationJson } from "../../runtime/tests/helpers/model-fixture.ts";
import { ModelInputError } from "../src/errors.ts";
import {
  composeSessionOptions,
  type ReceivingSession,
  receivingSessions,
  resolveSessionOptions,
  type SessionSettings,
  toSessionOptions,
} from "../src/session/options.ts";
import { FAMILY_SESSION_ROUTINGS } from "./helpers/session-routing.ts";

test("toSessionOptions: maps the declared keys one by one (an unspecified key creates no field at all)", () => {
  assertEquals(toSessionOptions({}), {});
  assertEquals(toSessionOptions({ numerics: { level: "reorder" } }), {
    numerics: { level: "reorder" },
  });
  assertEquals(toSessionOptions({ numerics: { ops: { linear: "exact" } } }), {
    numerics: { ops: { linear: "exact" } },
  });
  assertEquals(toSessionOptions({ linearCompute: "a8" }), { linearCompute: "a8" });
  assertEquals(toSessionOptions({ attentionCompute: "f16" }), { attentionCompute: "f16" });
  assertEquals(toSessionOptions({ attentionScoreStorage: "f16" }), {
    attentionScoreStorage: "f16",
  });
  // All three keys of the distribution's default quant (f16+dit8-a8-attn8-s16) must pass. Dropping
  // even one is the silent degradation "s16 in name only".
  assertEquals(
    toSessionOptions({
      linearCompute: "a8",
      attentionCompute: "a8",
      attentionScoreStorage: "f16",
    }),
    {
      linearCompute: "a8",
      attentionCompute: "a8",
      attentionScoreStorage: "f16",
    },
  );
});

test("toSessionOptions: does not map a knob the manifest side does not have (submitPolicy)", () => {
  // `SessionOptions.submitPolicy` is the TDR budget = **host policy**, so distributors do not get
  // to write it (reason ③ of ADR 0038 §3). Rewriting the mapping as a pass-through spread could let
  // it slip through here.
  const mapped = toSessionOptions({ linearCompute: "a8" }) as Record<string, unknown>;
  assertEquals(Object.hasOwn(mapped, "submitPolicy"), false);
  assertEquals(Object.keys(mapped), ["linearCompute"]);
});

test("toSessionOptions: maps every key of SessionSpec (detects a key left behind when one is added)", () => {
  // The mapping's coverage is pinned by type through `WRITERS` in `src/session/options.ts` (the
  // exhaustive table of `Required<SessionSpec>`), so a new key is a **compile error**. This is the
  // counterpart that checks at run time that this type check is alive (a change that loosens the
  // type would pass the type check) — it passes a spec with every key filled and confirms that the
  // resulting key set equals the input's.
  const full: Required<SessionSpec> = {
    numerics: { level: "reorder", ops: { attention: "exact" } },
    linearCompute: "f16",
    convCompute: "a8",
    attentionCompute: "f16",
    attentionScoreStorage: "f16",
    packedStaticQuantize: false,
    integerGemv: false,
  };
  const mapped = toSessionOptions(full) as Record<string, unknown>;
  assertEquals(Object.keys(mapped).sort(), Object.keys(full).sort());
});

test("toSessionOptions: keeps explicit false and true for the int8 GEMV booleans", () => {
  for (const value of [false, true]) {
    const spec = {
      packedStaticQuantize: value,
      integerGemv: value,
    };
    assertEquals(toSessionOptions(spec), spec);
  }
});

// ---- Composition (explicit > quant declaration > runtime default) — ADR 0058 addendum 2026-09-26
// ---- (`composeSessionOptions`, the half of `resolveSessionOptions` that needs no graph)

/** A spec with every key filled (a new key fails this declaration's type check). */
const FULL: Required<SessionSpec> = {
  numerics: { level: "reorder" },
  linearCompute: "f32",
  convCompute: "f32",
  attentionCompute: "f32",
  attentionScoreStorage: "f32",
  packedStaticQuantize: false,
  integerGemv: false,
};

/**
 * Reproduces an explicit setting from a caller outside the types (a JS consumer) — TS types do not
 * guard this path.
 */
const overridesWith = (key: string, value: unknown): SessionSettings => {
  const overrides: SessionSettings = {};
  Object.defineProperty(overrides, key, { value, enumerable: true });
  return overrides;
};

describe("composeSessionOptions: precedence per key", () => {
  it("uses the explicit value if present, otherwise the declaration, and creates no field if neither exists", () => {
    assertEquals(composeSessionOptions({}, {}, "test"), {});
    assertEquals(composeSessionOptions({ linearCompute: "a8" }, {}, "test"), {
      linearCompute: "a8",
    });
    assertEquals(
      composeSessionOptions(
        { linearCompute: "a8", attentionCompute: "a8" },
        {
          linearCompute: "f16",
        },
        "test",
      ),
      { linearCompute: "f16", attentionCompute: "a8" },
    );
    assertEquals(composeSessionOptions({}, { attentionScoreStorage: "f16" }, "test"), {
      attentionScoreStorage: "f16",
    });
  });

  it("an explicit false wins over a declared true, and undefined means 'not specified' so the declaration stays", () => {
    const declared = {
      numerics: { ops: { linear: "reorder" } },
      packedStaticQuantize: true,
    } as const;
    assertEquals(composeSessionOptions(declared, { packedStaticQuantize: false }, "test"), {
      numerics: { ops: { linear: "reorder" } },
      packedStaticQuantize: false,
    });
    assertEquals(
      composeSessionOptions(declared, { packedStaticQuantize: undefined }, "test"),
      declared,
    );
  });

  it("does not reject values that depend on GPU capabilities (f16 compute) at this layer", () => {
    assertEquals(composeSessionOptions({}, { linearCompute: "f16" }, "test"), {
      linearCompute: "f16",
    });
  });
});

describe("composeSessionOptions: numerics composes per field", () => {
  it("an explicit level wins over the declared level", () => {
    assertEquals(
      composeSessionOptions(
        { numerics: { level: "reorder" } },
        { numerics: { level: "exact" } },
        "test",
      ),
      { numerics: { level: "exact" } },
    );
  });

  it("an explicit op kind wins over the same declared op kind and keeps the other declared ones", () => {
    assertEquals(
      composeSessionOptions(
        { numerics: { ops: { linear: "reorder", attention: "reorder" } } },
        { numerics: { ops: { attention: "exact" } } },
        "test",
      ),
      { numerics: { ops: { linear: "reorder", attention: "exact" } } },
    );
  });

  it("an explicit { ops: { attention: 'exact' } } keeps a declared level 'reorder' for linear", () => {
    const effective = composeSessionOptions(
      { numerics: { level: "reorder" } },
      { numerics: { ops: { attention: "exact" } } },
      "test",
    );
    assertEquals(effective, { numerics: { level: "reorder", ops: { attention: "exact" } } });
    assertEquals(numericLevels(effective.numerics), {
      linear: "reorder",
      attention: "exact",
      rms_norm: "reorder",
    });
  });

  it("an explicit level keeps the declared op kinds (the narrower scope still wins)", () => {
    const effective = composeSessionOptions(
      { numerics: { ops: { attention: "exact" } } },
      { numerics: { level: "reorder" } },
      "test",
    );
    assertEquals(effective, { numerics: { level: "reorder", ops: { attention: "exact" } } });
    assertEquals(numericLevels(effective.numerics), {
      linear: "reorder",
      attention: "exact",
      rms_norm: "reorder",
    });
  });

  it("with one side only, that side is the value as given", () => {
    assertEquals(composeSessionOptions({ numerics: { level: "reorder" } }, {}, "test"), {
      numerics: { level: "reorder" },
    });
    assertEquals(composeSessionOptions({}, { numerics: { ops: { linear: "reorder" } } }, "test"), {
      numerics: { ops: { linear: "reorder" } },
    });
  });

  it("an explicit null or non-object numerics is a ModelInputError, not a fall-back to the declaration", () => {
    for (const value of [null, 0, "reorder", true, []]) {
      assertThrows(
        () => composeSessionOptions(FULL, overridesWith("numerics", value), "test"),
        ModelInputError,
        "test: options.numerics must be an object",
      );
    }
  });

  for (const [numerics, message] of [
    [{ level: "parallel" }, "options.numerics.level"],
    [{ level: null }, "options.numerics.level"],
    [{ ops: null }, "options.numerics.ops must be an object"],
    [{ ops: "exact" }, "options.numerics.ops must be an object"],
    [{ ops: [] }, "options.numerics.ops must be an object"],
    [{ ops: { attention: "parallel" } }, "options.numerics.ops.attention"],
    [{ ops: { gemv: "reorder" } }, "options.numerics.ops.gemv is not an op kind"],
    [{ levle: "exact" }, "options.numerics.levle is not a field"],
  ] as const) {
    it(`an explicit ${JSON.stringify(numerics)} is a ModelInputError, not a fall-back to the declaration`, () => {
      assertThrows(
        () => composeSessionOptions(FULL, overridesWith("numerics", numerics), "test"),
        ModelInputError,
        `test: ${message}`,
      );
    });
  }
});

describe("composeSessionOptions: settings that cannot be accepted", () => {
  it("an invalid explicit value does not fall back to the declaration, throws ModelInputError and never converts the value", () => {
    let conversions = 0;
    const object = {
      [Symbol.toPrimitive](): string {
        conversions++;
        return "f32";
      },
    };
    // `numerics` has its own cases above (its diagnostic is the runtime's, per field).
    const messages: Readonly<Record<Exclude<keyof SessionSpec, "numerics">, string>> = {
      linearCompute: "linearCompute is invalid",
      convCompute: "convCompute is invalid",
      attentionCompute: "attentionCompute is invalid",
      attentionScoreStorage: "attentionScoreStorage is invalid",
      packedStaticQuantize: "packedStaticQuantize must be a boolean",
      integerGemv: "integerGemv must be a boolean",
    };
    for (const [key, message] of Object.entries(messages)) {
      for (const value of [null, 0, "bogus", [], object]) {
        // The declaration is filled with accepted values — a regression that falls back to it with
        // `??` would pass here.
        assertThrows(
          () => composeSessionOptions(FULL, overridesWith(key, value), "test"),
          ModelInputError,
          `test: ${message}`,
        );
      }
    }
    assertEquals(conversions, 0);
  });

  it("a combination violation uses runtime's verdict and message, with the thrown type chosen by origin", () => {
    // Arising from the declaration alone = an asset inconsistency (the caller cannot fix it by
    // changing settings) → plain Error.
    const declaredOnly = { attentionCompute: "f16", attentionScoreStorage: "f16" } as const;
    const fromAsset = assertThrows(() => composeSessionOptions(declaredOnly, {}, "test"));
    assert(fromAsset instanceof Error && !(fromAsset instanceof ModelInputError));
    assertEquals(fromAsset.message, `test: ${sessionOptionsViolation(declaredOnly)}`);
    // Arising only with an explicit setting involved = an input error → ModelInputError (the
    // message comes from the same single runtime function).
    const fromInput = assertThrows(
      () =>
        composeSessionOptions(
          { attentionScoreStorage: "f16" },
          {
            attentionCompute: "f16",
          },
          "test",
        ),
      ModelInputError,
    );
    assertEquals(fromInput.message, fromAsset.message);
  });

  it("passes when an explicit setting resolves a violation in the declaration", () => {
    // Even a combination runtime rejects from the declaration alone (packed activations × a8)
    // passes if the effective settings are accepted (the accepted set is decided by the effective
    // settings alone).
    const declared = {
      linearCompute: "a8",
      numerics: { ops: { linear: "reorder" } },
      packedStaticQuantize: true,
    } as const;
    assertThrows(
      () => composeSessionOptions(declared, {}, "test"),
      Error,
      'packedStaticQuantize needs linear at the level "reorder" (numerics) with linearCompute "f32"',
    );
    assertEquals(composeSessionOptions(declared, { linearCompute: "f32" }, "test"), {
      linearCompute: "f32",
      numerics: { ops: { linear: "reorder" } },
      packedStaticQuantize: true,
    });
  });

  it("accepts an explicit integerGemv only on top of the packed activations it requires", () => {
    const packed = {
      numerics: { ops: { linear: "reorder" } },
      packedStaticQuantize: true,
    } as const;
    assertEquals(composeSessionOptions(packed, { integerGemv: true }, "test"), {
      ...packed,
      integerGemv: true,
    });
    const requires = `test: ${sessionOptionsViolation({ integerGemv: true })}`;
    assert(requires.includes("integerGemv requires packedStaticQuantize: true"));
    assertThrows(
      () => composeSessionOptions({}, { integerGemv: true }, "test"),
      ModelInputError,
      requires,
    );
    // An explicit false lifts the packed declaration the integer GEMV depends on: input-caused.
    assertThrows(
      () =>
        composeSessionOptions(
          { ...packed, integerGemv: true },
          { packedStaticQuantize: false },
          "test",
        ),
      ModelInputError,
      requires,
    );
  });
});

// ---- The judgement on the receiving Sessions' graphs (ADR 0147 decision 7) ----

/** One linear `[M, 64] × [64, 64]` whose weight is stored as `codec` (or borrowed). */
const linearDeclaration = (shared: boolean): DeclarationJson => ({
  format: "karume-ir",
  version: 2,
  requires: { ops: ["linear"] },
  symbols: ["M"],
  inputs: [{ name: "x", dtype: "f32", shape: ["M", 64] }],
  outputs: ["y"],
  initializers: { w: shared ? { shared: true } : {}, b: {} },
  values: {
    w: { dtype: "f32", shape: [64, 64] },
    b: { dtype: "f32", shape: [64] },
    y: { dtype: "f32", shape: ["M", 64] },
  },
  nodes: [{ op: "linear", ins: ["x", "w", "b"], outs: ["y"], attrs: {} }],
});
const linearGraph = (codec: "int8-sym" | "f32") =>
  mergeGraph(linearDeclaration(false), { w: codec });
const I8 = linearGraph("int8-sym");
const F32 = linearGraph("f32");

/** One Session receiving every key. */
const receiving = (role: string, graph: ReceivingSession["graph"]): ReceivingSession => ({
  role,
  graph,
  receives: "all",
});

/** The refusal of `run`, checked to be of exactly `type` (an `Error` that is not a `ModelInputError`, or one). */
const refusalOf = (run: () => unknown, type: "asset" | "input"): string => {
  const error = assertThrows(run);
  assert(error instanceof Error);
  assertEquals(error instanceof ModelInputError, type === "input", error.message);
  return error.message;
};

describe("resolveSessionOptions: the effective settings judged on the receiving Sessions", () => {
  /**
   * Fault: judge the settings without the receivers\' graphs (accept every value the runtime\'s
   * combination check passes) — f16 on the i8 linear passes, and the first run refuses it.
   */
  it("refuses a value a receiving Session cannot run: an Error when declared, a ModelInputError when explicit, naming where, the key, the value and the component", () => {
    const message =
      "test: linearCompute \"f16\" cannot run on 'model': linear [M,64] × [64,64]: linearCompute 'f16'" +
      " cannot be combined with i8-resident weights (w8a16 is not implemented)." +
      " Set linearCompute to 'a8', or store this weight as f32 / f16 / bf16";
    const receivers = [receiving("model", I8)];
    assertEquals(
      refusalOf(
        () => resolveSessionOptions(receivers, { linearCompute: "f16" }, {}, "test"),
        "asset",
      ),
      message,
    );
    assertEquals(
      refusalOf(
        () => resolveSessionOptions(receivers, {}, { linearCompute: "f16" }, "test"),
        "input",
      ),
      message,
    );
  });

  /**
   * The declaration is judged on its own, whatever the caller sets: a declared value the graphs
   * cannot run, or have no place for, is an asset inconsistency on every load. Fault: judge only the
   * composed settings — the declared f16 hidden by the explicit a8 loads, and the declared conv a8
   * beside an explicit linear key is classified as the caller's.
   */
  it("a declared value the receiving graphs cannot take is a plain Error before fetching (even when hidden by an explicit value)", () => {
    assertEquals(
      refusalOf(
        () =>
          resolveSessionOptions(
            [receiving("model", I8)],
            { linearCompute: "f16" },
            { linearCompute: "a8" },
            "test",
          ),
        "asset",
      ),
      "test: linearCompute \"f16\" cannot run on 'model': linear [M,64] × [64,64]: linearCompute 'f16'" +
        " cannot be combined with i8-resident weights (w8a16 is not implemented)." +
        " Set linearCompute to 'a8', or store this weight as f32 / f16 / bf16",
    );
    assertEquals(
      refusalOf(
        () =>
          resolveSessionOptions(
            [receiving("model", F32)],
            { attentionCompute: "a8" },
            { attentionCompute: "f32" },
            "test",
          ),
        "asset",
      ),
      "test: attentionCompute \"a8\" has no effect: no op of 'model' takes it at any input shape",
    );
    // A declared key the caller did not set stays the declaration's, whatever else the caller sets.
    assertEquals(
      refusalOf(
        () =>
          resolveSessionOptions(
            [receiving("model", F32)],
            { linearCompute: "f16", convCompute: "a8" },
            { linearCompute: "f32" },
            "test",
          ),
        "asset",
      ),
      "test: convCompute \"a8\" has no effect: no op of 'model' takes it at any input shape",
    );
  });

  /**
   * A declaration whose packed activations rely on the linear level a caller supplies (the
   * combination is checked on the composed settings) is judged completed with that level, and the
   * refusal of its packed key stays the declaration's. Fault: classify by whether the declaration
   * alone is refused the same way — it breaks the combination on its own, so the refusal reads as
   * the caller's.
   */
  it("judges declared packed activations with the level the caller supplies, as the declaration's", () => {
    assertEquals(
      refusalOf(
        () =>
          resolveSessionOptions(
            [receiving("model", F32)],
            { packedStaticQuantize: true },
            { numerics: { ops: { linear: "reorder" } } },
            "test",
          ),
        "asset",
      ),
      "test: packedStaticQuantize true has no effect: no op of 'model' takes it at any input shape",
    );
    // The caller's own packed key on the same graph is the caller's.
    assertEquals(
      refusalOf(
        () =>
          resolveSessionOptions(
            [receiving("model", F32)],
            {},
            { numerics: { ops: { linear: "reorder" } }, packedStaticQuantize: true },
            "test",
          ),
        "input",
      ),
      "test: packedStaticQuantize true has no effect: no op of 'model' takes it at any input shape",
    );
  });

  /** Fault: accept a value without a place — a8 on the f32 linear passes and changes nothing. */
  it("refuses a value no receiving Session has a place for, by origin", () => {
    const message =
      "test: linearCompute \"a8\" has no effect: no op of 'model' takes it at any input shape";
    const receivers = [receiving("model", F32)];
    assertEquals(
      refusalOf(
        () => resolveSessionOptions(receivers, { linearCompute: "a8" }, {}, "test"),
        "asset",
      ),
      message,
    );
    assertEquals(
      refusalOf(
        () => resolveSessionOptions(receivers, {}, { linearCompute: "a8" }, "test"),
        "input",
      ),
      message,
    );
  });

  it("judges no reference value and never numerics", () => {
    const settings = { numerics: { level: "reorder" }, linearCompute: "f32" } as const;
    assertEquals(resolveSessionOptions([receiving("model", F32)], settings, {}, "test"), settings);
  });

  /**
   * The union rule: refused when any receiving Session cannot run the value, accepted when at least
   * one has a place for it. Fault: require a place in every receiving Session — the f32 graph has
   * none for a8 and the pair is refused.
   */
  it("accepts a value one receiving Session has a place for, and refuses one any of them cannot run", () => {
    const pair = [receiving("int8", I8), receiving("float", F32)];
    assertEquals(resolveSessionOptions(pair, { linearCompute: "a8" }, {}, "test"), {
      linearCompute: "a8",
    });
    assert(
      refusalOf(
        () => resolveSessionOptions(pair, { linearCompute: "f16" }, {}, "test"),
        "asset",
      ).startsWith(`test: linearCompute "f16" cannot run on 'int8': `),
    );
  });

  /**
   * Fault: judge every key on every receiving Session, whatever its route — the i8 linear of the
   * Session that receives only the conv knob counts as an a8 place.
   */
  it("counts a key only on the Sessions whose route receives it", () => {
    const receivers: readonly ReceivingSession[] = [
      receiving("transformer", F32),
      { role: "vae", graph: I8, receives: ["convCompute"] },
    ];
    assertEquals(
      refusalOf(
        () => resolveSessionOptions(receivers, { linearCompute: "a8" }, {}, "test"),
        "asset",
      ),
      "test: linearCompute \"a8\" has no effect: no op of 'transformer' takes it at any input shape",
    );
    assertEquals(
      refusalOf(
        () =>
          resolveSessionOptions(
            [{ role: "vae", graph: I8, receives: ["convCompute"] }],
            { linearCompute: "a8" },
            {},
            "test",
          ),
        "asset",
      ),
      'test: linearCompute "a8" has no effect: no component of this model receives it',
    );
  });

  /** Fault: judge a borrower without its lender — its borrowed i8 weight reads as f32, no place. */
  it("judges a component that borrows weights with its lender's graph", () => {
    const borrower = mergeGraph(linearDeclaration(true));
    assertEquals(
      resolveSessionOptions(
        [{ role: "skip", graph: borrower, receives: "all", lender: { role: "dit", graph: I8 } }],
        { linearCompute: "a8" },
        {},
        "test",
      ),
      { linearCompute: "a8" },
    );
  });

  /**
   * The packed pairing is planned at sampled bindings; one the planner refuses stays a refusal of
   * the option with the subject and the key. The fixture's activation `[1, H]` takes the first
   * reader's k (2048), and the second reader's weight `[16, 1024]` cannot be planned on it. Fault:
   * let the planner's error out of the judgement — a bare `ExecutionError` with no subject.
   */
  it("refuses packed activations whose pairing cannot be planned at a sampled binding, naming where and the key", () => {
    const graph = mergeGraph({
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
    const message = refusalOf(
      () =>
        resolveSessionOptions(
          [receiving("model", graph)],
          {},
          { numerics: { level: "reorder" }, packedStaticQuantize: true },
          "test",
        ),
      "input",
    );
    assert(
      message.startsWith(
        "test: packedStaticQuantize true cannot run on 'model': the packed pairing cannot be judged:" +
          ' the graph cannot be planned at {"H":2048} (',
      ),
      message,
    );
  });

  it("refuses an empty list of receiving Sessions", () => {
    refusalOf(() => resolveSessionOptions([], {}, {}, "test"), "asset");
  });
});

describe("receivingSessions and the families' routings", () => {
  it("takes the routed roles among the opened ones, with their lenders' graphs", () => {
    const skip = mergeGraph(linearDeclaration(true));
    const graphs = new Map([
      ["dit", I8],
      ["skip", skip],
      ["text", F32],
    ]);
    const open = (role: string) => {
      const graph = graphs.get(role);
      assert(graph !== undefined, role);
      return { graph };
    };
    const routing = { dit: { receives: "all" }, skip: { receives: "all", lender: "dit" } } as const;
    assertEquals(receivingSessions(routing, open, ["text", "dit", "skip"]), [
      { role: "dit", graph: I8, receives: "all" },
      { role: "skip", graph: skip, receives: "all", lender: { role: "dit", graph: I8 } },
    ]);
  });

  /**
   * A route receives every key or keys of the vocabulary, and a lender is a component its routing
   * judges too (admission opens it beside its borrower). Fault: route Wan's `_32` decoders to a
   * lender the routing does not list — the lender's graph would never be opened for the judgement.
   */
  it("routes only keys of the vocabulary, and lends only from routed components", () => {
    for (const [family, routing] of Object.entries(FAMILY_SESSION_ROUTINGS)) {
      for (const [role, route] of Object.entries(routing)) {
        if (route.receives !== "all") {
          assert(route.receives.length > 0, `${family} ${role}`);
          for (const key of route.receives) assert(Object.hasOwn(FULL, key), `${family} ${role}`);
        }
        if (route.lender !== undefined) {
          assert(Object.hasOwn(routing, route.lender), `${family} ${role} → ${route.lender}`);
        }
      }
    }
  });
});
