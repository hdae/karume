// The per-preset query's core (`sessionSettingChoicesOf`): for every value of every setting, the
// verdict of the preset's declaration with that one setting set — the same judgement admission
// throws from, its refusal's text without the subject — with the places per receiving Session, the
// settings a value needs beside it, and the device features it requires.
// No GPU, no asset: fixture graphs merged in memory.

import { assert, assertEquals, assertRejects } from "@std/assert";
import { describe, it } from "vite-plus/test";
import type { SessionSpec } from "@karume/hub";
import {
  type DeviceFacts,
  deviceReport,
  deviceSwitches,
  SESSION_OPTION_VALUES,
  sessionOptionsViolation,
} from "@karume/runtime";
import { sessionFusionKnobs } from "../../runtime/src/runtime/session-fusion-context.ts";
import { executionKnobDefaults } from "../../runtime/src/runtime/session-options-check.ts";
import { mergeGraph } from "../../runtime/tests/helpers/merged-graph.ts";
import type { DeclarationJson } from "../../runtime/tests/helpers/model-fixture.ts";
import * as anima from "../anima.ts";
import * as birefnet from "../birefnet.ts";
import * as depthAnything from "../depth-anything.ts";
import * as embeddinggemma from "../embeddinggemma.ts";
import * as gemma from "../gemma.ts";
import * as gemma4QatMobile from "../gemma4-qat-mobile.ts";
import * as irodori from "../irodori.ts";
import * as moss from "../moss.ts";
import * as sbv2 from "../sbv2.ts";
import * as siglip2 from "../siglip2.ts";
import * as umt5 from "../umt5.ts";
import * as wan from "../wan.ts";
import { ModelInputError } from "../src/errors.ts";
import {
  type ReceivingSession,
  resolveSessionOptions,
  routedSessionOptions,
  type SessionSettings,
  toSessionOptions,
} from "../src/session/options.ts";
import {
  type SessionSettingChoices,
  sessionSettingChoicesOf,
  settingCandidates,
} from "../src/session/setting-choices.ts";

/**
 * One linear `[M, 64] × [64, 64]` and one fused attention `[1, 4, M, 16]`, the weight as `codec`.
 */
const declaration = (shared: boolean): DeclarationJson => ({
  format: "karume-ir",
  version: 2,
  requires: { ops: ["linear", "attention"] },
  symbols: ["M"],
  inputs: [
    { name: "x", dtype: "f32", shape: ["M", 64] },
    { name: "q", dtype: "f32", shape: [1, 4, "M", 16] },
  ],
  outputs: ["y", "o"],
  initializers: { w: shared ? { shared: true } : {}, b: {} },
  values: {
    w: { dtype: "f32", shape: [64, 64] },
    b: { dtype: "f32", shape: [64] },
    y: { dtype: "f32", shape: ["M", 64] },
    o: { dtype: "f32", shape: [1, 4, "M", 16] },
  },
  nodes: [
    { op: "linear", ins: ["x", "w", "b"], outs: ["y"], attrs: {} },
    { op: "attention", ins: ["q", "q", "q"], outs: ["o"], attrs: { scale: 0.25 } },
  ],
});
const I8 = mergeGraph(declaration(false), { w: "int8-sym" });
const F32 = mergeGraph(declaration(false), { w: "f32" });
const BORROWER = mergeGraph(declaration(true));

/**
 * A load whose Sessions are an i8 model, a borrower of its weights, and a VAE taking conv alone.
 */
const RECEIVERS: readonly ReceivingSession[] = [
  { role: "model", graph: I8, receives: "all" },
  { role: "skip", graph: BORROWER, receives: "all", lender: { role: "model", graph: I8 } },
  { role: "vae", graph: F32, receives: ["convCompute"] },
];

/** One setting at one value, as a caller outside the types would give it. */
const settingOf = (key: string, value: unknown): SessionSettings => {
  const setting: SessionSettings = {};
  Object.defineProperty(setting, key, { value, enumerable: true });
  return setting;
};

/** What admission does with the declaration and one candidate: accepted, or its refusal's text. */
const admission = (
  receivers: readonly ReceivingSession[],
  declared: SessionSpec,
  explicit: SessionSettings,
): string | undefined => {
  try {
    resolveSessionOptions(receivers, declared, explicit, "subject");
    return undefined;
  } catch (error) {
    if (!(error instanceof Error)) throw error;
    assert(error.message.startsWith("subject: "), error.message);
    return error.message.slice("subject: ".length);
  }
};

/** The verdict of `key` = `value` in an answer. */
const verdictOf = (choices: SessionSettingChoices, key: string, value: string | boolean) => {
  const verdict = choices.settings
    .find((setting) => setting.key === key)
    ?.values.find((one) => one.value === value);
  assert(verdict !== undefined, `${key} ${String(value)}`);
  return verdict;
};

describe("sessionSettingChoicesOf", () => {
  const DECLARED: SessionSpec = {
    numerics: { level: "reorder" },
    linearCompute: "a8",
    attentionCompute: "f16",
  };
  const choices = sessionSettingChoicesOf(
    { model: "m", quant: "q" },
    { receivers: RECEIVERS, declared: DECLARED },
  );

  /**
   * The query and admission cannot disagree: they share the judgement. Fault: judge a value alone,
   * without the declaration — S in f16 beside the declared f16 attention is then accepted.
   */
  it("gives every value the verdict admission gives the declaration with that one setting set", () => {
    let judged = 0;
    for (const { key, values } of choices.settings) {
      for (const verdict of values) {
        const refusal = admission(RECEIVERS, DECLARED, {
          ...verdict.judgedWith,
          ...settingOf(key, verdict.value),
        });
        assertEquals(verdict.refusal, refusal, `${key} ${String(verdict.value)}`);
        assertEquals(verdict.accepted, refusal === undefined);
        judged += 1;
      }
    }
    assert(judged > 10);
    // Not vacuous: values are refused for other reasons than having no place — the graphs, and the
    // declaration's combination.
    assert(verdictOf(choices, "linearCompute", "f16").refusal?.includes(" cannot run on 'model'"));
    assert(
      verdictOf(choices, "attentionScoreStorage", "f16").refusal?.includes(
        "cannot be given together",
      ),
    );
  });

  it("lists every value of the runtime's vocabulary per setting, the reference value first, and no numerics", () => {
    assertEquals(
      choices.settings.map(({ key }) => key),
      [
        "linearCompute",
        "convCompute",
        "attentionCompute",
        "attentionScoreStorage",
        "fullStateStorage",
        "packedStaticQuantize",
        "integerGemv",
      ],
    );
    for (const [key, values] of Object.entries(SESSION_OPTION_VALUES)) {
      const listed = choices.settings.find((setting) => setting.key === key)?.values ?? [];
      assertEquals(
        listed.map(({ value }) => value),
        [...values],
        key,
      );
    }
    // The first value of each setting is what an omitted setting reads as, the runtime's
    // reference value: it selects no approximation, so it is accepted here with no places.
    const omitted: Readonly<Record<string, unknown>> = {
      ...executionKnobDefaults({}),
      ...sessionFusionKnobs({}, []),
    };
    for (const { key, values } of choices.settings) {
      assertEquals(values[0].value, omitted[key], key);
      assertEquals([values[0].accepted, values[0].places], [true, []], key);
    }
  });

  it("names the preset, its declaration with the declared level, and the receiving Sessions with the lender", () => {
    assertEquals([choices.model, choices.quant], ["m", "q"]);
    assertEquals(choices.declared, DECLARED);
    assertEquals(choices.sessions, [
      { role: "model", receives: "all" },
      { role: "skip", receives: "all", lender: "model" },
      { role: "vae", receives: ["convCompute"] },
    ]);
  });

  /**
   * Fault: count the places on every Session, whatever its route — the VAE's f32 linear appears
   * among linearCompute's.
   */
  it("gives the places per Session whose route takes the setting, a borrower with its lender's weights", () => {
    assertEquals(verdictOf(choices, "linearCompute", "a8").places, [
      { role: "model", count: 1 },
      { role: "skip", count: 1 },
    ]);
    assertEquals(verdictOf(choices, "convCompute", "a8").places, [
      { role: "model", count: 0 },
      { role: "skip", count: 0 },
      { role: "vae", count: 0 },
    ]);
  });

  /**
   * A value that needs another setting beside it is judged with it, and says so. Fault: judge the
   * online attention alone — it is refused by the combination rule instead of on the graphs (the
   * fixture's attention has no shape the online kernel takes).
   */
  it("judges a value with the settings it needs and names them", () => {
    const online = verdictOf(choices, "attentionScoreStorage", "none");
    assertEquals(online.judgedWith, { attentionCompute: "a8" });
    assertEquals(
      online.refusal,
      "attentionScoreStorage \"none\" has no effect: no op of 'model' / 'skip' takes it at any input shape",
    );
    assertEquals(verdictOf(choices, "integerGemv", true).judgedWith, {
      numerics: { ops: { linear: "reorder" } },
      linearCompute: "f32",
      packedStaticQuantize: true,
    });
    assertEquals(verdictOf(choices, "attentionScoreStorage", "f16").judgedWith, {});
  });

  /**
   * The features are those of the composition a load given the value runs: the declaration's f16
   * attention needs shader-f16 beside any value that keeps it. Fault: read the features off the
   * value alone — `linearCompute: "f32"` requires none.
   */
  it("names the device features a load given the value requires, from its composition", () => {
    assertEquals(verdictOf(choices, "linearCompute", "f16").requiresFeatures, ["shader-f16"]);
    assertEquals(verdictOf(choices, "attentionCompute", "f16").requiresFeatures, ["shader-f16"]);
    assertEquals(verdictOf(choices, "linearCompute", "f32").requiresFeatures, ["shader-f16"]);
    assertEquals(verdictOf(choices, "convCompute", "a8").requiresFeatures, ["shader-f16"]);
    // The value that replaces the declared f16 attention needs none.
    assertEquals(verdictOf(choices, "attentionCompute", "f32").requiresFeatures, []);
    assertEquals(verdictOf(choices, "attentionCompute", "a8").requiresFeatures, []);
    // A value refused before a composition exists (a broken combination) has none.
    assertEquals(verdictOf(choices, "attentionScoreStorage", "f16").accepted, false);
    assertEquals(verdictOf(choices, "attentionScoreStorage", "f16").requiresFeatures, []);
  });

  it("leaves out a setting no Session of the load receives", () => {
    const vaeOnly = sessionSettingChoicesOf(
      { model: "m", quant: "q" },
      { receivers: [{ role: "vae", graph: F32, receives: ["convCompute"] }], declared: {} },
    );
    assertEquals(
      vaeOnly.settings.map(({ key }) => key),
      ["convCompute"],
    );
  });

  /**
   * A family's own rule on a caller's settings refuses first, with its text, as the load throws it
   * before the judgement; the value keeps the places of its composition. Fault: ignore the rule —
   * the value is accepted.
   */
  it("refuses first what the family's own rule refuses, keeping the value's places", () => {
    const ruled = sessionSettingChoicesOf(
      { model: "m", quant: "q" },
      {
        receivers: RECEIVERS,
        declared: DECLARED,
        familyRefusal: (explicit) =>
          explicit.linearCompute === "a8" ? "the family refuses it" : undefined,
      },
    );
    const refused = verdictOf(ruled, "linearCompute", "a8");
    assertEquals([refused.accepted, refused.refusal], [false, "the family refuses it"]);
    assertEquals(refused.places, verdictOf(choices, "linearCompute", "a8").places);
    // A value it does not refuse keeps the judgement's verdict, refusal included.
    for (const [key, value] of [
      ["convCompute", "a8"],
      ["linearCompute", "f16"],
    ] as const) {
      assertEquals(verdictOf(ruled, key, value), verdictOf(choices, key, value));
    }
  });
});

describe("the device report", () => {
  const DECLARED: SessionSpec = {
    numerics: { level: "reorder" },
    linearCompute: "a8",
    attentionCompute: "f16",
  };
  /** No feature at all: no shader-f16, no subgroups, no WGSL dp4a; 32 KiB of workgroup storage. */
  const BARE: DeviceFacts = {
    features: [],
    wgslLanguageFeatures: [],
    subgroupLanesLinear: false,
    limits: { maxComputeWorkgroupStorageSize: 32768 },
  };
  const judgement = { receivers: RECEIVERS, declared: DECLARED };
  /** The runtime's warning for f16 attention running as f32 on {@link BARE}. */
  const ATTENTION_F16 = deviceSwitches({ attentionCompute: "f16" }, BARE).switches[0]?.message;
  const plain = sessionSettingChoicesOf({ model: "m", quant: "q" }, judgement);
  const reported = sessionSettingChoicesOf({ model: "m", quant: "q" }, judgement, BARE);

  /**
   * `requiresFeatures` and the report's switches come from the one derivation of the runtime
   * (`deviceSwitches`), so on a device without shader-f16 they agree on every value: the feature is
   * named exactly where a receiving Session switches. Fault: keep a table of f16 values in models
   * and let the runtime switch another value — the two answers part.
   */
  it("names shader-f16 in requiresFeatures exactly where a receiving Session switches without it", () => {
    for (const { key, values } of reported.settings) {
      for (const verdict of values) {
        const switches = (verdict.device ?? []).some((report) => report.switches.length > 0);
        assertEquals(
          verdict.requiresFeatures.includes("shader-f16"),
          switches,
          `${key}: ${JSON.stringify(verdict.value)}`,
        );
      }
    }
  });

  /** Fault: give every verdict a report whatever the call — the device-free answer gains a field. */
  it("is absent without a device, and adds nothing else to the answer with one", () => {
    for (const { values } of plain.settings) {
      for (const verdict of values) assertEquals(Object.hasOwn(verdict, "device"), false);
    }
    assertEquals(
      {
        ...reported,
        settings: reported.settings.map(({ key, values }) => ({
          key,
          values: values.map(({ device: _report, ...verdict }) => verdict),
        })),
      },
      plain,
    );
    assertEquals(JSON.parse(JSON.stringify(reported)), reported);
  });

  /**
   * Each receiving Session's report is the runtime's on the settings its route hands it of the
   * value's composition. Faults: report the composition on every Session whatever its route — the
   * VAE, which receives only `convCompute`, switches the declared f16 attention; report the value
   * alone — the declared f16 attention is missing from `linearCompute`'s switches.
   */
  it("says per receiving Session what switches and to what, from the value's composition and the Session's route", () => {
    const f16 = verdictOf(reported, "attentionCompute", "f16").device;
    assertEquals(
      f16?.map(({ role, switches }) => ({ role, switches })),
      [
        {
          role: "model",
          switches: [
            { key: "attentionCompute", value: "f16", runs: "f32", message: ATTENTION_F16 },
          ],
        },
        {
          role: "skip",
          switches: [
            { key: "attentionCompute", value: "f16", runs: "f32", message: ATTENTION_F16 },
          ],
        },
        { role: "vae", switches: [] },
      ],
    );
    // A value that keeps the declared f16 attention switches it too.
    assertEquals(verdictOf(reported, "linearCompute", "f32").device?.[0]?.switches, [
      { key: "attentionCompute", value: "f16", runs: "f32", message: ATTENTION_F16 },
    ]);
    for (const value of ["f32", "a8"] as const) {
      const report = verdictOf(reported, "attentionCompute", value).device;
      assert(report !== undefined);
      for (const session of report) {
        const given = routedSessionOptions(
          { ...toSessionOptions(DECLARED), attentionCompute: value },
          RECEIVERS.find(({ role }) => role === session.role)?.receives ?? [],
        );
        const graph = RECEIVERS.find(({ role }) => role === session.role)?.graph;
        assert(graph !== undefined);
        const runtime = deviceReport(graph, given, BARE);
        assertEquals(
          [session.onlineAttention, session.features, session.attentionCanary],
          [runtime.onlineAttention, runtime.features, runtime.attentionCanary],
          `${session.role} attentionCompute ${value}`,
        );
      }
    }
  });

  it("names the int8 dot product the a8 kernels use where the device has it, on the Sessions given a8", () => {
    const conv = verdictOf(reported, "convCompute", "a8").device;
    assertEquals(
      conv?.map(({ role, features }) => ({ role, features })),
      [
        {
          role: "model",
          features: [{ feature: "packed_4x8_integer_dot_product", present: false }],
        },
        { role: "skip", features: [{ feature: "packed_4x8_integer_dot_product", present: false }] },
        { role: "vae", features: [{ feature: "packed_4x8_integer_dot_product", present: false }] },
      ],
    );
    // With the built-in listed, it is present, and the a8 attention's canary decides on it.
    const dp4a = sessionSettingChoicesOf({ model: "m", quant: "q" }, judgement, {
      ...BARE,
      wgslLanguageFeatures: ["packed_4x8_integer_dot_product"],
    });
    const a8 = verdictOf(dp4a, "attentionCompute", "a8").device?.[0];
    assertEquals(a8?.features, [{ feature: "packed_4x8_integer_dot_product", present: true }]);
    assertEquals(a8?.attentionCanary, true);
  });

  it("has no Session to report on for a value refused before a composition exists", () => {
    const broken = verdictOf(reported, "attentionScoreStorage", "f16");
    assertEquals([broken.accepted, broken.device], [false, []]);
  });
});

describe("the candidates and the runtime's rules", () => {
  /**
   * The settings a value is judged with are what the runtime's combination rules require: with
   * them the value passes the rules, without them (where there are any) it does not. Fault: drop
   * `linearCompute: "f32"`'s companion of the packed activations' — still passes; drop the level —
   * refused.
   */
  it("judges each value with exactly what the combination rules require beside it", () => {
    for (const { key, candidates } of settingCandidates()) {
      for (const candidate of candidates) {
        const cell = `${key} ${String(candidate.value)}`;
        assertEquals(
          sessionOptionsViolation({ ...candidate.with, ...candidate.setting }),
          undefined,
          cell,
        );
        if (Object.keys(candidate.with).length > 0) {
          assert(sessionOptionsViolation(candidate.setting) !== undefined, cell);
        }
      }
    }
  });

  /**
   * Each companion is needed: the value is refused with any other value of the companion's key in
   * its place, and refused without it — except a companion at its key's reference value
   * (`linearCompute: "f32"` beside the packed activations), which an omitted key reads as anyway:
   * it is there for a declaration that sets another value, and with any other value the packed
   * activations are refused. Fault: give the packed activations `convCompute: "f32"` beside them
   * too — `"a8"` in its place still passes the rules.
   */
  it("judges each value with no companion it could do without", () => {
    const omitted: Readonly<Record<string, unknown>> = {
      ...executionKnobDefaults({}),
      ...sessionFusionKnobs({}, []),
    };
    const vocabulary: Readonly<Record<string, readonly string[]>> = SESSION_OPTION_VALUES;
    /** The other values a companion's key takes (`numerics`: its op levels at `exact`). */
    const others = (key: string, value: unknown): readonly unknown[] => {
      if (typeof value === "boolean") return [!value];
      if (Object.hasOwn(vocabulary, key)) return vocabulary[key].filter((other) => other !== value);
      assertEquals(key, "numerics");
      const ops: unknown = Reflect.get(Object(value), "ops");
      return [{ ops: Object.fromEntries(Object.keys(Object(ops)).map((kind) => [kind, "exact"])) }];
    };
    let companions = 0;
    for (const { key, candidates } of settingCandidates()) {
      for (const candidate of candidates) {
        for (const [companion, value] of Object.entries(candidate.with)) {
          companions += 1;
          const cell = `${key} ${String(candidate.value)} beside ${companion}`;
          const without = Object.fromEntries(
            Object.entries(candidate.with).filter(([name]) => name !== companion),
          );
          const dropped = sessionOptionsViolation({ ...without, ...candidate.setting });
          if (omitted[companion] === value) {
            assertEquals(dropped, undefined, `${cell}: dropping the reference value`);
          } else {
            assert(dropped !== undefined, `${cell}: passes without it`);
          }
          for (const other of others(companion, value)) {
            assert(
              sessionOptionsViolation({
                ...without,
                ...settingOf(companion, other),
                ...candidate.setting,
              }) !== undefined,
              `${cell}: passes with ${JSON.stringify(other)}`,
            );
          }
        }
      }
    }
    // attentionScoreStorage "none": 1; packedStaticQuantize true: 2; integerGemv true: 3.
    assertEquals(companions, 6);
  });
});

/**
 * The query of each of the twelve classes, called with options a caller outside the types gives.
 */
const QUERIES: readonly (readonly [
  string,
  (options: Record<string, unknown>) => Promise<unknown>,
])[] = [
  ["gemma.Pipeline", (options) => gemma.Pipeline.sessionSettingChoices("karume/x", options)],
  [
    "gemma4QatMobile.Pipeline",
    (options) => gemma4QatMobile.Pipeline.sessionSettingChoices("karume/x", options),
  ],
  ["anima.Pipeline", (options) => anima.Pipeline.sessionSettingChoices("karume/x", options)],
  ["irodori.Pipeline", (options) => irodori.Pipeline.sessionSettingChoices("karume/x", options)],
  ["moss.Pipeline", (options) => moss.Pipeline.sessionSettingChoices("karume/x", options)],
  ["wan.Ti2vPipeline", (options) => wan.Ti2vPipeline.sessionSettingChoices("karume/x", options)],
  [
    "embeddinggemma.Pipeline",
    (options) => embeddinggemma.Pipeline.sessionSettingChoices("karume/x", options),
  ],
  ["birefnet.Pipeline", (options) => birefnet.Pipeline.sessionSettingChoices("karume/x", options)],
  [
    "depthAnything.Pipeline",
    (options) => depthAnything.Pipeline.sessionSettingChoices("karume/x", options),
  ],
  ["siglip2.Pipeline", (options) => siglip2.Pipeline.sessionSettingChoices("karume/x", options)],
  ["sbv2.Pipeline", (options) => sbv2.Pipeline.sessionSettingChoices("karume/x", options)],
  ["umt5.Encoder", (options) => umt5.Encoder.sessionSettingChoices("karume/x", options)],
];

/**
 * The query judges the declaration with one setting at a time, so a caller's settings are not an
 * input: every class refuses `session` and each setting given as an option of its own, before any
 * request. Fault: drop the check from the shared body — the query goes on to the fetch.
 */
describe("every class's query refuses a caller's settings, before any request", () => {
  const REASON =
    "(it judges the preset's declaration with one setting at a time; a caller's settings are not an input)";
  for (const [owner, query] of QUERIES) {
    it(owner, async () => {
      let requests = 0;
      const fetch = () => {
        requests += 1;
        return Promise.reject(new Error("the refusal should have come first"));
      };
      const where = `${owner}.sessionSettingChoices`;
      await assertRejects(
        () => query({ session: {}, fetch }),
        ModelInputError,
        `${where}: session is not an option of the query ${REASON}`,
      );
      for (const key of settingCandidates().map(({ key: name }) => name)) {
        await assertRejects(
          () => query({ ...settingOf(key, undefined), fetch }),
          ModelInputError,
          `${where}: ${key} is not an option of the query ${REASON}`,
        );
      }
      await assertRejects(
        () => query({ numerics: { level: "reorder" }, session: { linearCompute: "a8" }, fetch }),
        ModelInputError,
        `${where}: session / numerics are not options of the query ${REASON}`,
      );
      assertEquals(requests, 0);
    });
  }
  it("covers the twelve classes", () => assertEquals(QUERIES.length, 12));
});

/**
 * Writes into every object and array reachable from `value`: each field replaced, one key added.
 */
const mutateEverything = (value: unknown): void => {
  if (typeof value !== "object" || value === null) return;
  for (const key of Object.keys(value)) {
    const field: unknown = Reflect.get(value, key);
    mutateEverything(field);
    if (typeof field !== "object" || field === null) Reflect.set(value, key, "mutated");
  }
  if (Array.isArray(value)) value.push("mutated");
  else Reflect.set(value, "mutated", true);
};

describe("an answer shares nothing mutable", () => {
  /**
   * An answer is read from the receivers' routes, the candidates' companions and the declaration;
   * editing one answer reaches none of them. Fault: return the answer without the deep copy — the
   * VAE's route, the declared level and the packed activations' companions change under the next
   * query.
   */
  it("leaves a later answer, the routes and the declaration as they were when one answer is edited", () => {
    const routes = JSON.stringify(RECEIVERS.map(({ receives }) => receives));
    const declared: SessionSpec = { numerics: { level: "reorder" }, linearCompute: "a8" };
    const ask = () =>
      sessionSettingChoicesOf({ model: "m", quant: "q" }, { receivers: RECEIVERS, declared });
    const first = ask();
    const pristine: unknown = JSON.parse(JSON.stringify(first));
    mutateEverything(first);
    assert(JSON.stringify(first) !== JSON.stringify(pristine), "the edit changed nothing");
    assertEquals(ask(), pristine);
    assertEquals(JSON.stringify(RECEIVERS.map(({ receives }) => receives)), routes);
    assertEquals(declared, { numerics: { level: "reorder" }, linearCompute: "a8" });
  });
});

/**
 * The device to report on is plain data a caller can build by hand or carry as JSON, so the query
 * checks its shape at its boundary: every class refuses a malformed `device` with ModelInputError,
 * before any request. Fault: drop the check — the query goes on to the fetch (and a malformed value
 * would surface as a TypeError inside the report, or a report on a limit that is not a number).
 */
describe("every class's query refuses a malformed device, before any request", () => {
  const facts = {
    features: [],
    wgslLanguageFeatures: [],
    subgroupLanesLinear: false,
    limits: { maxComputeWorkgroupStorageSize: 32768 },
  };
  const MALFORMED: readonly (readonly [string, unknown, string])[] = [
    ["null", null, "device must be an object"],
    ["an array", [], "device must be an object"],
    [
      "features as a Set",
      { ...facts, features: new Set(["shader-f16"]) },
      "device.features must be an array of strings",
    ],
    [
      "a feature that is not a string",
      { ...facts, wgslLanguageFeatures: [1] },
      "device.wgslLanguageFeatures must be an array of strings",
    ],
    [
      "subgroupLanesLinear missing",
      { ...facts, subgroupLanesLinear: undefined },
      "device.subgroupLanesLinear must be a boolean",
    ],
    ["limits missing", { ...facts, limits: undefined }, "device.limits must be an object"],
    ...[Number.NaN, Number.POSITIVE_INFINITY, 0, -1, 1.5, "32768"].map(
      (storage) =>
        [
          `limit ${String(storage)}`,
          { ...facts, limits: { maxComputeWorkgroupStorageSize: storage } },
          "device.limits.maxComputeWorkgroupStorageSize must be a positive integer",
        ] as const,
    ),
  ];
  for (const [owner, query] of QUERIES) {
    it(owner, async () => {
      let requests = 0;
      const fetch = () => {
        requests += 1;
        return Promise.reject(new Error("the refusal should have come first"));
      };
      const where = `${owner}.sessionSettingChoices`;
      for (const [name, device, message] of MALFORMED) {
        // A malformed value, as a JavaScript caller or a JSON file would pass it.
        const error = await assertRejects(
          () => query({ device, fetch }),
          ModelInputError,
          `${where}: ${message} (`,
        );
        assert(error.message.startsWith(where), `${name}: ${error.message}`);
      }
      assertEquals(requests, 0);
    });
  }
});
