// The settings a caller gives a pipeline's Sessions (`SessionSettings`, the `session` option of
// Gemma 4, Anima and Irodori): the type covers every numerics option of the runtime's
// `SessionOptions`, every key reaches a Session through the one mapping and is checked by the one
// value gate; a key given as an option of its own beside `session`, a `session` that is not a plain
// object and a key of it that is not a setting are refused before anything is fetched; and the
// entry reads the caller's object once, into a copy every later step reads. No GPU, no asset.

import { assert, assertEquals, assertRejects, assertThrows } from "@std/assert";
import { describe, it } from "vite-plus/test";
import { sessionOptionApplicability } from "@karume/runtime";
import { planWeightResidency } from "../../runtime/src/runtime/weight-residency.ts";
import { mergeGraph } from "../../runtime/tests/helpers/merged-graph.ts";
import { Pipeline as AnimaPipeline } from "../anima.ts";
import { Pipeline as GemmaPipeline } from "../gemma.ts";
import { Pipeline as MobilePipeline } from "../gemma4-qat-mobile.ts";
import { Pipeline as IrodoriPipeline } from "../irodori.ts";
import { ModelInputError } from "../src/errors.ts";
import {
  assertNoFlatSessionSettings,
  composeSessionOptions,
  type SessionSettings,
  sessionSettingsOf,
  sessionSpecOptions,
  withSessionSettingsOf,
} from "../src/session/options.ts";

/**
 * Every setting at a value other than its reference value. The type is `Required<SessionSettings>`,
 * so a numerics option the runtime gains fails type checking here until it is listed.
 */
const EVERY_SETTING: Required<SessionSettings> = {
  numerics: { level: "reorder" },
  linearCompute: "a8",
  convCompute: "a8",
  attentionCompute: "a8",
  attentionScoreStorage: "none",
  fullStateStorage: "f16",
  packedStaticQuantize: true,
  integerGemv: true,
};

/** Reproduces an object from a caller outside the types (a JavaScript consumer). */
const withKey = (key: string, value: unknown): Record<string, unknown> => {
  const options: Record<string, unknown> = {};
  Object.defineProperty(options, key, { value, enumerable: true });
  return options;
};

describe("SessionSettings", () => {
  /**
   * Every named approximation the runtime judges on a graph is a setting (the type is derived from
   * the runtime's judged keys), and the settings add only the numeric requirement. Fault: drop
   * `fullStateStorage` from the mapping — the key set below loses it.
   */
  it("covers every key the runtime's applicability judges, plus numerics, and maps each one", () => {
    const graph = mergeGraph({
      format: "karume-ir",
      version: 2,
      requires: { ops: ["linear"] },
      symbols: [],
      inputs: [{ name: "x", dtype: "f32", shape: [1, 4] }],
      outputs: ["y"],
      initializers: { w: {}, b: {} },
      values: {
        w: { dtype: "f32", shape: [4, 4] },
        b: { dtype: "f32", shape: [4] },
        y: { dtype: "f32", shape: [1, 4] },
      },
      nodes: [{ op: "linear", ins: ["x", "w", "b"], outs: ["y"], attrs: {} }],
    });
    const judged = sessionOptionApplicability(graph, planWeightResidency(graph), EVERY_SETTING).map(
      ({ key }) => key,
    );
    const settings = [...judged, "numerics"].sort();
    assertEquals(Object.keys(EVERY_SETTING).sort(), settings);
    assertEquals(Object.keys(sessionSpecOptions(EVERY_SETTING)).sort(), settings);
  });

  /**
   * Fault: leave `fullStateStorage` out of the value gates — an explicit `null` passes as the
   * default.
   */
  it("checks the value of every key, so a null never reads as the default", () => {
    for (const key of Object.keys(EVERY_SETTING)) {
      const error = assertThrows(
        () => composeSessionOptions({}, withKey(key, null), "test"),
        ModelInputError,
      );
      assert(error.message.includes(key), error.message);
    }
  });
});

describe("assertNoFlatSessionSettings", () => {
  it("refuses each setting given as an option of its own, naming session.<key>", () => {
    for (const key of Object.keys(EVERY_SETTING)) {
      assertThrows(
        () => assertNoFlatSessionSettings(withKey(key, undefined), "test"),
        ModelInputError,
        `test: ${key} is not an option of its own (pass session.${key})`,
      );
    }
  });

  it("names every such key at once", () => {
    assertThrows(
      () => assertNoFlatSessionSettings({ linearCompute: "a8", numerics: {} }, "test"),
      ModelInputError,
      "test: numerics / linearCompute are not options of their own (pass session.numerics / session.linearCompute)",
    );
  });

  it("lets the nested option and the other options through", () => {
    assertNoFlatSessionSettings({}, "test");
    assertNoFlatSessionSettings({ session: EVERY_SETTING, quant: "i4", gpu: undefined }, "test");
  });
});

/** The names of the settings as the refusal of an unknown key lists them. */
const SETTING_NAMES =
  "numerics / linearCompute / convCompute / attentionCompute / attentionScoreStorage / fullStateStorage / packedStaticQuantize / integerGemv";

describe("sessionSettingsOf", () => {
  it("returns no setting for an absent session, and a fresh object equal to the settings given", () => {
    assertEquals(sessionSettingsOf({}, "test"), {});
    const copy = sessionSettingsOf({ session: EVERY_SETTING }, "test");
    assertEquals(copy, EVERY_SETTING);
    assert(copy !== EVERY_SETTING && copy.numerics !== EVERY_SETTING.numerics);
  });

  /**
   * Each setting, and each field of `numerics` and of its `ops`, is read once: a getter that
   * answers otherwise on a second read cannot reach a later step. Fault: copy `numerics` by
   * reference — the copy's level reads `"exact"` (the getter's second answer).
   */
  it("reads each setting, and numerics one level down, once", () => {
    const reads = { linearCompute: 0, level: 0, linear: 0 };
    const ops = {
      get linear() {
        reads.linear += 1;
        return reads.linear === 1 ? "reorder" : "exact";
      },
    };
    const numerics = {
      get level() {
        reads.level += 1;
        return reads.level === 1 ? "reorder" : "exact";
      },
      ops,
    };
    const session: SessionSettings = {
      get linearCompute() {
        reads.linearCompute += 1;
        return reads.linearCompute === 1 ? "a8" : "f16";
      },
      numerics,
    };
    const copy = sessionSettingsOf({ session }, "test");
    assertEquals(reads, { linearCompute: 1, level: 1, linear: 1 });
    assertEquals(copy, {
      linearCompute: "a8",
      numerics: { level: "reorder", ops: { linear: "reorder" } },
    });
    assertEquals(reads, { linearCompute: 1, level: 1, linear: 1 });
  });

  /**
   * A key the session inherits is not a setting: with `Object.prototype.linearCompute` set, the
   * copy holds only the session's own fields. The prototype is restored before anything is
   * asserted. Fault: hand `writeOptions` the session itself — its destructuring reads the inherited
   * key.
   */
  it("holds the session's own fields only, never a key its prototype chain gives", () => {
    Object.defineProperty(Object.prototype, "linearCompute", {
      value: "a8",
      configurable: true,
      writable: true,
    });
    let copies: readonly SessionSettings[];
    try {
      copies = [
        sessionSettingsOf({ session: {} }, "test"),
        sessionSettingsOf({ session: { convCompute: "a8" } }, "test"),
      ];
    } finally {
      Reflect.deleteProperty(Object.prototype, "linearCompute");
    }
    assertEquals(Object.hasOwn(Object.prototype, "linearCompute"), false);
    assertEquals(
      copies.map((copy) => Object.keys(copy)),
      [[], ["convCompute"]],
    );
  });

  it("keeps a numerics that is not an object as it is, for the value check to refuse", () => {
    for (const numerics of [null, "reorder", ["reorder"]]) {
      assertEquals(
        sessionSettingsOf(withKey("session", withKey("numerics", numerics)), "test"),
        withKey("numerics", numerics),
      );
    }
  });

  it("refuses a session that is not a plain object, naming what was given", () => {
    for (const [session, given] of [
      [null, "null"],
      ["a8", "a string"],
      [1, "a number"],
      [[{ linearCompute: "a8" }], "an array"],
      [new Map([["linearCompute", "a8"]]), "an object that is not a plain object"],
    ] as const) {
      assertThrows(
        () => sessionSettingsOf(withKey("session", session), "test"),
        ModelInputError,
        `test: session must be a plain object of settings (got ${given})`,
      );
    }
    // An object without a prototype is plain.
    const bare: SessionSettings = Object.create(null);
    assertEquals(sessionSettingsOf({ session: bare }, "test"), {});
  });

  it("refuses a key that is not a setting, naming each one", () => {
    assertThrows(
      () => sessionSettingsOf(withKey("session", { linearComptue: "a8" }), "test"),
      ModelInputError,
      `test: session.linearComptue is not a setting (the settings: ${SETTING_NAMES})`,
    );
    assertThrows(
      () =>
        sessionSettingsOf(
          withKey("session", { linearCompute: "a8", quant: "i4", [Symbol("tag")]: true }),
          "test",
        ),
      ModelInputError,
      `test: session.quant / session.Symbol(tag) are not settings (the settings: ${SETTING_NAMES})`,
    );
  });

  it("refuses a setting beside session first", () => {
    assertThrows(
      () => sessionSettingsOf({ ...withKey("linearCompute", "a8"), session: {} }, "test"),
      ModelInputError,
      "test: linearCompute is not an option of its own (pass session.linearCompute)",
    );
  });
});

describe("withSessionSettingsOf", () => {
  /**
   * The options handed on hold the other options as given and the copy of `session`, with
   * `options.session` read once. Fault: spread the options and then call `sessionSettingsOf` on
   * them — the getter runs twice and the copy is its second answer.
   */
  it("reads options.session once and puts its copy beside the other options", () => {
    let reads = 0;
    const signal = new AbortController().signal;
    const options = {
      signal,
      get session(): SessionSettings {
        reads += 1;
        return reads === 1 ? { linearCompute: "a8" } : {};
      },
    };
    const handed = withSessionSettingsOf(options, "test");
    assertEquals(reads, 1);
    assertEquals(handed, { signal, session: { linearCompute: "a8" } });
  });

  it("refuses what sessionSettingsOf refuses", () => {
    assertThrows(
      () => withSessionSettingsOf({ ...withKey("linearCompute", "a8"), session: {} }, "test"),
      ModelInputError,
      "test: linearCompute is not an option of its own (pass session.linearCompute)",
    );
    assertThrows(
      () => withSessionSettingsOf(withKey("session", null), "test"),
      ModelInputError,
      "test: session must be a plain object of settings (got null)",
    );
  });
});

/**
 * A fetch that counts the requests and refuses them, so the refusal is shown to come before any.
 */
const refusingFetch = (): { readonly fetch: typeof fetch; readonly requests: () => number } => {
  let requests = 0;
  return {
    fetch: () => {
      requests += 1;
      return Promise.reject(new Error("the refusal should have come first"));
    },
    requests: () => requests,
  };
};

const JUNK = new Uint8Array<ArrayBuffer>(new ArrayBuffer(8));

/**
 * One entry point that takes `session`, called with the options a caller outside the types gives
 * and the fetch its requests go to.
 */
type Entry = readonly [
  string,
  (options: Record<string, unknown>, fetch: typeof globalThis.fetch) => Promise<unknown>,
];

/** The fetching entry points of the three families with an explicit surface. */
const FETCHING_ENTRIES: readonly Entry[] = [
  [
    "gemma.Pipeline.fromPretrained",
    (options, fetch) => GemmaPipeline.fromPretrained("karume/gemma4", { ...options, fetch }),
  ],
  [
    "gemma4QatMobile.Pipeline.fromPretrained",
    (options, fetch) =>
      MobilePipeline.fromPretrained("karume/gemma4-qat-mobile", { ...options, fetch }),
  ],
  [
    "anima.Pipeline.fromPretrained",
    (options, fetch) => AnimaPipeline.fromPretrained("karume/anima", { ...options, fetch }),
  ],
  [
    "anima.Pipeline.fromSingleFile",
    (options, fetch) =>
      AnimaPipeline.fromSingleFile(new Blob([JUNK]), "karume/anima", { ...options, fetch }),
  ],
  [
    "irodori.Pipeline.fromPretrained",
    (options, fetch) => IrodoriPipeline.fromPretrained("karume/irodori", { ...options, fetch }),
  ],
];

/**
 * Their `fromAssets`, on assets nothing may read (`{}`: a refusal that came after the first read
 * of them would be a `TypeError` on the missing field, not the refusal).
 *
 * NOTE: the casts — the inputs are never read before the refusal, which is the point.
 */
const ASSET_ENTRIES: readonly Entry[] = [
  ["gemma.Pipeline.fromAssets", (options) => GemmaPipeline.fromAssets({} as never, options)],
  [
    "gemma4QatMobile.Pipeline.fromAssets",
    (options) => MobilePipeline.fromAssets({} as never, options),
  ],
  ["anima.Pipeline.fromAssets", (options) => AnimaPipeline.fromAssets({} as never, options)],
  ["irodori.Pipeline.fromAssets", (options) => IrodoriPipeline.fromAssets({} as never, options)],
];

/**
 * Every entry point that takes `session`, given a `session` that is not a plain object or a key
 * that is not a setting. Fault: drop the check from the shared function — the fetching loads go on
 * to the fetch, and `fromAssets` reads the assets.
 */
describe("every entry point that takes session refuses one that is not a plain object of settings, before any request", () => {
  const FETCH = refusingFetch();
  for (const [where, load] of [...FETCHING_ENTRIES, ...ASSET_ENTRIES]) {
    it(where, async () => {
      await assertRejects(
        () => load(withKey("session", null), FETCH.fetch),
        ModelInputError,
        `${where}: session must be a plain object of settings (got null)`,
      );
      await assertRejects(
        () => load({ session: { linearCompute: "a8", linearComptue: "f16" } }, FETCH.fetch),
        ModelInputError,
        `${where}: session.linearComptue is not a setting (the settings: ${SETTING_NAMES})`,
      );
      assertEquals(FETCH.requests(), 0);
    });
  }
});

/**
 * Each fetching entry point of the three families with an explicit surface, given `linearCompute`
 * beside `session` as a JavaScript caller would (their `fromAssets` are held to the same in their
 * own tests, with their asset fixtures). Fault: drop the check from one entry point — its load goes
 * on to the fetch and fails otherwise, or runs with the setting silently not applied.
 */
describe("the families' fetching entry points refuse a setting beside session, before any request", () => {
  const FETCH = refusingFetch();
  for (const [where, load] of FETCHING_ENTRIES) {
    it(where, async () => {
      await assertRejects(
        () => load(withKey("linearCompute", "a8"), FETCH.fetch),
        ModelInputError,
        `${where}: linearCompute is not an option of its own (pass session.linearCompute)`,
      );
      assertEquals(FETCH.requests(), 0);
    });
  }
});
