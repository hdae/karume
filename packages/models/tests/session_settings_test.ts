// The settings a caller gives a pipeline's Sessions (`SessionSettings`, the `session` option of
// Gemma 4, Anima and Irodori): the type covers every numerics option of the runtime's
// `SessionOptions`, every key reaches a Session through the one mapping and is checked by the one
// value gate, and a key given as an option of its own beside `session` (the form before the settings
// moved under it) is refused before anything is fetched. No GPU, no asset.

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
  sessionSpecOptions,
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

  /** Fault: leave `fullStateStorage` out of the value gates — an explicit `null` passes as the default. */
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
 * Each fetching entry point of the three families with an explicit surface, given `linearCompute`
 * beside `session` as a JavaScript caller of the old form would (their `fromAssets` are held to the
 * same in their own tests, with their asset fixtures). Fault: drop the check from one entry point —
 * its load goes on to the fetch and fails otherwise, or runs with the setting silently not applied.
 */
describe("the families' fetching entry points refuse a setting beside session, before any request", () => {
  const FETCH = refusingFetch();
  const ENTRIES: readonly (readonly [
    string,
    (flat: Record<string, unknown>) => Promise<unknown>,
  ])[] = [
    [
      "gemma.Pipeline.fromPretrained",
      (flat) => GemmaPipeline.fromPretrained("karume/gemma4", { ...flat, fetch: FETCH.fetch }),
    ],
    [
      "gemma4QatMobile.Pipeline.fromPretrained",
      (flat) =>
        MobilePipeline.fromPretrained("karume/gemma4-qat-mobile", { ...flat, fetch: FETCH.fetch }),
    ],
    [
      "anima.Pipeline.fromPretrained",
      (flat) => AnimaPipeline.fromPretrained("karume/anima", { ...flat, fetch: FETCH.fetch }),
    ],
    [
      "anima.Pipeline.fromSingleFile",
      (flat) =>
        AnimaPipeline.fromSingleFile(new Blob([JUNK]), "karume/anima", {
          ...flat,
          fetch: FETCH.fetch,
        }),
    ],
    [
      "irodori.Pipeline.fromPretrained",
      (flat) => IrodoriPipeline.fromPretrained("karume/irodori", { ...flat, fetch: FETCH.fetch }),
    ],
  ];
  for (const [where, load] of ENTRIES) {
    it(where, async () => {
      await assertRejects(
        () => load(withKey("linearCompute", "a8")),
        ModelInputError,
        `${where}: linearCompute is not an option of its own (pass session.linearCompute)`,
      );
      assertEquals(FETCH.requests(), 0);
    });
  }
});
