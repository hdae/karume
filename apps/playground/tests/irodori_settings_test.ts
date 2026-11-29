import { parseManifest } from "@karume/hub";
import type { SessionSettingChoice, SessionSettingChoices } from "@karume/models";
import { describe, expect, it } from "vite-plus/test";

import { pageAt } from "../src/models/registry.ts";
import {
  buildRequest,
  changedKeyFields,
  DEFAULT_MOUNT,
  emptyCaptionText,
  FormError,
  initialForm,
  type IrodoriForm,
  type LinearChoice,
  type LinearControl,
  linearControl,
  MODEL_CHOICES,
  readIrodoriConfig,
  readPresetFacts,
  referenceLimits,
  resolveLinearCompute,
  samePipelineKey,
  samplerText,
} from "../src/models/irodori/settings.ts";

const PIPELINE_CONFIG = {
  maxTextLen: 256,
  maxCaptionLen: 512,
  speakerRows: 751,
  ditSymMax: 750,
  frameRate: 25,
  sampleRate: 48000,
  hopLength: 1920,
  codecHaloFrames: 8,
  latentDim: 32,
  speakerPatchSize: 4,
  steps: 40,
  minSeconds: 0.5,
  maxSeconds: 30,
};

const manifestWith = (pipelineConfig: Record<string, unknown>) =>
  parseManifest(
    JSON.stringify({
      format: "karume/6",
      generator: "test",
      defaultModel: "v4.1-small",
      models: {
        "v4.1-small": {
          pipeline: "irodori/1",
          weights: {
            dit: {
              i8: {
                container: {
                  descriptor: {
                    graph: { length: 8, sha256: "d".repeat(64) },
                    model: { length: 8, sha256: "e".repeat(64) },
                  },
                  parts: [
                    { path: "dit-00001-of-00002.krm", size: 40, sha256: "a".repeat(64) },
                    { path: "dit-00002-of-00002.krm", size: 8, sha256: "b".repeat(64) },
                  ],
                },
              },
            },
          },
          assets: {},
          quants: { i8: { weights: { dit: "i8" }, session: {} } },
          defaultQuant: "i8",
          pipelineConfig,
        },
      },
    }),
  );

/** The MeanFlow declaration (ADR 0150): its own step count, the flow key, none of the CFG keys. */
const MEANFLOW_CONFIG = { ...PIPELINE_CONFIG, flowParameterization: "meanflow", steps: 4 };

const form = (patch: Partial<IrodoriForm> = {}): IrodoriForm => ({ ...initialForm(), ...patch });

describe("MODEL_CHOICES", () => {
  it("offers exactly the mounts the page registry lists for the Irodori page", () => {
    const mounts = pageAt("/irodori")?.mounts ?? [];
    expect(MODEL_CHOICES.map(({ value }) => value).sort()).toEqual([...mounts].sort());
  });

  it("offers the MeanFlow model next to the two rectified-flow ones, v4.1 staying the default", () => {
    expect(MODEL_CHOICES.map(({ value }) => value)).toContain("irodori-v4.1-mf");
    expect(DEFAULT_MOUNT).toBe("irodori-v4.1");
  });

  it("offers v4-large as a fourth model, v4.1 staying the default", () => {
    expect(MODEL_CHOICES.map(({ value }) => value)).toContain("irodori-v4-large");
    expect(DEFAULT_MOUNT).toBe("irodori-v4.1");
  });
});

const reference = { data: new Float32Array(20_000), sampleRate: 48000 };

describe("initialForm", () => {
  it("starts on v4.1-small with a caption, seed 0 and stage events on", () => {
    const initial = initialForm();
    expect(initial.mount).toBe("irodori-v4.1");
    expect(initial.voice).toBe("caption");
    expect(initial.caption).not.toBe("");
    expect(initial.text).not.toBe("");
    expect(initial.seed).toBe("0");
    expect(initial.stageEvents).toBe(true);
  });

  it("starts with the rare-token split box checked (the request leaves it to the model)", () => {
    expect(initialForm().splitRareTokens).toBe(true);
  });
});

describe("buildRequest", () => {
  it("sends the caption in caption mode and no speaker", () => {
    const request = buildRequest(form({ caption: "voice", text: "text" }), reference);
    expect(request).toEqual({ text: "text", caption: "voice", seed: 0 });
  });

  it("sends no caption for an empty one (no voice design)", () => {
    const request = buildRequest(form({ caption: "  " }), undefined);
    expect(request.caption).toBeUndefined();
    expect(request.speaker).toBeUndefined();
  });

  it("sends only the reference in reference mode, even with a caption typed", () => {
    const request = buildRequest(form({ voice: "reference", caption: "voice" }), reference);
    expect(request.caption).toBeUndefined();
    expect(request.speaker).toEqual({ audio: reference });
  });

  it("refuses reference mode without a reference", () => {
    expect(() => buildRequest(form({ voice: "reference" }), undefined)).toThrow(FormError);
  });

  it("refuses a blank text", () => {
    expect(() => buildRequest(form({ text: " \n" }), undefined)).toThrow("Enter the text");
  });

  it("sends the text as typed (the pipeline normalizes it)", () => {
    expect(buildRequest(form({ text: " a b " }), undefined).text).toBe(" a b ");
  });

  it("parses the seed, the duration and the codec tile", () => {
    const request = buildRequest(
      form({ seed: "42", durationSeconds: "3.5", codecTileFrames: "64" }),
      undefined,
    );
    expect(request).toMatchObject({ seed: 42, durationSeconds: 3.5, codecTileFrames: 64 });
  });

  it("leaves duration and codec tile out when empty", () => {
    const request = buildRequest(form({ durationSeconds: " ", codecTileFrames: "" }), undefined);
    expect("durationSeconds" in request).toBe(false);
    expect("codecTileFrames" in request).toBe(false);
  });

  it.each([
    ["seed", { seed: "" }],
    ["seed", { seed: "1.5" }],
    ["seed", { seed: "x" }],
    ["duration", { durationSeconds: "abc" }],
    ["codec tile", { codecTileFrames: "10.5" }],
  ] as const)("refuses a malformed %s", (_, patch) => {
    expect(() => buildRequest(form(patch), undefined)).toThrow(FormError);
  });

  it("leaves splitRareTokens out while the box is checked (the model's default)", () => {
    const request = buildRequest(form({ splitRareTokens: true }), undefined);
    expect("splitRareTokens" in request).toBe(false);
  });

  it("sends splitRareTokens false when the box is unchecked, and never true", () => {
    expect(buildRequest(form({ splitRareTokens: false }), undefined).splitRareTokens).toBe(false);
    for (const splitRareTokens of [true, false]) {
      expect(buildRequest(form({ splitRareTokens }), undefined).splitRareTokens).not.toBe(true);
    }
  });

  it("leaves splitRareTokens out on an asset without the split table, whatever the box says", () => {
    for (const splitRareTokens of [true, false]) {
      const request = buildRequest(form({ splitRareTokens }), undefined, false);
      expect("splitRareTokens" in request).toBe(false);
    }
  });

  it("follows the box on an asset with the split table, as while the asset is not known", () => {
    for (const splitTable of [true, undefined]) {
      expect(buildRequest(form({ splitRareTokens: false }), undefined, splitTable)).toMatchObject({
        splitRareTokens: false,
      });
      expect(
        "splitRareTokens" in buildRequest(form({ splitRareTokens: true }), undefined, splitTable),
      ).toBe(false);
    }
  });

  it("leaves the range checks to the pipeline (a negative seed passes the form)", () => {
    expect(buildRequest(form({ seed: "-1" }), undefined).seed).toBe(-1);
  });
});

describe("readIrodoriConfig", () => {
  it("reads the numbers the page needs from pipelineConfig", () => {
    const config = readIrodoriConfig(manifestWith(PIPELINE_CONFIG));
    expect(config).toEqual({
      sampleRate: 48000,
      maxTextLen: 256,
      maxCaptionLen: 512,
      hopLength: 1920,
      speakerPatchSize: 4,
      speakerRows: 751,
      codecHaloFrames: 8,
      minSeconds: 0.5,
      maxSeconds: 30,
      steps: 40,
      flow: "rf_velocity",
    });
  });

  it("reads the MeanFlow declaration's flow and step count from the manifest", () => {
    const config = readIrodoriConfig(manifestWith(MEANFLOW_CONFIG));
    expect(config.flow).toBe("meanflow");
    expect(config.steps).toBe(4);
  });

  it("takes an explicit rf_velocity as the rectified flow", () => {
    const config = readIrodoriConfig(
      manifestWith({ ...PIPELINE_CONFIG, flowParameterization: "rf_velocity" }),
    );
    expect(config.flow).toBe("rf_velocity");
  });

  it.each([["x0"], [1], [null]])("fails loudly on the flow parameterization %j", (value) => {
    expect(() =>
      readIrodoriConfig(manifestWith({ ...PIPELINE_CONFIG, flowParameterization: value })),
    ).toThrow("pipelineConfig.flowParameterization");
  });

  it("fails loudly on a missing field", () => {
    const { sampleRate: _, ...rest } = PIPELINE_CONFIG;
    expect(() => readIrodoriConfig(manifestWith(rest))).toThrow("pipelineConfig.sampleRate");
  });

  it("fails loudly on an unknown model", () => {
    expect(() => readIrodoriConfig(manifestWith(PIPELINE_CONFIG), "v9")).toThrow("no model 'v9'");
  });
});

describe("samplerText", () => {
  it("names guidance for the rectified flow and its absence for MeanFlow", () => {
    expect(samplerText("rf_velocity")).toContain("with classifier-free guidance");
    expect(samplerText("meanflow")).toContain("no classifier-free guidance");
  });
});

describe("emptyCaptionText", () => {
  it("says the caption's guidance goes off only on the rectified flow", () => {
    expect(emptyCaptionText("rf_velocity")).toContain("guidance is off");
    expect(emptyCaptionText("meanflow")).toContain("runs no guidance");
  });

  it("claims nothing about guidance before the manifest is known", () => {
    expect(emptyCaptionText(undefined)).not.toContain("guidance");
  });
});

describe("readPresetFacts", () => {
  it("names each quant's declared linearCompute and its dit weights label", () => {
    expect(readPresetFacts(manifestWith(PIPELINE_CONFIG))).toEqual({
      i8: { declaredLinearCompute: undefined, ditWeights: "i8" },
    });
  });

  it("fails loudly on an unknown model", () => {
    expect(() => readPresetFacts(manifestWith(PIPELINE_CONFIG), "v9")).toThrow("no model 'v9'");
  });
});

describe("resolveLinearCompute", () => {
  it("takes the page's override over the preset's declaration", () => {
    expect(resolveLinearCompute("f32", "a8")).toBe("f32");
    expect(resolveLinearCompute("a8", undefined)).toBe("a8");
  });

  it("takes the preset's declaration, and f32 when it declares nothing", () => {
    expect(resolveLinearCompute("preset", "a8")).toBe("a8");
    expect(resolveLinearCompute("preset", undefined)).toBe("f32");
  });
});

// Answers shaped like those of `Pipeline.sessionSettingChoices` on the karume-irodori-v4-small
// mirror: a8 refused on the float presets, f16 refused on the int8 ones.
const A8_REFUSAL =
  "linearCompute \"a8\" has no effect: no op of 'dit' / 'dit_context' takes it at any input shape";
const F16_REFUSAL =
  "linearCompute \"f16\" cannot run on 'dit': linear [1,512] × [1280,512]: linearCompute 'f16' cannot be combined with i8-resident weights (w8a16 is not implemented). Set linearCompute to 'a8', or store this weight as f32 / f16 / bf16";
const DIT_PLACES = [
  { role: "dit", count: 245 },
  { role: "dit_context", count: 72 },
];
const NO_PLACES = [
  { role: "dit", count: 0 },
  { role: "dit_context", count: 0 },
];
const CONV_COMPUTE: SessionSettingChoice = {
  key: "convCompute",
  values: [
    { value: "f32", accepted: true, places: [], judgedWith: {}, requiresFeatures: [] },
    {
      value: "a8",
      accepted: false,
      refusal: 'convCompute "a8" has no effect',
      places: NO_PLACES,
      judgedWith: {},
      requiresFeatures: [],
    },
  ],
};

const answerOf = (
  quant: string,
  linear: SessionSettingChoice | undefined,
  declared: SessionSettingChoices["declared"] = {},
): SessionSettingChoices => ({
  model: "v4-small",
  quant,
  declared,
  sessions: [
    { role: "dit", receives: "all" },
    { role: "dit_context", receives: "all" },
  ],
  settings: linear === undefined ? [CONV_COMPUTE] : [linear, CONV_COMPUTE],
});

const FLOAT_PRESET = answerOf("f16", {
  key: "linearCompute",
  values: [
    { value: "f32", accepted: true, places: [], judgedWith: {}, requiresFeatures: [] },
    {
      value: "a8",
      accepted: false,
      refusal: A8_REFUSAL,
      places: NO_PLACES,
      judgedWith: {},
      requiresFeatures: [],
    },
    {
      value: "f16",
      accepted: true,
      places: DIT_PLACES,
      judgedWith: {},
      requiresFeatures: ["shader-f16"],
    },
  ],
});

const INT8_LINEAR: SessionSettingChoice = {
  key: "linearCompute",
  values: [
    { value: "f32", accepted: true, places: [], judgedWith: {}, requiresFeatures: [] },
    { value: "a8", accepted: true, places: DIT_PLACES, judgedWith: {}, requiresFeatures: [] },
    {
      value: "f16",
      accepted: false,
      refusal: F16_REFUSAL,
      places: NO_PLACES,
      judgedWith: {},
      requiresFeatures: ["shader-f16"],
    },
  ],
};

const INT8_PRESET = answerOf("i8-a8", INT8_LINEAR, { linearCompute: "a8" });

const disabledValues = (control: LinearControl): readonly LinearChoice[] =>
  control.choices.filter(({ disabled }) => disabled === true).map(({ value }) => value);

describe("linearControl", () => {
  describe("with the answer of a float preset", () => {
    const ready = { kind: "ready", choices: FLOAT_PRESET } as const;

    it("disables a8 and shows the library's refusal as the reason", () => {
      const control = linearControl(ready, "preset");
      expect(disabledValues(control)).toEqual(["a8"]);
      expect(control.refusals).toEqual([A8_REFUSAL]);
    });

    it("returns a chosen a8 to the preset's declaration", () => {
      expect(linearControl(ready, "a8").choice).toBe("preset");
    });

    it("keeps a chosen f32, which it accepts, and lets it run", () => {
      const control = linearControl(ready, "f32");
      expect(control.choice).toBe("f32");
      expect(control.problem).toBeUndefined();
    });
  });

  describe("with the answer of an int8 preset", () => {
    const ready = { kind: "ready", choices: INT8_PRESET } as const;

    it("offers every choice, and no reason (f16, which it refuses, is not a choice)", () => {
      const control = linearControl(ready, "preset");
      expect(disabledValues(control)).toEqual([]);
      expect(control.refusals).toEqual([]);
      expect(control.choices.map(({ value }) => value)).toEqual(["preset", "f32", "a8"]);
    });

    it("keeps a chosen a8 and lets it run", () => {
      const control = linearControl(ready, "a8");
      expect(control.choice).toBe("a8");
      expect(control.problem).toBeUndefined();
    });

    it("reads the linearCompute setting wherever the answer lists it", () => {
      const reordered = { ...INT8_PRESET, settings: [CONV_COMPUTE, INT8_LINEAR] };
      expect(disabledValues(linearControl({ kind: "ready", choices: reordered }, "a8"))).toEqual(
        [],
      );
    });
  });

  describe("on a preset switch", () => {
    it("returns a8 chosen on an int8 preset to the declaration once the float preset answers", () => {
      const chosen = linearControl({ kind: "ready", choices: INT8_PRESET }, "a8").choice;
      expect(chosen).toBe("a8");
      expect(linearControl({ kind: "pending" }, chosen).choice).toBe("a8");
      expect(linearControl({ kind: "ready", choices: FLOAT_PRESET }, chosen).choice).toBe("preset");
    });
  });

  describe("while the answer is pending", () => {
    it("disables every explicit value and keeps the declaration selectable", () => {
      expect(disabledValues(linearControl({ kind: "pending" }, "preset"))).toEqual(["f32", "a8"]);
    });

    it("keeps an explicit choice but says it cannot run yet", () => {
      const control = linearControl({ kind: "pending" }, "a8");
      expect(control.choice).toBe("a8");
      expect(control.problem).toContain("Asking the preset");
    });

    it("lets the preset's declaration run", () => {
      expect(linearControl({ kind: "pending" }, "preset").problem).toBeUndefined();
    });
  });

  describe("before the query is asked (no selection known)", () => {
    it("disables every explicit value and keeps the declaration selectable", () => {
      expect(disabledValues(linearControl({ kind: "unasked" }, "preset"))).toEqual(["f32", "a8"]);
    });

    it("keeps an explicit choice but says it cannot be checked yet, not that it is being asked", () => {
      const control = linearControl({ kind: "unasked" }, "f32");
      expect(control.choice).toBe("f32");
      expect(control.problem).toContain("until the preset is known");
      expect(control.problem).not.toContain("Asking");
    });

    it("lets the preset's declaration run", () => {
      expect(linearControl({ kind: "unasked" }, "preset").problem).toBeUndefined();
    });
  });

  describe("with an accepted value that needs a device feature", () => {
    const needsF16 = answerOf("i8-a8", {
      ...INT8_LINEAR,
      values: INT8_LINEAR.values.map((verdict) =>
        verdict.value === "a8" ? { ...verdict, requiresFeatures: ["shader-f16"] } : verdict,
      ),
    });
    const ready = { kind: "ready", choices: needsF16 } as const;

    it("disables it and names the feature the page's device does not have", () => {
      const control = linearControl(ready, "preset");
      expect(disabledValues(control)).toEqual(["a8"]);
      expect(control.refusals).toHaveLength(1);
      expect(control.refusals[0]).toContain("shader-f16");
    });

    it("returns it, when chosen, to the preset's declaration", () => {
      expect(linearControl(ready, "a8").choice).toBe("preset");
    });

    it("keeps the library's refusal of a refused value over the feature it would need", () => {
      const refusedToo = answerOf("f16", {
        key: "linearCompute",
        values: [
          { value: "f32", accepted: true, places: [], judgedWith: {}, requiresFeatures: [] },
          {
            value: "a8",
            accepted: false,
            refusal: A8_REFUSAL,
            places: NO_PLACES,
            judgedWith: {},
            requiresFeatures: ["shader-f16"],
          },
        ],
      });
      expect(linearControl({ kind: "ready", choices: refusedToo }, "preset").refusals).toEqual([
        A8_REFUSAL,
      ]);
    });
  });

  describe("after the query failed", () => {
    it("does not fall back to every value accepted", () => {
      const control = linearControl({ kind: "error" }, "f32");
      expect(disabledValues(control)).toEqual(["f32", "a8"]);
      expect(control.problem).toContain("the query failed");
    });

    it("lets the preset's declaration run", () => {
      expect(linearControl({ kind: "error" }, "preset").problem).toBeUndefined();
    });
  });

  describe("with an answer that has no verdict for a value", () => {
    it("disables every explicit value when no Session receives linearCompute", () => {
      const control = linearControl(
        { kind: "ready", choices: answerOf("f16", undefined) },
        "preset",
      );
      expect(disabledValues(control)).toEqual(["f32", "a8"]);
      expect(control.refusals[0]).toContain("receives linearCompute");
    });

    it("disables a value the setting does not list", () => {
      const onlyF32 = answerOf("i8", { ...INT8_LINEAR, values: INT8_LINEAR.values.slice(0, 1) });
      const control = linearControl({ kind: "ready", choices: onlyF32 }, "a8");
      expect(disabledValues(control)).toEqual(["a8"]);
      expect(control.choice).toBe("preset");
    });
  });
});

describe("referenceLimits", () => {
  it("gives the documented 13,441-sample minimum and 120 s maximum of the small distributions", () => {
    const limits = referenceLimits(readIrodoriConfig(manifestWith(PIPELINE_CONFIG)));
    expect(limits.minSamples).toBe(13_441);
    expect(limits.maxSamples / 48000).toBe(120);
  });
});

describe("samePipelineKey", () => {
  const gpu = {};
  const source = {};
  const key = {
    gpu,
    source,
    mount: "irodori-v4.1",
    model: "v4.1-small",
    quant: "i8-a8",
    linearCompute: "preset",
  } as const;

  it("reuses a pipeline only for the same GPU and source objects and the same choices", () => {
    expect(samePipelineKey(key, { ...key })).toBe(true);
    expect(samePipelineKey(key, { ...key, gpu: {} })).toBe(false);
    expect(samePipelineKey(key, { ...key, source: {} })).toBe(false);
    expect(samePipelineKey(key, { ...key, quant: "f16" })).toBe(false);
    expect(samePipelineKey(key, { ...key, linearCompute: "a8" })).toBe(false);
    expect(samePipelineKey(key, { ...key, mount: "irodori-v4", model: "v4-small" })).toBe(false);
  });

  it("names the fields that changed, in key order", () => {
    expect(changedKeyFields(key, { ...key })).toEqual([]);
    expect(changedKeyFields(key, { ...key, linearCompute: "f32", gpu: {} })).toEqual([
      "gpu",
      "linearCompute",
    ]);
  });
});
