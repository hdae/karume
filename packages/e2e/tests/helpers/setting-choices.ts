/**
 * Each family's `sessionSettingChoices`, by the manifest's pipeline name — the per-preset query
 * the mirror tests call on every distributed preset, so a preset is answered by its own family's
 * load shape and admission.
 *
 * MUST: {@link settingChoicesOf} fails on an unknown pipeline name — a family added without its
 * row would otherwise go unanswered.
 */

import type { DistributionSource } from "@karume/hub";
import type { DeviceFacts } from "@karume/runtime";
import * as anima from "../../../models/anima.ts";
import * as birefnet from "../../../models/birefnet.ts";
import * as depthAnything from "../../../models/depth-anything.ts";
import * as embeddinggemma from "../../../models/embeddinggemma.ts";
import * as gemma from "../../../models/gemma.ts";
import * as gemma4QatMobile from "../../../models/gemma4-qat-mobile.ts";
import * as irodori from "../../../models/irodori.ts";
import * as moss from "../../../models/moss.ts";
import * as sbv2 from "../../../models/sbv2.ts";
import * as siglip2 from "../../../models/siglip2.ts";
import * as umt5 from "../../../models/umt5.ts";
import * as wan from "../../../models/wan.ts";
import type { SessionSettingChoices } from "../../../models/mod.ts";

/**
 * What the tests ask: a preset, whether a Gemma 4 load builds its drafter, and the device to report
 * on.
 */
export type SettingChoicesRequest = {
  readonly model: string;
  readonly quant: string;
  readonly speculative?: boolean;
  readonly device?: DeviceFacts;
};

type Query = (
  source: DistributionSource,
  request: SettingChoicesRequest,
) => Promise<SessionSettingChoices>;

const preset = ({ model, quant, device }: SettingChoicesRequest) => ({
  model,
  quant,
  ...(device === undefined ? {} : { device }),
});

/** The mobile QAT line's model names (its query types them). */
const isMobileModel = (model: string): model is "e2b" | "e4b" => model === "e2b" || model === "e4b";

/** Manifest pipeline name → the family's query. */
export const FAMILY_SETTING_CHOICES: Readonly<Record<string, Query>> = {
  anima: (source, request) => anima.Pipeline.sessionSettingChoices(source, preset(request)),
  birefnet: (source, request) => birefnet.Pipeline.sessionSettingChoices(source, preset(request)),
  "depth-anything": (source, request) =>
    depthAnything.Pipeline.sessionSettingChoices(source, preset(request)),
  embeddinggemma: (source, request) =>
    embeddinggemma.Pipeline.sessionSettingChoices(source, preset(request)),
  gemma4: (source, request) =>
    gemma.Pipeline.sessionSettingChoices(source, {
      ...preset(request),
      ...(request.speculative === true ? { speculative: {} } : {}),
    }),
  "gemma4-qat": (source, request) => {
    const { model } = request;
    if (!isMobileModel(model)) throw new Error(`gemma4-qat: no mobile model '${model}'`);
    return gemma4QatMobile.Pipeline.sessionSettingChoices(source, { ...preset(request), model });
  },
  irodori: (source, request) => irodori.Pipeline.sessionSettingChoices(source, preset(request)),
  "moss-image": (source, request) => moss.Pipeline.sessionSettingChoices(source, preset(request)),
  sbv2: (source, request) => sbv2.Pipeline.sessionSettingChoices(source, preset(request)),
  siglip2: (source, request) => siglip2.Pipeline.sessionSettingChoices(source, preset(request)),
  "umt5-encoder": (source, request) => umt5.Encoder.sessionSettingChoices(source, preset(request)),
  "wan-ti2v": (source, request) => wan.Ti2vPipeline.sessionSettingChoices(source, preset(request)),
};

/** The query of pipeline `family`, failing loudly on a name the table does not list. */
export const settingChoicesOf = (family: string, where: string): Query => {
  if (!Object.hasOwn(FAMILY_SETTING_CHOICES, family)) {
    throw new Error(
      `${where}: pipeline '${family}' has no query in the tests (add it to FAMILY_SETTING_CHOICES)`,
    );
  }
  return FAMILY_SETTING_CHOICES[family];
};
