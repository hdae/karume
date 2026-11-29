/**
 * The mobile QAT pipeline of `@karume/models/gemma4-qat-mobile`.
 *
 * It has its own module so that the class is declared under its public name `Pipeline` and its
 * signatures reference the QAT option types by the names users import (`./qat.ts`), with no import
 * alias in between — TypeScript and JSR print the declared and written names.
 */
import type { DistributionSource, HubRepoRef } from "@karume/hub";
import { type Assets, type Gemma4State, GemmaPipeline } from "./pipeline.ts";
import type { SessionSettingChoices } from "../session/setting-choices.ts";
import type {
  FromPretrainedOptions,
  PipelineOptions,
  SessionSettingChoicesOptions,
} from "./qat.ts";

/**
 * Fixed QAT E2B/E4B at the experimental stage. Full CPU/GPU bit agreement and broad quality are not
 * guaranteed (ADR 0097).
 *
 * The generation and conversation surface is shared with regular Gemma's `Pipeline`
 * (`@karume/models/gemma`, `gemma.Pipeline` through the barrel), but it accepts only its own
 * distribution, with fixed INT2/INT4/INT8 and SRQ, and no drafter.
 */
export class Pipeline extends GemmaPipeline {
  private constructor(state: Gemma4State) {
    super(state);
  }
  /**
   * Builds E2B/E4B from a mobile QAT distribution — the published `SOURCES["gemma4-qat-mobile"]`,
   * any `{ repo, revision }`, or a local one as a source handle. When model is omitted, the manifest's
   * default is used.
   */
  static async fromPretrained(
    ref: string | HubRepoRef | DistributionSource,
    options: FromPretrainedOptions = {},
  ): Promise<Pipeline> {
    return new Pipeline(await super.loadPretrained("gemma4-qat", ref, options));
  }
  /**
   * Which values of each Session setting the preset `options` names accepts — answered without a
   * GPU, from the manifest, part 0 of the model's container and its PLE index (the asset admission
   * reads), with the same admission as {@link Pipeline.fromPretrained} (no weight part is fetched;
   * no adapter is read). Each value's verdict is that of the preset's declaration with that one
   * setting set to it, as `fromPretrained(ref, { quant, session: { [key]: value } })` would judge
   * it.
   *
   * SPEC: docs/spec/numerics.md#the-per-preset-query
   */
  static async sessionSettingChoices(
    ref: string | HubRepoRef | DistributionSource,
    options: SessionSettingChoicesOptions = {},
  ): Promise<SessionSettingChoices> {
    return await super.settingChoices("gemma4-qat", ref, options);
  }
  /**
   * Checks and builds from fetched fixed-QAT assets. The model is determined from the graph and the
   * PLE configuration.
   */
  static async fromAssets(input: Assets, options: PipelineOptions = {}): Promise<Pipeline> {
    return new Pipeline(await super.loadAssets("gemma4-qat", input, options));
  }
}
