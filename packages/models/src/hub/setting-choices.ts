/**
 * The fetching half of every family's `sessionSettingChoices`: the manifest, the family's load
 * shape (the selection and the components a load with these options opens) and the first half of
 * the load with the family's own admission ({@link admitContainerComponents}) — then the verdicts
 * of every setting on the Sessions that admission judged ({@link sessionSettingChoicesOf}), with
 * the device report when the caller gives a device's facts.
 *
 * MUST: the family passes the selection, the component keys and the admission its `fromPretrained`
 * uses (one function each, shared by both), less the checks that read a device — a shared GPU's
 * features and limits, or the adapter's limits (`assertRequiredLimitsBeforeDownload`): the query
 * acquires no GPU and reads no adapter.
 *
 * SPEC: docs/spec/numerics.md#the-per-preset-query
 */

import {
  type DistributionSource,
  type HubRepoRef,
  type LoadedManifest,
  loadManifest,
  type ResolvedSelection,
} from "@karume/hub";

import { assertNoSettingsInQuery } from "../session/options.ts";
import {
  type SessionSettingChoices,
  sessionSettingChoicesOf,
  type SettingsJudgement,
} from "../session/setting-choices.ts";
import { admitContainerComponents, type FamilyAdmission } from "./components.ts";
import { hubLoadOptions, type SessionSettingChoicesFetchOptions } from "./load-options.ts";
import { toManifestSource } from "./repo-ref.ts";

/** The preset a query or a load asks for (each field absent = the manifest's default). */
export type PresetChoice = { readonly model?: string; readonly quant?: string };

/** The preset `options` names, with only its defined fields (no `key: undefined`). */
export const presetChoice = (options: PresetChoice): PresetChoice => ({
  ...(options.model === undefined ? {} : { model: options.model }),
  ...(options.quant === undefined ? {} : { quant: options.quant }),
});

/** A family's load shape for one preset: what its `fromPretrained` opens, and its admission. */
export type PresetLoad<Admitted> = {
  readonly selection: ResolvedSelection;
  readonly componentKeys: readonly string[];
  /** The family's admission, without the checks that read a device. */
  readonly admit: FamilyAdmission<Admitted>;
};

/**
 * The answer of a family's `sessionSettingChoices` for the preset `options` names: fetches the
 * manifest and, for the components `shape` opens, part 0 and what the family's admission reads
 * before the weights — no weight part. Options that carry `session` or a setting of their own are
 * refused first, before anything is fetched ({@link assertNoSettingsInQuery}).
 *
 * @param where Subject of the diagnostics (`"birefnet.Pipeline.sessionSettingChoices"`).
 * @param sourcesExample The family's published source, named when `ref` is missing.
 * @param shape The family's load shape on the loaded manifest (the function its `fromPretrained`
 *   uses).
 */
export const presetSettingChoices = async <Admitted extends { readonly judged: SettingsJudgement }>(
  where: string,
  ref: string | HubRepoRef | DistributionSource,
  sourcesExample: string,
  options: SessionSettingChoicesFetchOptions & PresetChoice,
  shape: (
    loaded: LoadedManifest,
    choice: PresetChoice,
  ) => PresetLoad<Admitted> | Promise<PresetLoad<Admitted>>,
): Promise<SessionSettingChoices> => {
  assertNoSettingsInQuery(options, where);
  // Read once, before the fetches: the report is computed on the facts given at the call.
  const device = options.device;
  const source = toManifestSource(ref, where, sourcesExample);
  const hubOptions = hubLoadOptions(options);
  const loaded = await loadManifest(source, hubOptions);
  const { selection, componentKeys, admit } = await shape(loaded, presetChoice(options));
  const { admitted } = await admitContainerComponents(
    where,
    loaded,
    selection,
    componentKeys,
    admit,
    {
      ...hubOptions,
      ...(options.components === undefined ? {} : { components: options.components }),
    },
  );
  return sessionSettingChoicesOf(selection, admitted.judged, device);
};
