/**
 * Which values of each setting a preset accepts — the answer of a family's
 * `sessionSettingChoices`, computed from what its admission judged (the receiving Sessions of the
 * load and the preset's declaration) with the judgement admission throws from
 * ({@link judgeSessionSettings}), so the query and a load cannot disagree.
 *
 * A value's verdict is that of the preset's declaration with this one setting set to this value
 * (plus the settings the value needs beside it — {@link CANDIDATES}), exactly as a load given that
 * one setting would judge it: accepted, or refused with admission's text without its subject. A
 * family's own rule on a caller's settings, which its load throws first, refuses first
 * ({@link SettingsJudgement.familyRefusal}).
 *
 * Not reported: whether a device would switch a value to another path (a device's features are not
 * read; the switches of a missing feature are not built). `numerics` has no verdict: a level admits
 * strategies and demands none, so every level is accepted on every graph — the declared level is
 * the declaration's `numerics`.
 *
 * SPEC: docs/spec/numerics.md#the-per-preset-query
 */

import type { SessionSpec } from "@karume/hub";
import {
  type ApplicabilityKey,
  memoizedOptionApplicability,
  planWeightResidency,
  SESSION_OPTION_VALUES,
  type SessionOptions,
} from "@karume/runtime";

import type { GraphOwner } from "../hub/components.ts";

import { type GpuFeatureName, requiredGpuFeatures } from "./gpu-features.ts";
import {
  type GraphJudge,
  judgeSessionSettings,
  type ReceivingSession,
  type SessionJudgements,
  sessionJudgements,
  type SessionRoute,
  type SessionSettings,
  toSessionOptions,
} from "./options.ts";

/** What a family's admission judged the settings on (the query reads it from the admission). */
export type SettingsJudgement = {
  /** The Sessions of this load that receive settings ({@link receivingSessions}). */
  readonly receivers: readonly ReceivingSession[];
  /** The preset's declaration (its manifest `session`). */
  readonly declared: SessionSpec;
  /**
   * The family's own rule on a caller's settings beside its other options (Gemma 4's
   * `speculative.gate` with `fullStateStorage: "f16"`): its refusal without the subject, or
   * `undefined`. A load throws it before anything is fetched, ahead of the judgement, so a value it
   * refuses is refused with its text. Absent: the family has none.
   */
  readonly familyRefusal?: (explicit: SessionSettings) => string | undefined;
};

/** One Session of the load that receives settings. */
export type SessionSettingReceiver = {
  /** The component's role. */
  readonly role: string;
  /** The settings it receives: every one (`"all"`), or those listed. */
  readonly receives: SessionRoute["receives"];
  /** The component it borrows its weights from, judged with its graph (absent: it borrows none). */
  readonly lender?: string;
};

/** One value of one setting, as the preset takes it. */
export type SessionSettingVerdict = {
  readonly value: string | boolean;
  /**
   * Whether the preset's graphs take the value: the verdict of the preset's declaration with this
   * setting set to this value (and with {@link SessionSettingVerdict.judgedWith}) on the Sessions
   * of the load, as admission gives it. On a class with a `session` option (Gemma 4, Anima,
   * Irodori) it is what a load given that setting would do; the other classes have no option to
   * pass a setting through, so no load of theirs is given one.
   */
  readonly accepted: boolean;
  /** Why it is refused — the text admission gives, without its subject. Absent when accepted. */
  readonly refusal?: string;
  /**
   * Per receiving Session whose route takes the setting, how many ops the value selects a kernel
   * for at some binding (empty for the runtime's reference value, the first of its setting, which
   * selects no approximation, and for a value refused before any graph was judged — a broken
   * combination).
   */
  readonly places: readonly { readonly role: string; readonly count: number }[];
  /**
   * The settings the value is judged with because it needs them beside it (`attentionScoreStorage:
   * "none"` with `attentionCompute: "a8"`; the packed activations with linear at `reorder` and
   * `linearCompute: "f32"`). Empty when it needs none.
   */
  readonly judgedWith: SessionSettings;
  /**
   * The device features the value's composed settings require — the preset's declared settings
   * with the value and {@link SessionSettingVerdict.judgedWith} (`"shader-f16"` for an f16 compute,
   * one the declared settings leave in place included). The preset's declared `gpuFeatures` are not
   * part of the answer (a load requests them besides). Empty for a value refused before a
   * composition exists (a broken combination).
   */
  readonly requiresFeatures: readonly GpuFeatureName[];
};

/** One setting and every one of its values. */
export type SessionSettingChoice = {
  readonly key: ApplicabilityKey;
  /**
   * The values in the runtime's order, the reference value (what an omitted setting reads as)
   * first.
   */
  readonly values: readonly SessionSettingVerdict[];
};

/** Which values of each setting a preset accepts (a family's `sessionSettingChoices`). */
export type SessionSettingChoices = {
  readonly model: string;
  readonly quant: string;
  /**
   * The preset's declaration (the manifest's `session`), as settings. Its `numerics` is the
   * declared level; no setting of `numerics` has a verdict (a level admits strategies and demands
   * none).
   */
  readonly declared: SessionSettings;
  /** The Sessions of this load that receive settings. */
  readonly sessions: readonly SessionSettingReceiver[];
  /**
   * Each setting but `numerics` that a Session of the load receives, in the order of the runtime's
   * named approximations.
   */
  readonly settings: readonly SessionSettingChoice[];
};

/** One candidate value: the setting that sets it, and what it is judged with. */
type Candidate = {
  readonly value: string | boolean;
  readonly setting: SessionSettings;
  readonly with: SessionSettings;
};

/**
 * What the packed activations need (the runtime's combination rule — `sessionOptionsViolation`).
 */
const PACKED_NEEDS: SessionSettings = {
  numerics: { ops: { linear: "reorder" } },
  linearCompute: "f32",
};

/**
 * The candidate values of each setting, from the runtime's vocabulary (`SESSION_OPTION_VALUES`; a
 * boolean takes `false`, the reference value, and `true`), each with the settings the runtime's
 * combination rules require beside it. Functions, so nothing runs at import.
 *
 * MUST: covers every key the runtime judges (`ApplicabilityKey`) — a named approximation the
 * runtime gains fails type checking here.
 */
const CANDIDATES: { readonly [K in ApplicabilityKey]: () => readonly Candidate[] } = {
  linearCompute: () =>
    SESSION_OPTION_VALUES.linearCompute.map((linearCompute) => ({
      value: linearCompute,
      setting: { linearCompute },
      with: {},
    })),
  convCompute: () =>
    SESSION_OPTION_VALUES.convCompute.map((convCompute) => ({
      value: convCompute,
      setting: { convCompute },
      with: {},
    })),
  attentionCompute: () =>
    SESSION_OPTION_VALUES.attentionCompute.map((attentionCompute) => ({
      value: attentionCompute,
      setting: { attentionCompute },
      with: {},
    })),
  attentionScoreStorage: () =>
    SESSION_OPTION_VALUES.attentionScoreStorage.map((attentionScoreStorage) => ({
      value: attentionScoreStorage,
      setting: { attentionScoreStorage },
      // The online kernel exists only in the a8 form.
      with: attentionScoreStorage === "none" ? { attentionCompute: "a8" } : {},
    })),
  fullStateStorage: () =>
    SESSION_OPTION_VALUES.fullStateStorage.map((fullStateStorage) => ({
      value: fullStateStorage,
      setting: { fullStateStorage },
      with: {},
    })),
  packedStaticQuantize: () =>
    [false, true].map((packedStaticQuantize) => ({
      value: packedStaticQuantize,
      setting: { packedStaticQuantize },
      with: packedStaticQuantize ? PACKED_NEEDS : {},
    })),
  integerGemv: () =>
    [false, true].map((integerGemv) => ({
      value: integerGemv,
      setting: { integerGemv },
      with: integerGemv ? { ...PACKED_NEEDS, packedStaticQuantize: true } : {},
    })),
};

/**
 * The candidates of every setting the runtime judges, in its order.
 *
 * NOTE: `export` is for the test that holds the companions to the runtime's combination rules (not
 * on the public surface).
 */
export const settingCandidates = (): readonly {
  readonly key: ApplicabilityKey;
  readonly candidates: readonly Candidate[];
}[] =>
  Object.keys(CANDIDATES)
    .filter((key): key is ApplicabilityKey => Object.hasOwn(CANDIDATES, key))
    .map((key) => ({ key, candidates: CANDIDATES[key]() }));

/** Whether a route takes `key`. */
const receives = (route: SessionRoute["receives"], key: ApplicabilityKey): boolean =>
  route === "all" || route.includes(key);

/** The places of `key` on each receiving Session whose route takes it. */
const placesOf = (
  judged: readonly SessionJudgements[],
  key: ApplicabilityKey,
): SessionSettingVerdict["places"] =>
  judged
    .filter(({ receiver }) => receives(receiver.receives, key))
    .map(({ receiver, judgements }) => ({
      role: receiver.role,
      count: judgements.find((judgement) => judgement.key === key)?.places ?? 0,
    }));

/** How a set of settings is judged on the load's Sessions. */
type Judge = (
  receivers: readonly ReceivingSession[],
  options: SessionOptions,
) => readonly SessionJudgements[];

/**
 * {@link sessionJudgements} for one query, keeping what its many judgements of the same graphs
 * share: every candidate judges the preset's declaration on its own again, and the packed pairing a
 * preset that declares packed activations plans is the costly part (the graph planned at each
 * sampled binding, the fusion pass's first scan on each profile).
 *
 * - A judgement is remembered by the settings judged: it is a pure function of the receivers (fixed
 *   for the query) and the settings, so a remembered one is the one admission computes.
 * - The graphs are judged by the runtime's `memoizedOptionApplicability`: the plans of the packed
 *   pairing are planned once per graph (they read the graph alone), and the pairing once per graph
 *   and set of fusion knobs (what it reads) — the candidates of one query take one or two such
 *   sets. Its judgements are those of `sessionOptionApplicability`, which a load calls.
 * - Each graph's residency plan is planned once (it reads the graph alone), so the memo sees the
 *   same plan on every call.
 */
const rememberedJudgements = (): Judge => {
  const applicability = memoizedOptionApplicability();
  const residencies = new Map<GraphOwner["graph"], ReturnType<typeof planWeightResidency>>();
  const judgeGraph: GraphJudge = (graph, options, lender) => {
    let residency = residencies.get(graph);
    if (residency === undefined) {
      residency = planWeightResidency(graph);
      residencies.set(graph, residency);
    }
    return applicability(graph, residency, options, lender);
  };
  const judged = new Map<string, readonly SessionJudgements[]>();
  return (receivers, options) => {
    const key = JSON.stringify(options);
    const known = judged.get(key);
    if (known !== undefined) return known;
    const fresh = sessionJudgements(receivers, options, judgeGraph);
    judged.set(key, fresh);
    return fresh;
  };
};

/** The verdict of one candidate on the load's Sessions. */
const verdictOf = (
  judgement: SettingsJudgement,
  judge: Judge,
  key: ApplicabilityKey,
  candidate: Candidate,
  reference: boolean,
): SessionSettingVerdict => {
  const explicit: SessionSettings = { ...candidate.with, ...candidate.setting };
  const verdict = judgeSessionSettings(judgement.receivers, judgement.declared, explicit, judge);
  // A refusal of the declaration judged on its own leaves the composed settings unjudged; their
  // places are still the value's.
  const judged =
    verdict.judged ??
    (verdict.effective === undefined ? undefined : judge(judgement.receivers, verdict.effective));
  // The family's rule comes first, as on a load; the value's places and features stay those of
  // its composition.
  const familyRefusal = judgement.familyRefusal?.(explicit);
  const refusal = familyRefusal ?? (verdict.accepted ? undefined : verdict.refusal.message);
  return {
    value: candidate.value,
    accepted: refusal === undefined,
    ...(refusal === undefined ? {} : { refusal }),
    places: reference || judged === undefined ? [] : placesOf(judged, key),
    judgedWith: candidate.with,
    // What the load given the value would request of the device: its composition's needs.
    requiresFeatures: verdict.effective === undefined ? [] : requiredGpuFeatures(verdict.effective),
  };
};

/**
 * Which values of each setting the preset `model` / `quant` accepts on the Sessions its admission
 * judged (`judgement`). Plain data: every field is a string, a number, a boolean or an array or
 * object of them.
 *
 * MUST: the answer shares no object with anything else. Its parts are read from the family's
 * routing table (`receives`), the candidates' companions and the manifest's declaration, so a
 * caller that edited an answer would otherwise edit what later queries and loads read; the answer
 * is a deep copy (`structuredClone`).
 */
export const sessionSettingChoicesOf = (
  preset: { readonly model: string; readonly quant: string },
  judgement: SettingsJudgement,
): SessionSettingChoices => {
  const judge = rememberedJudgements();
  return structuredClone({
    model: preset.model,
    quant: preset.quant,
    declared: toSessionOptions(judgement.declared),
    sessions: judgement.receivers.map(({ role, receives: route, lender }) => ({
      role,
      receives: route,
      ...(lender === undefined ? {} : { lender: lender.role }),
    })),
    settings: settingCandidates()
      .filter(({ key }) => judgement.receivers.some((receiver) => receives(receiver.receives, key)))
      .map(({ key, candidates }) => ({
        key,
        values: candidates.map((candidate, index) =>
          verdictOf(judgement, judge, key, candidate, index === 0),
        ),
      })),
  });
};
