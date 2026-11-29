/**
 * The mapping from the manifest's `session` (manifest-owned vocabulary) → runtime `SessionOptions`,
 * and its **composition** with the user's explicit settings (**pipeline-independent shared
 * processing** — every family's admission goes through this one function).
 *
 * The composition rule is one rule for every family: per key, **explicit > quant declaration >
 * runtime default** (ADR 0058 addendum 2026-09-26). Which (key, value) a model accepts is derived
 * from the graphs of the Sessions that receive the settings ({@link resolveSessionOptions}); a
 * family states only its routing — which of its components receive which keys
 * ({@link SessionRouting}). Precedence, value ranges, combinations, acceptance and the
 * classification of the thrown type are not written per family.
 *
 * MUST: not exported from the barrel, except the type of the settings ({@link SessionSettings}, the
 * `session` option of the pipelines that take one). This is an internal mechanism that translates
 * the distribution's declarations into runtime knobs, not a surface the user touches (`export`
 * exists so the package's tests can exercise the mapping itself — a gap in the mapping sits where
 * it would not show without running the GPU).
 *
 * NOTE: this used to be duplicated byte for byte into the `pipeline.ts` of 7 families. With
 * duplication, "renaming a spelling" is caught by type checking, but "adding a key to
 * `SessionSpec`" **passes type checking in every family** (the mapping just drops keys it does not
 * write), so families that forgot to follow degraded silently. Consolidating into one plus the
 * exhaustive table below removes that room structurally.
 */

import type { SessionSpec } from "@karume/hub";
import {
  type ApplicabilityKey,
  type OptionApplicability,
  planWeightResidency,
  SESSION_OPTION_VALUES,
  type SessionOptions,
  sessionOptionApplicability,
  sessionOptionsViolation,
} from "@karume/runtime";

import { ModelInputError } from "../errors.ts";
import type { GraphOwner } from "../hub/components.ts";

/**
 * The numerics settings a caller gives a pipeline's Sessions (its `session` option): every numerics
 * option of `SessionOptions` — the numeric requirement (`numerics`) and the named approximations
 * the runtime judges on a graph (`ApplicabilityKey`). A pipeline composes them over its preset's
 * `session`, key by key, and judges the result on the Sessions that receive it
 * ({@link resolveSessionOptions}).
 *
 * The type is the same for every family, not narrowed to the keys its graphs take: a revision of a
 * distribution can change a graph, and which keys and values a preset accepts is answered by its
 * family's `sessionSettingChoices`. It is wider than the manifest's vocabulary (`SessionSpec`):
 * `fullStateStorage` is a setting only a caller gives.
 *
 * NOTE: the value ranges are the runtime's (`SessionOptions`), the ones a Session checks.
 */
export type SessionSettings = Partial<Pick<SessionOptions, ApplicabilityKey | "numerics">>;

/**
 * What one component's Session is handed of the effective settings, and where its borrowed weights
 * come from.
 */
export type SessionRoute = {
  /** Every key (`"all"`), or the keys listed. */
  readonly receives: "all" | readonly (keyof SessionSettings)[];
  /**
   * The component whose Session lends this one its shared initializers (a borrower runs with its
   * lender's weights, so it is judged with its lender's graph). Absent: it borrows none.
   */
  readonly lender?: string;
};

/**
 * A family's routing: component role → what its Session receives. A role absent from it receives no
 * setting (its Session is built with the runtime defaults).
 *
 * MUST: the routing the family's own Sessions are built with — admission judges the settings on
 * exactly these Sessions, so a component handed a key it does not list here would run a setting
 * nothing judged.
 */
export type SessionRouting = Readonly<Record<string, SessionRoute>>;

/** One Session the effective settings are judged on ({@link resolveSessionOptions}). */
export type ReceivingSession = {
  /** The component's role (named in a refusal). */
  readonly role: string;
  /** Part 0's graph declaration. */
  readonly graph: GraphOwner["graph"];
  readonly receives: SessionRoute["receives"];
  /** The lender's role and graph, for a component that borrows weights. */
  readonly lender?: { readonly role: string; readonly graph: GraphOwner["graph"] };
};

/**
 * The receiving Sessions among the opened components `roles` (a role `routing` does not list
 * receives nothing and is left out), with their graphs and their lenders' from `open` (a family's
 * `ComponentOpener`, or anything that gives a role's graph declaration).
 *
 * MUST: `roles` are the components this load builds Sessions for — a component left out would run
 * settings nothing judged, and one listed but not built could accept a setting no Session runs.
 */
export const receivingSessions = (
  routing: SessionRouting,
  open: (role: string) => GraphOwner,
  roles: readonly string[],
): readonly ReceivingSession[] =>
  roles.flatMap((role): ReceivingSession[] => {
    const route = Object.hasOwn(routing, role) ? routing[role] : undefined;
    if (route === undefined) return [];
    return [
      {
        role,
        graph: open(role).graph,
        receives: route.receives,
        ...(route.lender === undefined
          ? {}
          : { lender: { role: route.lender, graph: open(route.lender).graph } }),
      },
    ];
  });

/** The part of the effective settings a Session with route `receives` is handed. */
export const routedSessionOptions = (
  options: SessionOptions,
  receives: SessionRoute["receives"],
): SessionOptions => {
  if (receives === "all") return options;
  let routed: SessionOptions = {};
  for (const key of receives) routed = { ...routed, ...WRITERS[key](options) };
  return routed;
};

/** The mapping of one key — builds the `SessionOptions` field only when the `source` field is set. */
type SpecWriter = (source: SessionSettings) => SessionOptions;

/**
 * The table that maps each setting onto a `SessionOptions` field.
 *
 * MUST: the key set **covers** `Required<SessionSettings>` and `Required<SessionSpec>` — when a
 * numerics option is added to the runtime (`ApplicabilityKey`) or a knob to `SessionSpec`, this
 * declaration fails type checking (a manifest key that is not a setting has no field to read here),
 * so the mapping cannot fall behind (= a silent degradation where a knob the distribution declared
 * or a caller set never reaches the runtime).
 *
 * MUST: no writer hands everything over with a spread (ADR 0038 §3 — with a pass-through, the moment
 * a spelling changes the runtime silently ignores the unknown key; with an explicit mapping, type
 * checking fails as soon as the spellings diverge). That knobs without a slot on the manifest side,
 * such as `SessionOptions.submitPolicy` (the TDR budget = host policy), do not get mixed in is also
 * an effect of this explicit mapping.
 * MUST: each writer reads its field **only once** (destructuring). Explicit settings are the user's
 * object, so a getter must not be able to swap the value that was checked for the value that is
 * copied.
 */
const WRITERS: {
  readonly [K in keyof Required<SessionSettings> | keyof Required<SessionSpec>]: SpecWriter;
} = {
  numerics: ({ numerics }) => (numerics === undefined ? {} : { numerics }),
  linearCompute: ({ linearCompute }) => (linearCompute === undefined ? {} : { linearCompute }),
  convCompute: ({ convCompute }) => (convCompute === undefined ? {} : { convCompute }),
  attentionCompute: ({ attentionCompute }) =>
    attentionCompute === undefined ? {} : { attentionCompute },
  attentionScoreStorage: ({ attentionScoreStorage }) =>
    attentionScoreStorage === undefined ? {} : { attentionScoreStorage },
  fullStateStorage: ({ fullStateStorage }) =>
    fullStateStorage === undefined ? {} : { fullStateStorage },
  packedStaticQuantize: ({ packedStaticQuantize }) =>
    packedStaticQuantize === undefined ? {} : { packedStaticQuantize },
  integerGemv: ({ integerGemv }) => (integerGemv === undefined ? {} : { integerGemv }),
};

/** Builds `SessionOptions` holding only the set fields (an unset key gets no field at all). */
const writeOptions = (source: SessionSettings): SessionOptions => {
  let options: SessionOptions = {};
  for (const write of Object.values(WRITERS)) options = { ...options, ...write(source) };
  return options;
};

/** Builds `SessionOptions` holding only the declared fields (an unset key gets no field at all). */
export const toSessionOptions = (spec: SessionSpec): SessionOptions => writeOptions(spec);

/**
 * The settings `source` sets, as `SessionOptions` (each read once; an unset key gets no field). A
 * family that hands its resolved settings to a Session through an options object of its own picks
 * them with this, so a key the settings gain reaches the Session without the family listing it
 * ({@link WRITERS}) — a key accepted at admission and dropped on the way would be a setting that
 * silently does nothing.
 */
export const sessionSpecOptions = (source: SessionSettings): SessionOptions => writeOptions(source);

/**
 * Refuses settings given as options of their own beside `session` (`{ linearCompute: "a8" }` in
 * place of `{ session: { linearCompute: "a8" } }`). Typed callers cannot write it; a JavaScript
 * caller that does would otherwise run with the setting silently not applied. Every key of
 * {@link SessionSettings} is refused, whatever its value (an option the family does not read is
 * never ignored).
 *
 * @param where Subject of the diagnostic (`"anima.Pipeline.fromPretrained"`).
 */
export const assertNoFlatSessionSettings = (options: object, where: string): void => {
  const flat = Object.keys(WRITERS).filter((key) => Object.hasOwn(options, key));
  if (flat.length === 0) return;
  throw new ModelInputError(
    `${where}: ${flat.join(" / ")} ${flat.length === 1 ? "is not an option of its own" : "are not options of their own"} (pass ${flat.map((key) => `session.${key}`).join(" / ")})`,
  );
};

/**
 * Refuses, among the options of the per-preset query (`sessionSettingChoices`), `session` and any
 * setting given as an option of its own: the query judges the preset's declaration with one setting
 * at a time, so a caller's settings are not one of its inputs — passed, they would be silently
 * ignored. Every key is refused, whatever its value.
 *
 * @param where Subject of the diagnostic (`"anima.Pipeline.sessionSettingChoices"`).
 */
export const assertNoSettingsInQuery = (options: object, where: string): void => {
  const given = ["session", ...Object.keys(WRITERS)].filter((key) => Object.hasOwn(options, key));
  if (given.length === 0) return;
  throw new ModelInputError(
    `${where}: ${given.join(" / ")} ${given.length === 1 ? "is not an option of the query" : "are not options of the query"} (it judges the preset's declaration with one setting at a time; a caller's settings are not an input)`,
  );
};

/** Whether `value` is an object, not `null` and not an array — what the runtime's checks spread. */
const isRecord = (value: unknown): boolean =>
  typeof value === "object" && value !== null && !Array.isArray(value);

/** Whether `value` is a plain object: one whose prototype is `Object.prototype` or none. */
const isPlainObject = (value: unknown): value is object => {
  if (typeof value !== "object" || value === null) return false;
  const prototype: unknown = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
};

/** The kind of a value that is not a plain object (no conversion of the caller's runs). */
const kindOf = (value: unknown): string => {
  if (value === null) return "null";
  if (Array.isArray(value)) return "an array";
  if (typeof value === "object") return "an object that is not a plain object";
  return `a ${typeof value}`;
};

/**
 * `numerics` copied as the runtime's check reads it: an object (not `null`, not an array) as its
 * own enumerable fields, and its `ops` the same way; any other value as it is (the check refuses
 * it with the runtime's message).
 */
const copiedNumerics = (numerics: SessionSettings["numerics"]): SessionSettings["numerics"] => {
  if (numerics === undefined || !isRecord(numerics)) return numerics;
  const copy = { ...numerics };
  const { ops } = copy;
  return ops !== undefined && isRecord(ops) ? { ...copy, ops: { ...ops } } : copy;
};

/**
 * The `session` option of an entry point that takes one, checked and copied before any other step
 * reads it — the one function every such entry point (`fromPretrained`, `fromAssets`, Anima's
 * `fromSingleFile`, those of `gemma4QatMobile.Pipeline`) calls first, before anything is fetched
 * (directly, or through {@link withSessionSettingsOf} when it hands its whole options on):
 *
 * - a setting given as an option of its own beside `session` is refused
 *   ({@link assertNoFlatSessionSettings});
 * - a `session` that is not a plain object (`null`, a string, an array, an instance of a class) is
 *   refused as a `ModelInputError` naming what was given;
 * - a key of `session` that is not one of the settings is refused as a `ModelInputError` naming it
 *   (a misspelt setting would otherwise run as if it were not given);
 * - the settings are returned as a fresh plain object of data values: each own setting is read once
 *   (a getter runs once), a key inherited from the prototype chain of `session` is not a setting,
 *   and `numerics` with its `ops` is copied one level down, as the runtime's check reads them.
 *   Every later step — the composition, the judgement on the graphs, the build — reads this copy
 *   and never the caller's object, so the value checked is the value used.
 *
 * The values themselves are checked where they are composed ({@link composeSessionOptions}).
 *
 * @param where Subject of the diagnostics (`"anima.Pipeline.fromPretrained"`).
 */
export const sessionSettingsOf = (
  options: { readonly session?: SessionSettings },
  where: string,
): SessionSettings => {
  assertNoFlatSessionSettings(options, where);
  return checkedSessionSettings(options.session, where);
};

/**
 * `given` with its `session` replaced by the checked copy {@link sessionSettingsOf} returns, for an
 * entry point that hands its whole options object on: `given.session` is read once (the rest of
 * `given` is copied without it), so a getter on it cannot answer the copy and the checks apart.
 *
 * @param where Subject of the diagnostics (`"gemma.Pipeline.fromAssets"`).
 */
export const withSessionSettingsOf = <Options extends { readonly session?: SessionSettings }>(
  given: Options,
  where: string,
): Omit<Options, "session"> & { readonly session: SessionSettings } => {
  assertNoFlatSessionSettings(given, where);
  const { session, ...rest } = given;
  return { ...rest, session: checkedSessionSettings(session, where) };
};

/** The body of {@link sessionSettingsOf}, on the `session` value read once by its caller. */
const checkedSessionSettings = (
  session: SessionSettings | undefined,
  where: string,
): SessionSettings => {
  if (session === undefined) return {};
  if (!isPlainObject(session)) {
    throw new ModelInputError(
      `${where}: session must be a plain object of settings (got ${kindOf(session)})`,
    );
  }
  const settings = Object.keys(WRITERS);
  const unknown = Reflect.ownKeys(session)
    .filter((key) => typeof key !== "string" || !settings.includes(key))
    .map((key) => `session.${String(key)}`);
  if (unknown.length > 0) {
    throw new ModelInputError(
      `${where}: ${unknown.join(" / ")} ${unknown.length === 1 ? "is not a setting" : "are not settings"} (the settings: ${settings.join(" / ")})`,
    );
  }
  // Only the session's own fields are settings: a key inherited from its prototype chain
  // (`Object.prototype.linearCompute`) is not one. Each own field is read once into an object with
  // no prototype, which `writeOptions` then reads (each setting once, no field for an unset one).
  const own: SessionSettings = Object.create(null);
  for (const key of Object.getOwnPropertyNames(session)) {
    Reflect.set(own, key, Reflect.get(session, key));
  }
  const { numerics, ...rest } = writeOptions(own);
  return numerics === undefined ? rest : { ...rest, numerics: copiedNumerics(numerics) };
};

/**
 * Whether `value` is one of `accepted` — the runtime's accepted values of the option
 * (`SESSION_OPTION_VALUES`, read rather than copied, so a value the runtime gains is accepted here
 * too).
 */
const isOneOf = (accepted: readonly string[], value: unknown): boolean =>
  typeof value === "string" && accepted.includes(value);

/**
 * The value-range check of one field (passes when the field is absent).
 *
 * MUST: runs **before** the runtime's `sessionOptionsViolation`. The runtime reads omissions as the
 * default via `??`, the same way construction does, so something like `null` ("the field is there
 * but the value is invalid") would pass disguised as the default — rejecting an explicit `null`
 * instead of falling back to the declaration or the default is this layer's job.
 * MUST: diagnostics do not invoke the user's conversions (`toString` / `Symbol.toPrimitive`) — only
 * the field name, never the value.
 */
const VALUE_GATES: {
  readonly [K in keyof Required<SessionSettings>]: (options: SessionOptions) => string | undefined;
} = {
  // The runtime's `sessionOptionsViolation` checks the declaration first and in full, `null`
  // included (only `undefined` is "not given" there), so no range is repeated here.
  numerics: () => undefined,
  linearCompute: ({ linearCompute }) =>
    linearCompute === undefined || isOneOf(SESSION_OPTION_VALUES.linearCompute, linearCompute)
      ? undefined
      : "linearCompute is invalid",
  convCompute: ({ convCompute }) =>
    convCompute === undefined || isOneOf(SESSION_OPTION_VALUES.convCompute, convCompute)
      ? undefined
      : "convCompute is invalid",
  attentionCompute: ({ attentionCompute }) =>
    attentionCompute === undefined ||
    isOneOf(SESSION_OPTION_VALUES.attentionCompute, attentionCompute)
      ? undefined
      : "attentionCompute is invalid",
  attentionScoreStorage: ({ attentionScoreStorage }) =>
    attentionScoreStorage === undefined ||
    isOneOf(SESSION_OPTION_VALUES.attentionScoreStorage, attentionScoreStorage)
      ? undefined
      : "attentionScoreStorage is invalid",
  fullStateStorage: ({ fullStateStorage }) =>
    fullStateStorage === undefined ||
    isOneOf(SESSION_OPTION_VALUES.fullStateStorage, fullStateStorage)
      ? undefined
      : "fullStateStorage is invalid",
  packedStaticQuantize: ({ packedStaticQuantize }) =>
    packedStaticQuantize === undefined || typeof packedStaticQuantize === "boolean"
      ? undefined
      : "packedStaticQuantize must be a boolean",
  integerGemv: ({ integerGemv }) =>
    integerGemv === undefined || typeof integerGemv === "boolean"
      ? undefined
      : "integerGemv must be a boolean",
};

/**
 * Checks value range, type and combination in **one place** (the canonical acceptance condition —
 * conditions are not split by origin).
 *
 * Combinations (`packedStaticQuantize` needs linear at `reorder`, etc.) borrow the runtime's
 * `sessionOptionsViolation` as is — Session construction rejects with the same function,
 * so a copy here could split the two accepted sets. Conditions that need GPU capabilities
 * (shader-f16 / subgroups) are not decided here (they fail at the step that looks at the device).
 */
const optionsViolation = (options: SessionOptions): string | undefined => {
  for (const gate of Object.values(VALUE_GATES)) {
    const violation = gate(options);
    if (violation !== undefined) return violation;
  }
  return sessionOptionsViolation(options);
};

/**
 * The `numerics` of composed settings when both sides give one: `upper` over `lower`, per field.
 * With one side only the ordinary per-key rule already gives it, so nothing is returned.
 *
 * MUST: an `upper` value the runtime rejects is not merged — it stays as given and fails in the
 * check that follows. Merging it would hide the fault: a `null` level would fall back to `lower`,
 * and an unknown field or an `ops` that is not an object would be dropped.
 */
const composeNumerics = (
  lower: SessionOptions["numerics"],
  upper: SessionOptions["numerics"],
): Pick<SessionOptions, "numerics"> => {
  if (lower === undefined || upper === undefined) return {};
  if (sessionOptionsViolation({ numerics: upper }) !== undefined) return {};
  const level = upper.level ?? lower.level;
  const ops = { ...lower.ops, ...upper.ops };
  return {
    numerics: {
      ...(level === undefined ? {} : { level }),
      ...(Object.keys(ops).length === 0 ? {} : { ops }),
    },
  };
};

/**
 * `upper` over `lower`: per key `upper`'s field if it has one, else `lower`'s, and `numerics` per
 * field ({@link composeNumerics}).
 *
 * ?? is not used because it would send null back to `lower` — a field of `upper` overrides `lower`
 * whatever its value, and an invalid value fails in the check that follows.
 */
const composed = (lower: SessionOptions, upper: SessionOptions): SessionOptions => ({
  ...lower,
  ...upper,
  ...composeNumerics(lower.numerics, upper.numerics),
});

/** The value of a judgement as the messages spell it (`"a8"`, `true`). */
const valueText = (value: OptionApplicability["value"]): string => JSON.stringify(value);

/** A refusal of the judgement: the key it is about and its message (without the subject). */
type ApplicabilityRefusal = { readonly key: OptionApplicability["key"]; readonly message: string };

/** One receiving Session's judgements of a set of settings (`sessionOptionApplicability`). */
export type SessionJudgements = {
  readonly receiver: ReceivingSession;
  readonly judgements: readonly OptionApplicability[];
};

/** How one graph is judged under a set of settings, with its lender's graph when it borrows. */
export type GraphJudge = (
  graph: GraphOwner["graph"],
  options: SessionOptions,
  lender: GraphOwner["graph"] | undefined,
) => readonly OptionApplicability[];

/** The runtime's judgement of one graph, on the graph's residency plan. */
const judgeGraph: GraphJudge = (graph, options, lender) =>
  sessionOptionApplicability(graph, planWeightResidency(graph), options, lender);

/**
 * `options` judged on each receiving Session. An empty set is judged on none (the runtime defaults
 * are the reference values): each Session gets an empty list.
 *
 * MUST: `options` has passed {@link optionsViolation} (the runtime reads checked values).
 *
 * @param judge How one graph is judged (the runtime's judgement on the graph's residency plan; the
 *   per-preset query passes one that keeps what its many judgements of the same graphs share).
 */
export const sessionJudgements = (
  receivers: readonly ReceivingSession[],
  options: SessionOptions,
  judge: GraphJudge = judgeGraph,
): readonly SessionJudgements[] =>
  receivers.map((receiver) => ({
    receiver,
    judgements:
      Object.keys(options).length === 0
        ? []
        : judge(receiver.graph, options, receiver.lender?.graph),
  }));

/**
 * Why settings cannot be accepted on the receiving Sessions (`judged` — {@link sessionJudgements}),
 * or `undefined` when they can — the
 * derived applicability check (ADR 0147 decision 7), per (key, value) that is not the runtime's
 * reference value and that `judges` selects, under the union rule:
 *
 * - **refused** when any Session that receives the key cannot run the value at all (a structural
 *   impossibility — the runtime's own refusal, read from the graph before any weight is fetched);
 * - otherwise **accepted** when at least one Session that receives the key has an op the value
 *   selects a kernel for at some binding, and **refused** when none has (the value would change
 *   nothing, silently).
 *
 * `numerics` is not judged (a level admits strategies and demands none), and neither is a reference
 * value. Each Session is judged with the whole effective settings, of which only the keys its route
 * receives count: the judgement of one key reads the others only where its kernels do (the packed
 * pairing reads `integerGemv` and the linear level), and the settings have passed
 * `sessionOptionsViolation`.
 *
 * SPEC: docs/spec/numerics.md#which-options-a-graph-accepts
 */
const applicabilityRefusal = (
  judged: readonly SessionJudgements[],
  judges: (key: OptionApplicability["key"]) => boolean,
): ApplicabilityRefusal | undefined => {
  // The keys judged are those the settings set to a value other than the reference value, whatever
  // the graph: every Session's list has the same keys, in the same order.
  const keys = judged[0]?.judgements ?? [];
  for (const { key, value } of keys) {
    if (!judges(key)) continue;
    const received = judged.flatMap(({ receiver, judgements }) =>
      receiver.receives === "all" || receiver.receives.some((name) => name === key)
        ? judgements
            .filter((judgement) => judgement.key === key)
            .map((judgement) => ({ receiver, judgement }))
        : [],
    );
    const refused = received.find(({ judgement }) => judgement.refusal !== undefined);
    if (refused !== undefined) {
      return {
        key,
        message: `${key} ${valueText(value)} cannot run on '${refused.receiver.role}': ${refused.judgement.refusal}`,
      };
    }
    if (!received.some(({ judgement }) => judgement.places > 0)) {
      const roles = received.map(({ receiver }) => `'${receiver.role}'`);
      return {
        key,
        message:
          roles.length === 0
            ? `${key} ${valueText(value)} has no effect: no component of this model receives it`
            : `${key} ${valueText(value)} has no effect: no op of ${roles.join(" / ")} takes it at any input shape`,
      };
    }
  }
  return undefined;
};

/**
 * Where the value a refusal is about comes from: the preset's declaration (the remedy is fixing the
 * distribution — a 500 equivalent, thrown as an `Error`) or the caller (the remedy is fixing the
 * settings — a 400 equivalent, a `ModelInputError`). Only the thrown type is split by origin (ADR
 * 0107 decision 2).
 */
export type SettingsOrigin = "declaration" | "caller";

/**
 * A refusal of settings: its message (without the subject) and where the refused value comes from.
 */
export type SettingsRefusal = { readonly origin: SettingsOrigin; readonly message: string };

/** A refusal thrown with `where` as its subject, its type by origin. */
const refusalError = (where: string, refusal: SettingsRefusal): Error => {
  const message = `${where}: ${refusal.message}`;
  return refusal.origin === "caller" ? new ModelInputError(message) : new Error(message);
};

/**
 * `explicit` over `declared` ({@link composed}), with the value ranges and combinations checked —
 * both sides already copied out of the caller's objects (`writeOptions`). A broken combination
 * involves several keys, so its origin compares the identity of the violation: the declaration's
 * when the declaration alone breaks it the same way, the caller's otherwise.
 */
const composedOrRefused = (
  declared: SessionOptions,
  explicit: SessionOptions,
): { readonly effective: SessionOptions } | { readonly refusal: SettingsRefusal } => {
  const effective = composed(declared, explicit);
  const violation = optionsViolation(effective);
  if (violation === undefined) return { effective };
  return {
    refusal: {
      origin: violation === optionsViolation(declared) ? "declaration" : "caller",
      message: violation,
    },
  };
};

/** {@link composedOrRefused}, thrown when refused. */
const composeChecked = (
  declared: SessionOptions,
  explicit: SessionOptions,
  where: string,
): SessionOptions => {
  const composition = composedOrRefused(declared, explicit);
  if ("refusal" in composition) throw refusalError(where, composition.refusal);
  return composition.effective;
};

/**
 * The settings a declaration's own values are judged in ({@link resolveSessionOptions}): the
 * declaration alone; when it breaks a combination on its own — its packed activations rely on the
 * linear level a caller supplies — the declaration over the explicit settings (its keys keep the
 * declared values, the keys it leaves unset take the caller's); `undefined` when that breaks a
 * combination too, and only the composed settings are judged.
 */
const declarationContext = (
  declared: SessionOptions,
  explicit: SessionOptions,
): SessionOptions | undefined => {
  if (optionsViolation(declared) === undefined) return declared;
  const completed = composed(explicit, declared);
  return optionsViolation(completed) === undefined ? completed : undefined;
};

/**
 * Composes the quant declaration (`declared`) with the user's explicit settings (`overrides`) and
 * checks the value ranges and combinations of the result — the half of {@link resolveSessionOptions}
 * that needs no graph (ADR 0058 addendum 2026-09-26 — the rule common to every family).
 *
 * - Per key: **the explicit value if any, else the declaration, and with neither no field at all**
 *   (runtime default). An explicit `false` beats a declared `true` (only `undefined` means "not
 *   given").
 * - `numerics` composes by the same rule one level down, per field: the explicit `level` if any,
 *   else the declared one; per op kind the explicit level if any, else the declared one. An explicit
 *   `{ ops: { attention: "exact" } }` therefore keeps the levels a preset declares for the rest.
 * - An invalid explicit value (`null` / non-boolean / a spelling outside the accepted set) does not
 *   fall back to the declaration; it is a `ModelInputError`.
 * - A combination that breaks a requirement is refused, the thrown type split by origin
 *   ({@link composedOrRefused}).
 *
 * NOTE: `export` is for the census table of the tests, which keys a bundle by these effective
 * settings; a family's admission calls {@link resolveSessionOptions}, which judges them on its graphs
 * too (the judgement accepts or refuses, it never changes the value).
 */
export const composeSessionOptions = (
  declared: SessionSpec,
  overrides: SessionSettings,
  where: string,
): SessionOptions =>
  // So that a getter cannot swap the value that was checked for the value used in the merge, the
  // explicit settings are read once and copied into a plain object (`writeOptions` reads each field
  // once and creates no field for `undefined`).
  composeChecked(writeOptions(declared), writeOptions(overrides), where);

/**
 * The verdict of explicit settings over a preset's declaration on the receiving Sessions — the one
 * judgement {@link resolveSessionOptions} throws from and the per-preset query
 * (`sessionSettingChoices`) reports, so the two cannot disagree.
 */
export type SettingsVerdict =
  | {
      readonly accepted: true;
      /** The composed settings, the ones the receiving Sessions are given. */
      readonly effective: SessionOptions;
      /** The composed settings judged on each receiving Session. */
      readonly judged: readonly SessionJudgements[];
    }
  | {
      readonly accepted: false;
      readonly refusal: SettingsRefusal;
      /** The composed settings; absent when a value range or a combination is broken. */
      readonly effective?: SessionOptions;
      /**
       * The composed settings judged on each receiving Session; absent when they were not judged
       * (a broken combination, or a refusal of the declaration judged on its own).
       */
      readonly judged?: readonly SessionJudgements[];
    };

/**
 * Composes the quant declaration with the user's explicit settings ({@link composeSessionOptions})
 * and judges both on the Sessions that receive them (`receivers` — {@link applicabilityRefusal}: a
 * value no receiving Session can run, or one none of them has a place for, is refused), without
 * throwing.
 *
 * - **The declaration is judged on its own**, whatever the caller sets: a declared value is refused
 *   as the declaration's even when an explicit value replaces it (a declaration a family cannot run
 *   is an asset inconsistency on every load). It is judged in the settings
 *   {@link declarationContext} gives: the declaration alone, or, when it relies on the caller for the
 *   linear level its packed activations need, completed with the caller's settings for the keys it
 *   leaves unset.
 * - **The composed settings are judged next.** A refusal's origin follows where the refused key's
 *   value comes from: the declaration's when the caller did not set that key, the caller's when it
 *   did.
 *
 * SPEC: docs/spec/numerics.md#which-options-a-graph-accepts
 *
 * @param judge How a set of settings is judged on `receivers` ({@link sessionJudgements}; the
 *   per-preset query passes a memo of it, since its candidates judge the same declaration again and
 *   again — a pure function, so the verdict is the same).
 */
export const judgeSessionSettings = (
  receivers: readonly ReceivingSession[],
  declared: SessionSpec,
  overrides: SessionSettings,
  judge: (
    receivers: readonly ReceivingSession[],
    options: SessionOptions,
  ) => readonly SessionJudgements[] = sessionJudgements,
): SettingsVerdict => {
  // Each side is read once (`writeOptions`), as in `composeSessionOptions`.
  const declaredOptions = writeOptions(declared);
  const explicit = writeOptions(overrides);
  const composition = composedOrRefused(declaredOptions, explicit);
  if ("refusal" in composition) return { accepted: false, refusal: composition.refusal };
  const { effective } = composition;
  // With no explicit setting the composed settings are the declaration, judged below with every
  // refusal of the declaration's.
  if (Object.keys(explicit).length > 0) {
    const context = declarationContext(declaredOptions, explicit);
    const declarationRefusal =
      context === undefined
        ? undefined
        : applicabilityRefusal(judge(receivers, context), (key) =>
            Object.hasOwn(declaredOptions, key),
          );
    if (declarationRefusal !== undefined) {
      return {
        accepted: false,
        effective,
        refusal: { origin: "declaration", message: declarationRefusal.message },
      };
    }
  }
  const judged = judge(receivers, effective);
  const refusal = applicabilityRefusal(judged, () => true);
  if (refusal === undefined) return { accepted: true, effective, judged };
  return {
    accepted: false,
    effective,
    judged,
    refusal: {
      origin: Object.hasOwn(explicit, refusal.key) ? "caller" : "declaration",
      message: refusal.message,
    },
  };
};

/**
 * Composes the quant declaration with the user's explicit settings ({@link composeSessionOptions}),
 * judges both on the Sessions that receive them ({@link judgeSessionSettings}), and returns the
 * `SessionOptions` passed to them. A refusal is thrown with `where` as its subject: an `Error` when
 * the refused value is the declaration's, a `ModelInputError` when it is the caller's.
 *
 * MUST: called from the family's admission step, once part 0 of every receiving component is open
 * (**before a single byte of the weight parts is fetched**). Called later, both an unsupported
 * declaration and a wrong explicit setting would fail only after a GB-scale fetch.
 *
 * SPEC: docs/spec/numerics.md#which-options-a-graph-accepts
 *
 * @param receivers The Sessions this load builds that receive settings ({@link receivingSessions}).
 * @param where Subject of the diagnostic (`"anima.Pipeline: quant 'bf16'"`).
 */
export const resolveSessionOptions = (
  receivers: readonly ReceivingSession[],
  declared: SessionSpec,
  overrides: SessionSettings,
  where: string,
): SessionOptions => {
  if (receivers.length === 0) {
    throw new Error(`${where}: no Session receives the settings (the family's routing is empty)`);
  }
  const verdict = judgeSessionSettings(receivers, declared, overrides);
  if (!verdict.accepted) throw refusalError(where, verdict.refusal);
  return verdict.effective;
};
