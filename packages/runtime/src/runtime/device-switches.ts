/**
 * The device switches: what a device that lacks a feature a requested value needs runs instead of
 * failing — the value switches to a defined path, toward the reference, and the runtime warns once
 * per device (DECIDED: ADR 0147 decision 8, the switch table and rule (i) of the device-driven
 * choices).
 *
 * One derivation ({@link deviceSwitches}) from the requested options and the device's facts
 * ({@link DeviceFacts}, plain data read from a `GpuContext` by {@link deviceFacts}) to the options a
 * Session on the device runs and one warning per switch, each under its own once-per-device key.
 * {@link applyDeviceSwitches} derives them on a `GpuContext` and gives the warnings through the
 * device's warn-once channel, so every caller that applies the switches on one device (Session
 * construction, an upper layer's admission on a shared device) shares the keys and a switch is told
 * once. One row more is Session construction's alone: a8 attention after the attention canary's
 * untrusted verdict, a measurement rather than a device fact ({@link applySessionDeviceSwitches}).
 *
 * NOTE: the online attention's fallback to the three dispatches is not a row here: it is decided per
 * attention, by its head depth and the device (`decideAttentionRoute` in attention-route.ts, the one
 * source of that route), and the recipe derivation tells it under its own once-per-device key.
 *
 * A refusal does not depend on the device: Session construction keeps the requested values
 * (`SessionState.requestedSeats`) and the refusals of a combination no kernel implements read them,
 * not the switched ones.
 *
 * MUST: no other module keeps a table of which value switches on which device — a second copy
 * would let a caller report a switch Session construction does not make, or miss one it does.
 * MUST: a switch lands on the reference path or keeps the numbers identical; it never selects a
 * path that changes the numbers away from the reference (ADR 0147 decision 6).
 *
 * SPEC: docs/spec/numerics.md#what-a-device-switches
 */

import {
  type AttentionI8a8Verdict,
  formatAttentionI8a8Decision,
} from "../gpu/attention-dp4a-canary.ts";
import { type GpuContext, RUNTIME_INTERNAL, SHADER_F16_FEATURE } from "../gpu/device.ts";
import { A8_EMULATION_WARNING_KEY, a8EmulationWarning } from "./a8-emulation-warning.ts";
import type { ScoreStorage } from "../kernels/score-storage.ts";
import type { SessionOptions } from "./session-types.ts";

/**
 * What a device offers that the switches read, as plain data (no GPU object, no `Set` — it goes
 * through JSON as it is): read from a `GpuContext` with {@link deviceFacts}, or built by hand (a
 * test, a report on facts given elsewhere).
 *
 * NOTE: the facts measured at acquisition (the subgroup lane mapping, the known-answer run behind an
 * enabled `shader-f16`) exist only on an acquired device; facts built by hand can claim what no
 * device measured.
 */
export type DeviceFacts = {
  /** The features the device enabled (`GpuContext.features` — not those the adapter merely lists). */
  readonly features: readonly string[];
  /** The WGSL language features of the device's `navigator.gpu` (`GpuContext.wgslLanguageFeatures`). */
  readonly wgslLanguageFeatures: readonly string[];
  /**
   * Whether the device maps `local_invocation_index` linearly onto subgroups, as measured at
   * acquisition (`GpuContext.subgroupLanesLinear`).
   */
  readonly subgroupLanesLinear: boolean;
  /** The granted limits the switches read. */
  readonly limits: { readonly maxComputeWorkgroupStorageSize: number };
};

/** One switch: the key it is told once per device under, and what is told. */
export type DeviceSwitch = {
  /**
   * The once-per-device key: `"f16-without-shader-f16"` (f16 compute runs as f32),
   * `"attention-a8-untrusted"` (a8 attention runs as f32 after the attention canary's untrusted
   * verdict — Session construction only, see {@link deviceSwitches}) or `"a8-without-dp4a"` (the
   * int8 activations' integer dot product runs emulated).
   */
  readonly key: "f16-without-shader-f16" | "attention-a8-untrusted" | "a8-without-dp4a";
  /**
   * The options whose value this switch changes, in the order the warning names them; empty for
   * the a8 emulation, which keeps every value (the integer dot product runs another form).
   */
  readonly switched: readonly Extract<keyof SessionOptions, string>[];
  /** The warning: what runs instead, what it costs, and what makes it go away. */
  readonly message: string;
};

/** What {@link deviceSwitches} derives. */
export type DeviceSwitches = {
  /**
   * The options a Session on the device runs: `requested` itself when no option switches, else a
   * copy of its own enumerable fields with the switched values.
   */
  readonly options: SessionOptions;
  /** Every switch, in the order of the switch table; empty when nothing switches. */
  readonly switches: readonly DeviceSwitch[];
};

/** The key of the f16 compute switch (the once-per-device unit = "this device has no shader-f16"). */
const F16_WITHOUT_SHADER_F16_KEY = "f16-without-shader-f16" satisfies DeviceSwitch["key"];

/**
 * The key of the switch of a8 attention after an untrusted canary verdict (the once-per-device unit
 * = "this device's integer attention cannot be trusted").
 */
const ATTENTION_A8_UNTRUSTED_KEY = "attention-a8-untrusted" satisfies DeviceSwitch["key"];

/**
 * The facts {@link deviceSwitches} reads, from `gpu` (copies — the facts share no object with the
 * context; the feature lists sorted, so the same device gives the same data).
 */
export const deviceFacts = (gpu: GpuContext): DeviceFacts => ({
  features: [...gpu.features].toSorted(),
  wgslLanguageFeatures: [...gpu.wgslLanguageFeatures].toSorted(),
  subgroupLanesLinear: gpu.subgroupLanesLinear,
  limits: { maxComputeWorkgroupStorageSize: gpu.limits.maxComputeWorkgroupStorageSize },
});

/**
 * The facts in the shape the readers shared with a `GpuContext` take (`readAttentionDeviceFacts`,
 * `dp4aAvailable`, the a8 emulation warning): the feature lists as sets.
 */
export const deviceFactSets = (
  device: DeviceFacts,
): {
  readonly features: ReadonlySet<string>;
  readonly wgslLanguageFeatures: ReadonlySet<string>;
  readonly subgroupLanesLinear: boolean;
  readonly limits: { readonly maxComputeWorkgroupStorageSize: number };
} => ({
  features: new Set(device.features),
  wgslLanguageFeatures: new Set(device.wgslLanguageFeatures),
  subgroupLanesLinear: device.subgroupLanesLinear,
  limits: device.limits,
});

/**
 * The warning of the f16 compute switch, naming the options the Session requested as `"f16"`.
 *
 * The wording follows the a8 emulation warning (a8-emulation-warning.ts): what happened, what it
 * costs, and what makes it go away.
 */
const f16SwitchWarning = (requested: readonly string[]): string =>
  `@karume/runtime: this device does not enable the feature '${SHADER_F16_FEATURE}', so\n` +
  `  the f16 compute (${requested.join(" / ")}: "f16") runs as "f32".\n` +
  `The numbers are those of the f32 path (toward the reference, not those of f16 compute), and the speed and memory saving of f16 are lost.\n` +
  `To run f16 compute, acquire the device with acquireGpu({ shaderF16: true }) on an adapter that has the feature` +
  ` (a feature can only be requested when the device is created). Where the adapter lists it but its shader-f16 canary` +
  ` failed at acquisition (told then), shaderF16: true turns that miss into an error instead; f16 compute cannot run there.`;

/**
 * The settings that take attention off a8 in a form the option checks accept, for a request whose S
 * is stored as `scoreStorage` (omitted: `"f32"`): `"none"` is the online kernel, a8 only, so it
 * moves too, and S stored in f16 cannot be given with `attentionCompute: "f16"`
 * (`sessionOptionsViolation`).
 */
export const leaveA8AttentionAdvice = (scoreStorage: ScoreStorage | undefined): string => {
  if (scoreStorage === "none")
    return "set attentionCompute to 'f32' and attentionScoreStorage to 'f32'";
  if (scoreStorage === "f16") return "set attentionCompute to 'f32'";
  return "set attentionCompute to 'f32' or 'f16'";
};

/**
 * The warning of the a8 attention switch after the attention canary's untrusted verdict
 * (src/gpu/attention-dp4a-canary.ts), with the verdict's own line (where each arm missed), for a
 * request whose S is stored as `scoreStorage`.
 */
const untrustedAttentionWarning = (
  decision: AttentionI8a8Verdict,
  scoreStorage: ScoreStorage | undefined,
): string => {
  const scoreStorageNone = scoreStorage === "none";
  return (
    `@karume/runtime: the i8a8 canary of fused attention cannot trust this device's integer attention, so\n` +
    `  attentionCompute "a8" runs as "f32"${scoreStorageNone ? ' (and attentionScoreStorage "none" as "f32")' : ""}.\n` +
    `  ${formatAttentionI8a8Decision(decision)}\n` +
    `The numbers are those of the f32 attention (toward the reference), and the speed of a8 attention is lost` +
    `${scoreStorageNone ? " (S is stored again, in f32)" : ""}. Linear and conv3d a8 are not checked by this canary and keep their int8 path.\n` +
    `To choose the attention path yourself, and drop this warning, ${leaveA8AttentionAdvice(scoreStorage)}.`
  );
};

/**
 * The options a Session given `requested` runs on a device with `device`'s facts, and the switches
 * that made them (SPEC: docs/spec/numerics.md#what-a-device-switches):
 *
 * - `linearCompute` / `attentionCompute` `"f16"` without `shader-f16` enabled → `"f32"` (the f16
 *   kernels do not compile without it);
 * - `"a8"` on linear, conv3d or attention without the WGSL dp4a language feature → unchanged, the
 *   integer dot product runs emulated (identical numbers — the warning of a8-emulation-warning.ts,
 *   its key and text).
 *
 * Pure: it reads nothing but its arguments and checks nothing — a caller that needs the option
 * checks runs `sessionOptionsViolation` on `requested` first, as Session construction does.
 *
 * NOTE: the attention canary's untrusted verdict switches a8 attention too, but the verdict is not
 * a device fact: it is measured at the first Session with `attentionCompute: "a8"` on the device
 * (`decideAttentionI8a8Dot`, memoised per device), so only Session construction derives that row
 * ({@link applySessionDeviceSwitches}); this function does not report it.
 */
export const deviceSwitches = (requested: SessionOptions, device: DeviceFacts): DeviceSwitches =>
  deriveDeviceSwitches(requested, device, undefined);

/**
 * The rows of {@link deviceSwitches}, plus the attention canary's untrusted verdict when Session
 * construction has one: `attentionCompute: "a8"` → `"f32"`, with `attentionScoreStorage: "none"`
 * → `"f32"` (`"none"` is the online kernel, a8 only — the combination rule of
 * `sessionOptionsViolation`) and `"f16"` kept (S's storage does not depend on the integer dot
 * product).
 */
const deriveDeviceSwitches = (
  requested: SessionOptions,
  device: DeviceFacts,
  attentionCanary: AttentionI8a8Verdict | undefined,
): DeviceSwitches => {
  const switches: DeviceSwitch[] = [];
  const f16: Extract<keyof SessionOptions, string>[] = [];
  if (requested.linearCompute === "f16") f16.push("linearCompute");
  if (requested.attentionCompute === "f16") f16.push("attentionCompute");
  const switchesF16 = f16.length > 0 && !device.features.includes(SHADER_F16_FEATURE);
  if (switchesF16) {
    switches.push({
      key: F16_WITHOUT_SHADER_F16_KEY,
      switched: f16,
      message: f16SwitchWarning(f16),
    });
  }
  // Only the switched keys are written: a key the caller did not pass stays absent.
  const withoutF16: SessionOptions = switchesF16
    ? {
        ...requested,
        ...(requested.linearCompute === "f16" ? { linearCompute: "f32" } : {}),
        ...(requested.attentionCompute === "f16" ? { attentionCompute: "f32" } : {}),
      }
    : requested;
  const untrusted = attentionCanary?.branch === "untrusted" && withoutF16.attentionCompute === "a8";
  const scoreStorageNone = withoutF16.attentionScoreStorage === "none";
  if (untrusted) {
    switches.push({
      key: ATTENTION_A8_UNTRUSTED_KEY,
      switched: scoreStorageNone
        ? ["attentionCompute", "attentionScoreStorage"]
        : ["attentionCompute"],
      message: untrustedAttentionWarning(attentionCanary, withoutF16.attentionScoreStorage),
    });
  }
  const options: SessionOptions = untrusted
    ? {
        ...withoutF16,
        attentionCompute: "f32",
        ...(scoreStorageNone ? { attentionScoreStorage: "f32" } : {}),
      }
    : withoutF16;
  // Read on the options that run: a switch above never turns a value into "a8".
  const emulation = a8EmulationWarning(
    options.linearCompute ?? "f32",
    options.convCompute ?? "f32",
    options.attentionCompute ?? "f32",
    new Set(device.wgslLanguageFeatures),
  );
  if (emulation !== undefined) {
    switches.push({ key: A8_EMULATION_WARNING_KEY, switched: [], message: emulation });
  }
  return { options, switches };
};

/**
 * {@link deviceSwitches} on `gpu`'s facts, with each switch told through `gpu`'s once-per-device
 * warning channel (`console.warn` the first time a key is given on the device, silent afterwards).
 *
 * MUST: every caller that applies the switches on a device goes through here, so a switch is told
 * once per device whoever met it first. Session construction (`buildSessionState` in
 * session-build.ts) calls it before it derives anything from the options; an upper layer that
 * admits a load on a shared device calls it too, and the Session's call is then silent.
 */
export const applyDeviceSwitches = (gpu: GpuContext, requested: SessionOptions): DeviceSwitches =>
  applySessionDeviceSwitches(gpu, requested, undefined);

/**
 * {@link applyDeviceSwitches} with the attention canary's verdict, for Session construction (the one
 * caller that has one — the NOTE of {@link deviceSwitches}). The same rows and the same keys.
 */
export const applySessionDeviceSwitches = (
  gpu: GpuContext,
  requested: SessionOptions,
  attentionCanary: AttentionI8a8Verdict | undefined,
): DeviceSwitches => {
  const derived = deriveDeviceSwitches(requested, deviceFacts(gpu), attentionCanary);
  for (const { key, message } of derived.switches) gpu[RUNTIME_INTERNAL].warnOnce(key, message);
  return derived;
};
