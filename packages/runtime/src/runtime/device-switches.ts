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
 * once.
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

import { type GpuContext, RUNTIME_INTERNAL, SHADER_F16_FEATURE } from "../gpu/device.ts";
import { A8_EMULATION_WARNING_KEY, a8EmulationWarning } from "./a8-emulation-warning.ts";
import type { SessionOptions } from "./session-types.ts";

/**
 * What a device offers that the switches read, as plain data (no GPU object): read from a
 * `GpuContext` with {@link deviceFacts}, or built by hand (a test, a report on facts given
 * elsewhere).
 *
 * NOTE: the facts measured at acquisition (the subgroup lane mapping, the known-answer run behind an
 * enabled `shader-f16`) exist only on an acquired device; facts built by hand can claim what no
 * device measured.
 */
export type DeviceFacts = {
  /** The features the device enabled (`GpuContext.features` — not those the adapter merely lists). */
  readonly features: ReadonlySet<string>;
  /** The WGSL language features of the device's `navigator.gpu` (`GpuContext.wgslLanguageFeatures`). */
  readonly wgslLanguageFeatures: ReadonlySet<string>;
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
   * The once-per-device key: `"f16-without-shader-f16"` (f16 compute runs as f32) or
   * `"a8-without-dp4a"` (the int8 activations' integer dot product runs emulated).
   */
  readonly key: "f16-without-shader-f16" | "a8-without-dp4a";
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
export const F16_WITHOUT_SHADER_F16_KEY = "f16-without-shader-f16" satisfies DeviceSwitch["key"];

/**
 * The facts {@link deviceSwitches} reads, from `gpu` (copies — the facts share no object with the
 * context).
 */
export const deviceFacts = (gpu: GpuContext): DeviceFacts => ({
  features: new Set(gpu.features),
  wgslLanguageFeatures: new Set(gpu.wgslLanguageFeatures),
  subgroupLanesLinear: gpu.subgroupLanesLinear,
  limits: { maxComputeWorkgroupStorageSize: gpu.limits.maxComputeWorkgroupStorageSize },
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
  ` (a feature can only be requested when the device is created).`;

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
 */
export const deviceSwitches = (requested: SessionOptions, device: DeviceFacts): DeviceSwitches => {
  const switches: DeviceSwitch[] = [];
  const f16 = [
    ...(requested.linearCompute === "f16" ? ["linearCompute"] : []),
    ...(requested.attentionCompute === "f16" ? ["attentionCompute"] : []),
  ];
  const switchesF16 = f16.length > 0 && !device.features.has(SHADER_F16_FEATURE);
  if (switchesF16) {
    switches.push({ key: F16_WITHOUT_SHADER_F16_KEY, message: f16SwitchWarning(f16) });
  }
  const options: SessionOptions = switchesF16
    ? {
        ...requested,
        linearCompute: requested.linearCompute === "f16" ? "f32" : requested.linearCompute,
        attentionCompute: requested.attentionCompute === "f16" ? "f32" : requested.attentionCompute,
      }
    : requested;
  // Read on the options that run: a switch above never turns a value into "a8".
  const emulation = a8EmulationWarning(
    options.linearCompute ?? "f32",
    options.convCompute ?? "f32",
    options.attentionCompute ?? "f32",
    device.wgslLanguageFeatures,
  );
  if (emulation !== undefined) {
    switches.push({ key: A8_EMULATION_WARNING_KEY, message: emulation });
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
export const applyDeviceSwitches = (gpu: GpuContext, requested: SessionOptions): DeviceSwitches => {
  const derived = deviceSwitches(requested, deviceFacts(gpu));
  for (const { key, message } of derived.switches) gpu[RUNTIME_INTERNAL].warnOnce(key, message);
  return derived;
};
