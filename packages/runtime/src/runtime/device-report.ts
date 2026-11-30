/**
 * The device report: what a Session given some options on one graph runs on a device, as far as
 * the device decides it, read from the device's facts and the graph's declaration alone (no GPU,
 * no weight) — for a caller that asks before it loads (the per-preset query of `@karume/models`).
 *
 * Every part is a function Session construction and its recipe derivation call, on the same facts:
 * the options run are `deviceSwitches` (device-switches.ts); the attention seats are the
 * construction's own defaults (`executionKnobDefaults`); the route of each online attention is
 * `decideAttentionRoute` (attention-route.ts) over the graph's static attention sites
 * (`attentionSites` of option-applicability.ts), with the fallback's warning its own. Which device
 * features a value's kernels use where the device has them is read from the same functions on the
 * device's facts with the feature added or taken away, so this module keeps no table of its own.
 *
 * Not reported: the attention canary's verdict, a measurement at the first a8 Session on the device
 * (the report says whether the canary decides part of the Session's attention); the choices of the
 * geometry profile (forms of identical numbers, chosen from the adapter).
 *
 * NOTE: pure and device-free; facts built by hand can claim what no device measured (the NOTE of
 * `DeviceFacts`).
 *
 * SPEC: docs/spec/numerics.md#the-device-report
 */

import type { IrGraph } from "../format/ir.ts";
import { attentionCanaryRuns } from "../gpu/attention-dp4a-canary.ts";
import type { AttentionOnlineReduce } from "../kernels/attention-online-i8a8.ts";
import { DP4A_WGSL_FEATURE, dp4aAvailable } from "../kernels/linear-i8a8.ts";
import { a8EmulationWarning } from "./a8-emulation-warning.ts";
import {
  attentionOnlineFallbackWarning,
  type AttentionSeats,
  decideAttentionRoute,
  readAttentionDeviceFacts,
} from "./attention-route.ts";
import {
  type DeviceFacts,
  deviceFactSets,
  type DeviceSwitch,
  deviceSwitches,
} from "./device-switches.ts";
import { attentionSites, dimValues } from "./option-applicability.ts";
import { executionKnobDefaults } from "./session-options-check.ts";
import { I8A8_DOT, type SessionOptions } from "./session-types.ts";

/** How the device runs the online attentions of one head depth. */
export type OnlineAttentionRun = {
  /** The head depth D. */
  readonly depth: number;
  /** How many fused attentions of the graph run this way at this depth, at some binding. */
  readonly count: number;
  /**
   * What runs: the online kernel's subgroup form (`"sg32"`) or workgroup-memory form (`"wg"`) —
   * identical words — or, where the device holds neither form, the three dispatches of
   * `attentionCompute: "a8"` with S in f32 (`"three-dispatch"` — other numbers).
   */
  readonly runs: AttentionOnlineReduce | "three-dispatch";
  /**
   * The warning a Session on the device gives for the three dispatches, once per device (key
   * `"attention-online-fallback"`); present on that run only.
   */
  readonly message?: string;
};

/**
 * A device feature a value's kernels use where the device has it, running another form of the same
 * numbers without it.
 */
export type DeviceFeatureUse = {
  /**
   * `"subgroups"`: the online attention's subgroup form (the features `subgroups` and
   * `subgroup-size-control`, the WGSL language feature `subgroup_id` and the measured linear lane
   * mapping; the workgroup-memory form without them, or the three dispatches where that form does
   * not fit). `"packed_4x8_integer_dot_product"`: the WGSL dp4a built-in of the int8 activations'
   * dot product (emulated without it).
   */
  readonly feature: "subgroups" | typeof DP4A_WGSL_FEATURE;
  /** Whether the device has it. */
  readonly present: boolean;
};

/** What {@link deviceReport} says. */
export type DeviceReport = {
  /** The options the Session runs on the device (`deviceSwitches(options, device).options`). */
  readonly options: SessionOptions;
  /** The switches that made them, each with its once-per-device key and warning. */
  readonly switches: readonly DeviceSwitch[];
  /**
   * The graph's fused attentions that take the online kernel's shape under the options run, by
   * head depth and what runs, in the order of depth and then of run.
   */
  readonly onlineAttention: readonly OnlineAttentionRun[];
  /** The device features the Session's kernels use where the device has them. */
  readonly features: readonly DeviceFeatureUse[];
  /**
   * Whether the attention canary decides part of the Session's a8 attention: it runs at the first
   * Session with `attentionCompute: "a8"` on a device with dp4a, and its verdict (dp4a, the
   * emulation, or f32 where neither arm is trusted) is not part of this report.
   */
  readonly attentionCanary: boolean;
};

/** The order of the online attention's runs in a report. */
const RUN_ORDER: readonly OnlineAttentionRun["runs"][] = ["sg32", "wg", "three-dispatch"];

/**
 * The online attentions of `graph` under `seats` on a device with `device`'s facts, and whether
 * the subgroup form runs at one of them where the device has subgroups.
 */
const onlineAttentionOf = (
  graph: IrGraph,
  seats: AttentionSeats,
  device: DeviceFacts,
): { readonly runs: readonly OnlineAttentionRun[]; readonly subgroupForm: boolean } => {
  // The geometry profile's key-axis form changes no route's reduction form, so none is read.
  const facts = readAttentionDeviceFacts(deviceFactSets(device), {});
  const withSubgroups = { ...facts, subgroups: true };
  // `depth:run` → how many sites run so at that depth (each site counted once per pair).
  const counts = new Map<string, number>();
  const pairs = new Map<
    string,
    { readonly depth: number; readonly runs: OnlineAttentionRun["runs"] }
  >();
  let subgroupForm = false;
  for (const site of attentionSites(graph)) {
    if (site.form !== "fused") continue;
    const seen = new Set<string>();
    for (const depth of dimValues(site.depth)) {
      for (const cols of dimValues(site.cols)) {
        const decision = decideAttentionRoute(seats, depth, cols, facts);
        const runs =
          decision.route.online ??
          (decision.onlineFallback === "device" ? "three-dispatch" : undefined);
        if (runs === undefined) continue;
        if (
          !subgroupForm &&
          decideAttentionRoute(seats, depth, cols, withSubgroups).route.online === "sg32"
        ) {
          subgroupForm = true;
        }
        const pair = `${depth}:${runs}`;
        if (seen.has(pair)) continue;
        seen.add(pair);
        pairs.set(pair, { depth, runs });
        counts.set(pair, (counts.get(pair) ?? 0) + 1);
      }
    }
  }
  const runs = [...pairs]
    .map(([pair, { depth, runs: run }]) => ({
      depth,
      count: counts.get(pair) ?? 0,
      runs: run,
      ...(run === "three-dispatch"
        ? {
            message: attentionOnlineFallbackWarning(
              depth,
              facts,
              device.features.includes("subgroups"),
            ),
          }
        : {}),
    }))
    .toSorted((a, b) => a.depth - b.depth || RUN_ORDER.indexOf(a.runs) - RUN_ORDER.indexOf(b.runs));
  return { runs, subgroupForm };
};

/**
 * What a Session given `options` on `graph` runs on a device with `device`'s facts, as far as the
 * device decides it (SPEC: docs/spec/numerics.md#the-device-report): the options it runs and the
 * switches that made them, how each online attention runs, the device features its kernels use
 * where the device has them, and whether the attention canary decides part of its a8 attention.
 *
 * MUST: every part is read from the function Session construction or its recipe derivation calls
 * on the same facts (the module doc) — a report computed another way could say what a Session on
 * the device does not do. A Session's warnings are the report's within the spec's limits: once per
 * device and key (the online fallback's key does not tell depths apart), the online fallback at the
 * first run's recipe derivation, and an untrusted canary verdict's warning in place of the fallback.
 *
 * Pure: it reads only its arguments and checks nothing — a caller that needs the option checks runs
 * `sessionOptionsViolation` on `options` first, as Session construction does.
 */
export const deviceReport = (
  graph: IrGraph,
  options: SessionOptions,
  device: DeviceFacts,
): DeviceReport => {
  const { options: running, switches } = deviceSwitches(options, device);
  const knobs = executionKnobDefaults(running);
  const online = onlineAttentionOf(graph, knobs, device);
  // The emulation row's own reading of whether a value takes the int8 dot product: it would warn
  // on a device without the built-in.
  const int8 =
    a8EmulationWarning(
      knobs.linearCompute,
      knobs.convCompute,
      knobs.attentionCompute,
      new Set(),
    ) !== undefined;
  const sets = deviceFactSets(device);
  const dp4a = dp4aAvailable(sets.wgslLanguageFeatures);
  const features: DeviceFeatureUse[] = [
    ...(online.subgroupForm
      ? [{ feature: "subgroups", present: readAttentionDeviceFacts(sets, {}).subgroups } as const]
      : []),
    ...(int8 ? [{ feature: DP4A_WGSL_FEATURE, present: dp4a } as const] : []),
  ];
  return {
    options: running,
    switches,
    onlineAttention: online.runs,
    features,
    // Session construction asks on the requested attention compute (no switch makes a value "a8").
    attentionCanary: attentionCanaryRuns(
      options[I8A8_DOT],
      executionKnobDefaults(options).attentionCompute,
      dp4a,
    ),
  };
};
