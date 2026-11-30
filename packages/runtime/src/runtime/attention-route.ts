/**
 * **Route decision** of fused attention (requested options × shape → the route each stage actually
 * runs) — the single source of truth for that decision.
 *
 * a8 (`attentionCompute`) and s16 (`attentionScoreStorage`) fall back silently to the f32 route only
 * for the stages whose shape conditions are not met (ADR 0030 decision 5 / ADR 0058 decision 3).
 * The online kernel (`attentionScoreStorage: "none"` — ADR 0132) falls back to the three dispatches
 * of a8 with S in f32 when the shape or the device does not admit it; {@link decideAttentionRoute}
 * says which of the two, and Session construction's recipe derivation alone tells the device's
 * fallback, once per device (SPEC: docs/spec/numerics.md#the-online-attention-without-room-for-it).
 * Recipe derivation (`buildAttention` in recipe-builders/attention.ts) and the tests that run a
 * family's acceptance set call the **same function** — writing the decision twice lets one copy move
 * alone, and "eligible in the tests, fallen back at run time" happens silently.
 *
 * NOTE: the `export` is for recipe derivation and the tests (not part of the public surface of
 * mod.ts — ADR 0008).
 */

import { attentionPvI8a8Eligible, attentionQkI8a8Eligible } from "../kernels/attention-i8a8.ts";
import {
  type AttentionOnlineKeyWords,
  type AttentionOnlineReduce,
  attentionOnlineI8a8Eligible,
  attentionOnlineI8a8WorkgroupStorageBytes,
  attentionOnlineKeyWords,
} from "../kernels/attention-online-i8a8.ts";
import type { GeometryProfile } from "../kernels/geometry-profile.ts";
import {
  attentionScoreUsesF16,
  type MaterialisedScoreStorage,
  type ScoreStorage,
} from "../kernels/score-storage.ts";
import type { ComputePrecision } from "./session-types.ts";

/** Route of a stage (①QK / ③PV). `dense` is the f32 / f16 GEMM skeleton (`attentionCompute` f32 / f16). */
export type AttentionStageRoute = "i8a8" | "dense";

/**
 * The routes one fused attention actually runs: either the three dispatches (② row statistics always
 * compute in f32; only the storage form of S moves) or the online kernel (`online` set — S is never
 * stored, ①③ are its i8a8 quantisation; ADR 0132). `online` doubles as the discriminant, so `score`
 * of the three-dispatch form can never be `"none"`.
 */
export type AttentionRoute =
  | {
      readonly qk: AttentionStageRoute;
      readonly pv: AttentionStageRoute;
      readonly score: MaterialisedScoreStorage;
      readonly online?: undefined;
    }
  | {
      readonly qk: "i8a8";
      readonly pv: "i8a8";
      readonly score: "none";
      /** The reduction form of the online kernel (bit-identical either way — ADR 0132 decision 5). */
      readonly online: AttentionOnlineReduce;
      /**
       * The key-axis form of the quantised Vᵀ (bit-identical in every form — ADR 0132 addendum
       * 2026-11-12): the device facts' {@link AttentionDeviceFacts.onlineKeyWords} where the profile
       * chose one, otherwise the form `attentionOnlineKeyWords` gives N.
       * MUST: the Vᵀ producer, the kernel's key and WGSL, its uniform and the size of the quantised
       * Vᵀ (`attentionI8a8TempBytes`) all take it from here — a row length two of them disagree on
       * reads the wrong words without an exception.
       */
      readonly keyWords: AttentionOnlineKeyWords;
    };

/**
 * The device facts the online kernel's route needs (ADR 0132 decision 5). Fixed once per Session
 * (session-build.ts) and passed explicitly to the estimate (`EstimateOptions.attentionDevice`).
 */
export type AttentionDeviceFacts = {
  /** `subgroups` and `subgroup-size-control` enabled on the device and WGSL `subgroup_id` present. */
  readonly subgroups: boolean;
  /** The device's granted `maxComputeWorkgroupStorageSize`. */
  readonly maxComputeWorkgroupStorageSize: number;
  /**
   * The key-axis form the device's geometry profile chose for the online kernel's Vᵀ
   * (`GeometryProfile.attentionOnline` — ADR 0132 addendum 2026-11-12); absent = the form N gives.
   * NOTE: facts built by hand rather than read with `attentionDeviceFacts(gpu)` lack it, so on a
   * device whose profile chooses `tiled` an estimate given them sizes the quantised Vᵀ in N's form
   * — up to 15 words per Vᵀ row short.
   */
  readonly onlineKeyWords?: "tiled";
};

/**
 * Reads {@link AttentionDeviceFacts} from a device context and the geometry profile its Session runs
 * with (structural parameters so that this module stays free of GPU imports — the estimate imports
 * it; the public `attentionDeviceFacts(gpu)` of attention-device.ts passes the profile
 * `sessionGeometryProfile` selects).
 * MUST: the subgroup fact is the three conditions the `sg32` form compiles under (the features the
 * device **enabled**, not those the adapter merely advertises — the same reading as the
 * `rmsNormReduce: "subgroup32"` check of session-build.ts) **and** the measured linear lane
 * mapping (`GpuContext.subgroupLanesLinear` — the form addresses its tiles by
 * `local_invocation_index`, ADR 0132 decision 5).
 * MUST: the key-axis form is the profile's own field; a profile without it adds nothing, so the
 * facts (and every route, key and estimate) are those of before the field.
 */
export const readAttentionDeviceFacts = (
  gpu: {
    readonly features: ReadonlySet<string>;
    readonly wgslLanguageFeatures: ReadonlySet<string>;
    readonly subgroupLanesLinear: boolean;
    readonly limits: { readonly maxComputeWorkgroupStorageSize: number };
  },
  profile: Pick<GeometryProfile, "attentionOnline">,
): AttentionDeviceFacts => ({
  subgroups:
    gpu.features.has("subgroups") &&
    gpu.features.has("subgroup-size-control") &&
    gpu.wgslLanguageFeatures.has("subgroup_id") &&
    gpu.subgroupLanesLinear,
  maxComputeWorkgroupStorageSize: gpu.limits.maxComputeWorkgroupStorageSize,
  ...(profile.attentionOnline === undefined
    ? {}
    : { onlineKeyWords: profile.attentionOnline.keyWords }),
});

/** The options that decide the route (the Session's resolved values — filling omitted values is session-build.ts's job). */
export type AttentionSeats = {
  readonly attentionCompute: ComputePrecision;
  readonly attentionScoreStorage: ScoreStorage;
};

/** The online kernel's reduction form the device holds (`undefined` = neither fits — the route falls back). */
const onlineReduce = (
  depth: number,
  device: AttentionDeviceFacts,
): AttentionOnlineReduce | undefined => {
  const fits = (reduce: AttentionOnlineReduce): boolean =>
    attentionOnlineI8a8WorkgroupStorageBytes(depth, reduce) <=
    device.maxComputeWorkgroupStorageSize;
  if (device.subgroups && fits("sg32")) return "sg32";
  return fits("wg") ? "wg" : undefined;
};

/**
 * Why an attention whose seats ask for the online kernel (`attentionCompute: "a8"` ×
 * `attentionScoreStorage: "none"`) runs the three dispatches instead: `"shape"` = the kernel does
 * not take the shape (`attentionOnlineI8a8Eligible` — the input decides, a silent shape fallback);
 * `"device"` = it takes the shape and the device holds neither of its reduction forms (the device
 * decides — rule (iii) of the device-driven choices, ADR 0147 decision 8: told once per device).
 */
export type AttentionOnlineFallback = "shape" | "device";

/** What {@link decideAttentionRoute} decides: the route, and why the online kernel did not run. */
export type AttentionRouteDecision = {
  readonly route: AttentionRoute;
  /**
   * Present only when the seats ask for the online kernel and the route is the three dispatches.
   * MUST: `wg` replacing `sg32` is not a fallback — the two forms give identical words and show only
   * in the pipeline key (`:sg32` / `:wg`).
   */
  readonly onlineFallback?: AttentionOnlineFallback;
};

/**
 * {@link attentionRoute}, with the reason the online kernel did not run where the seats ask for it.
 * The one decision: {@link attentionRoute} is its route.
 */
export const decideAttentionRoute = (
  seats: AttentionSeats,
  depth: number,
  cols: number,
  device: AttentionDeviceFacts,
): AttentionRouteDecision => {
  const i8a8 = seats.attentionCompute === "a8";
  const asksOnline = seats.attentionScoreStorage === "none" && i8a8;
  const eligible = asksOnline && attentionOnlineI8a8Eligible(depth, cols);
  const online = eligible ? onlineReduce(depth, device) : undefined;
  if (online !== undefined) {
    const keyWords = device.onlineKeyWords ?? attentionOnlineKeyWords(cols);
    return { route: { qk: "i8a8", pv: "i8a8", score: "none", online, keyWords } };
  }
  const route: AttentionRoute = {
    qk: i8a8 && attentionQkI8a8Eligible(depth) ? "i8a8" : "dense",
    pv: i8a8 && attentionPvI8a8Eligible(cols) ? "i8a8" : "dense",
    score:
      seats.attentionScoreStorage === "f16" && attentionScoreUsesF16(depth, cols) ? "f16" : "f32",
  };
  if (!asksOnline) return { route };
  return { route, onlineFallback: eligible ? "device" : "shape" };
};

/**
 * Decides, from the requested options and the shape (`depth` = D, `cols` = key length N), the route
 * each stage actually runs (the route of {@link decideAttentionRoute}).
 *
 * - i8a8: MUST: eligibility is decided **independently per stage**. ① packs q / k along D and ③
 *   packs P̃ / Vᵀ along N, so the conditions differ too (shapes that meet neither and shapes that
 *   meet only one both exist).
 * - Storage form of S: `pack2x16float` holds 2 elements per word, so only shapes where the writer
 *   ①QK takes the v4 route (`D % 4 == 0 && N % 4 == 0`) are eligible. MUST: the storage form of S
 *   switches in all 3 kernels (①②③) **at once** — writer and readers must agree, so mixing per
 *   stage cannot happen (a separate matter from the per-stage independence of i8a8: whether ① is
 *   i8a8 or f32, the storage form of S is decided as one).
 * - Online kernel (`attentionScoreStorage: "none"` × `attentionCompute: "a8"` — ADR 0132): chosen
 *   when the shape is eligible (`D ∈ {64, 128}`, any `N ≥ 1` — `N % 4 != 0` runs with a padded Vᵀ,
 *   ADR 0132 addendum 2026-10-27, while ③PV's i8a8 above keeps `N % 4 == 0`) and the device
 *   holds one of its reduction forms — `sg32` when the device has subgroups and its tiles fit,
 *   otherwise `wg` when the workgroup-storage limit holds its scratch too. Otherwise the route falls
 *   back to the three dispatches of a8 with S in f32 (never `"none"` — the three kernels cannot
 *   store it). The online route also carries its Vᵀ key-axis form (`keyWords`): the profile's
 *   choice in the device facts, else N's own.
 *
 * MUST: the rejections of mask × a8, band × a8 and GQA × a8 look at the **requested mode**
 * (`attentionCompute === "a8"`), not at this return value (the MUST of buildAttention — looking at
 * the value after eligibility lets exactly the shapes that fall back slip past the rejection).
 */
export const attentionRoute = (
  seats: AttentionSeats,
  depth: number,
  cols: number,
  device: AttentionDeviceFacts,
): AttentionRoute => decideAttentionRoute(seats, depth, cols, device).route;

/**
 * The once-per-device key of the online attention's device fallback (the unit = "this device holds
 * neither form of the online kernel at a depth it takes").
 */
export const ATTENTION_ONLINE_FALLBACK_KEY = "attention-online-fallback";

/**
 * The warning of an online attention that runs the three dispatches because the device holds
 * neither reduction form at head depth `depth` (an {@link AttentionRouteDecision} with
 * `onlineFallback: "device"`). The wording follows the device switches' warnings
 * (device-switches.ts): what runs instead, what it costs, and what makes it go away — the way to
 * the subgroup form only where the device's limit holds that form's tiles and re-acquiring can add
 * subgroups: `subgroupsEnabled` is whether the device enabled the `subgroups` feature. A device
 * that enabled it and still has no usable subgroups (no WGSL `subgroup_id`, or lanes not mapped
 * linearly — {@link readAttentionDeviceFacts}) gains nothing from acquiring again.
 */
export const attentionOnlineFallbackWarning = (
  depth: number,
  device: AttentionDeviceFacts,
  subgroupsEnabled: boolean,
): string => {
  const subgroupBytes = attentionOnlineI8a8WorkgroupStorageBytes(depth, "sg32");
  const limit = device.maxComputeWorkgroupStorageSize;
  return (
    `@karume/runtime: this device holds neither form of the online attention (attentionScoreStorage "none") at head depth ${depth}, so\n` +
    `  that attention runs the three dispatches of attentionCompute "a8", with S stored in f32.\n` +
    `  The subgroup form needs ${subgroupBytes} B of workgroup storage` +
    `${device.subgroups ? "" : " and usable 32-lane subgroups, which this device does not have"},` +
    ` the workgroup-memory form ${attentionOnlineI8a8WorkgroupStorageBytes(depth, "wg")} B; the device grants ${limit} B.\n` +
    `The numbers are those of the three-dispatch a8 attention, not the online kernel's, and S takes memory again.\n` +
    (!subgroupsEnabled && !device.subgroups && subgroupBytes <= limit
      ? `To run the online kernel, acquire the device with acquireGpu({ subgroups: "available" }) on an adapter that has subgroups.\n`
      : "") +
    `To choose the three dispatches yourself, and drop this warning, set attentionScoreStorage to 'f32'.`
  );
};

/**
 * The device facts to pass to {@link attentionRoute} on a seat whose route never reads them: a device
 * with neither subgroups nor workgroup storage.
 *
 * MUST: only on a seat other than `attentionCompute` `"a8"` × `attentionScoreStorage` `"none"`.
 * `attentionRoute` reads the device facts only on that seat (to choose the online kernel's reduction
 * form), so elsewhere this stand-in cannot change the route. On that seat the route depends on the
 * device, so a caller without the real facts fails loudly instead of passing this.
 */
export const UNREAD_ATTENTION_DEVICE: AttentionDeviceFacts = {
  subgroups: false,
  maxComputeWorkgroupStorageSize: 0,
};
