/**
 * The route decision of fused attention (src/runtime/attention-route.ts) — the seats' request ×
 * the shape → the actual route per stage. No GPU needed. The spelling of the conditions (① is
 * `D % 4`, ③ is `N % 4`, f16 storage of S needs both) is canonical in ADR 0030 decision 5 / the doc
 * of score-storage.ts; this file pins that spec from the outside.
 */

import { assert, assertEquals } from "@std/assert";
import { describe, it } from "vite-plus/test";
import {
  type AttentionDeviceFacts,
  attentionOnlineFallbackWarning,
  attentionRoute,
  type AttentionSeats,
  decideAttentionRoute,
  readAttentionDeviceFacts,
} from "../src/runtime/attention-route.ts";

const A8_S16: AttentionSeats = { attentionCompute: "a8", attentionScoreStorage: "f16" };
/** The device facts for the seats that never read them (every seat but `"none"`). */
const DEVICE: AttentionDeviceFacts = { subgroups: true, maxComputeWorkgroupStorageSize: 32768 };

describe("attentionRoute: an a8 + s16 request", () => {
  it("when D and N are both multiples of 4, ①③ are i8a8 and S is stored as f16 (as declared)", () => {
    assertEquals(attentionRoute(A8_S16, 128, 4096, DEVICE), {
      qk: "i8a8",
      pv: "i8a8",
      score: "f16",
    });
  });

  it("N % 4 != 0 drops only ③PV and the S storage to f32; ①QK stays i8a8 (each stage is independent)", () => {
    for (const cols of [1089, 1122, 3969]) {
      assertEquals(
        attentionRoute(A8_S16, 128, cols, DEVICE),
        { qk: "i8a8", pv: "dense", score: "f32" },
        `N=${cols}`,
      );
    }
  });

  it("D % 4 != 0 drops only ①QK and the S storage; ③PV stays i8a8", () => {
    assertEquals(attentionRoute(A8_S16, 66, 512, DEVICE), {
      qk: "dense",
      pv: "i8a8",
      score: "f32",
    });
  });

  it("at every point of a small D·N grid, ① depends only on D % 4, ③ on N % 4 and S on both", () => {
    for (let depth = 1; depth <= 12; depth++) {
      for (let cols = 1; cols <= 12; cols++) {
        const qkOk = depth % 4 === 0;
        const pvOk = cols % 4 === 0;
        assertEquals(
          attentionRoute(A8_S16, depth, cols, DEVICE),
          {
            qk: qkOk ? "i8a8" : "dense",
            pv: pvOk ? "i8a8" : "dense",
            score: qkOk && pvOk ? "f16" : "f32",
          },
          `D=${depth} N=${cols}`,
        );
      }
    }
  });
});

describe("attentionRoute: seats that do not request a8 / s16", () => {
  it("f32 / f16 compute runs ①③ dense even at eligible shapes (i8a8 only when requested)", () => {
    for (const attentionCompute of ["f32", "f16"] as const) {
      assertEquals(
        attentionRoute({ attentionCompute, attentionScoreStorage: "f32" }, 128, 4096, DEVICE),
        { qk: "dense", pv: "dense", score: "f32" },
        attentionCompute,
      );
    }
  });

  it("an s16-only request keeps ①③ dense and stores only S as f16 (the two axes are orthogonal)", () => {
    assertEquals(
      attentionRoute({ attentionCompute: "f32", attentionScoreStorage: "f16" }, 128, 512, DEVICE),
      { qk: "dense", pv: "dense", score: "f16" },
    );
  });

  it("an a8-only request keeps S stored as f32 (with N % 4 != 0 only ③ drops)", () => {
    const seats: AttentionSeats = { attentionCompute: "a8", attentionScoreStorage: "f32" };
    assertEquals(attentionRoute(seats, 128, 4096, DEVICE), {
      qk: "i8a8",
      pv: "i8a8",
      score: "f32",
    });
    assertEquals(attentionRoute(seats, 128, 1089, DEVICE), {
      qk: "i8a8",
      pv: "dense",
      score: "f32",
    });
  });
});

describe("attentionRoute: the online kernel (attentionScoreStorage 'none' — ADR 0132)", () => {
  const A8_NONE: AttentionSeats = { attentionCompute: "a8", attentionScoreStorage: "none" };
  /** Dawn / Vulkan class: subgroups and 48 KiB of workgroup storage. */
  const SUBGROUPS_48K: AttentionDeviceFacts = {
    subgroups: true,
    maxComputeWorkgroupStorageSize: 49152,
  };
  /** A device without subgroups that still holds the workgroup-memory form (D = 128 needs 35,328 B). */
  const PORTABLE_48K: AttentionDeviceFacts = {
    subgroups: false,
    maxComputeWorkgroupStorageSize: 49152,
  };
  /** The WebGPU core default (16 KiB) without subgroups: neither form fits at D = 128. */
  const CORE_16K: AttentionDeviceFacts = {
    subgroups: false,
    maxComputeWorkgroupStorageSize: 16384,
  };
  /** The falls-back route: the three dispatches of a8 with S in f32 (never "none"). */
  const FALLBACK = { qk: "i8a8", pv: "i8a8", score: "f32" } as const;

  it("picks the subgroup form on a device with subgroups and the workgroup-memory form without", () => {
    for (const depth of [64, 128]) {
      assertEquals(
        attentionRoute(A8_NONE, depth, 27280, SUBGROUPS_48K),
        { qk: "i8a8", pv: "i8a8", score: "none", online: "sg32", keyWords: "whole" },
        `D=${depth}`,
      );
      assertEquals(
        attentionRoute(A8_NONE, depth, 512, PORTABLE_48K),
        { qk: "i8a8", pv: "i8a8", score: "none", online: "wg", keyWords: "whole" },
        `D=${depth}`,
      );
    }
  });

  it("decides the form from the workgroup-storage limit at its boundary (D = 128: sg32 31,232 B, wg 35,328 B)", () => {
    // Without subgroups, one byte below the workgroup-memory form: the three dispatches.
    // ((64·9 + 64·9 + 16·33 + 16·17) vec4 = 7,808 words, plus 64·16 words of scratch = 8,832 words
    // — the kernel test's arithmetic.)
    assertEquals(
      attentionRoute(A8_NONE, 128, 512, {
        subgroups: false,
        maxComputeWorkgroupStorageSize: 35327,
      }),
      FALLBACK,
    );
    assertEquals(
      attentionRoute(A8_NONE, 128, 512, {
        subgroups: false,
        maxComputeWorkgroupStorageSize: 35328,
      }),
      { qk: "i8a8", pv: "i8a8", score: "none", online: "wg", keyWords: "whole" },
    );
    // With subgroups the scratch is not needed: 32 KiB holds the subgroup form, 31,231 B does not.
    assertEquals(
      attentionRoute(A8_NONE, 128, 512, { subgroups: true, maxComputeWorkgroupStorageSize: 31231 }),
      FALLBACK,
    );
    assertEquals(
      attentionRoute(A8_NONE, 128, 512, { subgroups: true, maxComputeWorkgroupStorageSize: 31232 }),
      { qk: "i8a8", pv: "i8a8", score: "none", online: "sg32", keyWords: "whole" },
    );
    assertEquals(
      attentionRoute(A8_NONE, 128, 512, { subgroups: true, maxComputeWorkgroupStorageSize: 32768 }),
      { qk: "i8a8", pv: "i8a8", score: "none", online: "sg32", keyWords: "whole" },
    );
    // Subgroups but a limit below the subgroup form's tiles: no form fits.
    assertEquals(attentionRoute(A8_NONE, 128, 512, { ...CORE_16K, subgroups: true }), FALLBACK);
  });

  it("falls back to the three a8 dispatches with S in f32 for ineligible shapes and devices", () => {
    // D = 96 (D % 64 != 0) and D = 256 (above the generator's maximum)
    assertEquals(attentionRoute(A8_NONE, 96, 512, SUBGROUPS_48K), FALLBACK);
    assertEquals(attentionRoute(A8_NONE, 256, 512, SUBGROUPS_48K), FALLBACK);
    // A 16 KiB device without subgroups
    assertEquals(attentionRoute(A8_NONE, 128, 512, CORE_16K), FALLBACK);
  });

  it("runs N % 4 != 0 on the online kernel (padded Vᵀ — ADR 0132 addendum 2026-10-27); the three-dispatch seats keep ③PV's N % 4", () => {
    // Before the addendum these shapes fell back to { qk: i8a8, pv: dense, score: f32 }.
    for (const cols of [65, 203, 1089, 4106]) {
      assertEquals(
        attentionRoute(A8_NONE, 128, cols, SUBGROUPS_48K),
        { qk: "i8a8", pv: "i8a8", score: "none", online: "sg32", keyWords: "padded" },
        `N=${cols}`,
      );
      assertEquals(
        attentionRoute(A8_NONE, 64, cols, PORTABLE_48K),
        { qk: "i8a8", pv: "i8a8", score: "none", online: "wg", keyWords: "padded" },
        `N=${cols}`,
      );
      // Only the online kernel learned the key valid length: a8 + s16 (Anima's preset) still runs
      // ③PV and S in f32 at these shapes.
      assertEquals(
        attentionRoute({ attentionCompute: "a8", attentionScoreStorage: "f16" }, 128, cols, DEVICE),
        { qk: "i8a8", pv: "dense", score: "f32" },
        `a8 + s16 N=${cols}`,
      );
    }
    // A device that holds neither form falls back as for N % 4 == 0 — ③PV then drops to dense
    assertEquals(attentionRoute(A8_NONE, 128, 1089, CORE_16K), {
      qk: "i8a8",
      pv: "dense",
      score: "f32",
    });
  });

  it("takes the profile's key-axis form from the device facts at every N, and N's own form without it (ADR 0132 addendum 2026-11-12)", () => {
    const tiled = (device: AttentionDeviceFacts): AttentionDeviceFacts => ({
      ...device,
      onlineKeyWords: "tiled",
    });
    for (const cols of [8, 64, 65, 203, 512, 4159, 27280]) {
      const own = cols % 4 === 0 ? "whole" : "padded";
      for (const [device, online] of [
        [SUBGROUPS_48K, "sg32"],
        [PORTABLE_48K, "wg"],
      ] as const) {
        assertEquals(
          attentionRoute(A8_NONE, 128, cols, device),
          { qk: "i8a8", pv: "i8a8", score: "none", online, keyWords: own },
          `N=${cols} ${online}`,
        );
        assertEquals(
          attentionRoute(A8_NONE, 128, cols, tiled(device)),
          { qk: "i8a8", pv: "i8a8", score: "none", online, keyWords: "tiled" },
          `N=${cols} ${online} tiled`,
        );
      }
    }
  });

  it("leaves every route off the online kernel unchanged when the facts carry a key-axis form (the form is the online route's alone)", () => {
    const tiled: AttentionDeviceFacts = { ...SUBGROUPS_48K, onlineKeyWords: "tiled" };
    // An ineligible depth, a device without either form, and the three-dispatch seats
    assertEquals(attentionRoute(A8_NONE, 96, 512, tiled), FALLBACK);
    assertEquals(
      attentionRoute(A8_NONE, 128, 512, { ...CORE_16K, onlineKeyWords: "tiled" }),
      FALLBACK,
    );
    for (const cols of [512, 203]) {
      assertEquals(
        attentionRoute(A8_S16, 128, cols, tiled),
        attentionRoute(A8_S16, 128, cols, SUBGROUPS_48K),
        `a8 + s16 N=${cols}`,
      );
    }
  });

  it("never returns 'none' without attentionCompute 'a8' (the option check rejects it earlier)", () => {
    for (const attentionCompute of ["f32", "f16"] as const) {
      assertEquals(
        attentionRoute(
          { attentionCompute, attentionScoreStorage: "none" },
          128,
          512,
          SUBGROUPS_48K,
        ),
        { qk: "dense", pv: "dense", score: "f32" },
        attentionCompute,
      );
    }
  });

  it("reads the device facts from the features the device enabled, the measured lane mapping and its granted limit", () => {
    const limits = { maxComputeWorkgroupStorageSize: 49152 };
    const all = new Set(["subgroups", "subgroup-size-control"]);
    const language = new Set(["subgroup_id"]);
    const gpu = {
      features: all,
      wgslLanguageFeatures: language,
      subgroupLanesLinear: true,
      limits,
    };
    assertEquals(readAttentionDeviceFacts(gpu, {}), {
      subgroups: true,
      maxComputeWorkgroupStorageSize: 49152,
    });
    // The profile's key-axis form joins the facts; a profile without it adds nothing
    assertEquals(readAttentionDeviceFacts(gpu, { attentionOnline: { keyWords: "tiled" } }), {
      subgroups: true,
      maxComputeWorkgroupStorageSize: 49152,
      onlineKeyWords: "tiled",
    });
    for (const [features, wgsl, linear] of [
      [new Set(["subgroups"]), language, true],
      [new Set(["subgroup-size-control"]), language, true],
      [all, new Set<string>(), true],
      // The features alone are not enough: the sg32 form addresses its tiles by the thread index
      // and needs the measured linear lane mapping (ADR 0132 decision 5).
      [all, language, false],
    ] as const) {
      assertEquals(
        readAttentionDeviceFacts(
          { features, wgslLanguageFeatures: wgsl, subgroupLanesLinear: linear, limits },
          {},
        ).subgroups,
        false,
      );
    }
  });
});

describe("decideAttentionRoute: why an online request runs the three dispatches (ADR 0147 decision 8)", () => {
  const A8_NONE: AttentionSeats = { attentionCompute: "a8", attentionScoreStorage: "none" };
  /** A 32 KiB device without subgroups (D3D12 / Metal outside Chrome): at D = 128 neither form fits. */
  const PORTABLE_32K: AttentionDeviceFacts = {
    subgroups: false,
    maxComputeWorkgroupStorageSize: 32768,
  };
  const SUBGROUPS_48K: AttentionDeviceFacts = {
    subgroups: true,
    maxComputeWorkgroupStorageSize: 49152,
  };
  const PORTABLE_48K: AttentionDeviceFacts = {
    subgroups: false,
    maxComputeWorkgroupStorageSize: 49152,
  };

  it("names the device when the kernel takes the shape and neither form fits (D = 128 on 32 KiB without subgroups)", () => {
    assertEquals(decideAttentionRoute(A8_NONE, 128, 512, PORTABLE_32K), {
      route: { qk: "i8a8", pv: "i8a8", score: "f32" },
      onlineFallback: "device",
    });
    // N % 4 != 0: the three dispatches drop ③PV to dense as well; the reason is still the device
    assertEquals(decideAttentionRoute(A8_NONE, 128, 1089, PORTABLE_32K), {
      route: { qk: "i8a8", pv: "dense", score: "f32" },
      onlineFallback: "device",
    });
    // With subgroups, a limit below the subgroup form's 31,232 B holds neither form either
    assertEquals(
      decideAttentionRoute(A8_NONE, 128, 512, {
        subgroups: true,
        maxComputeWorkgroupStorageSize: 31231,
      }).onlineFallback,
      "device",
    );
  });

  it("names the shape when the kernel does not take the depth, whatever the device holds", () => {
    for (const depth of [32, 66, 96, 192, 256]) {
      for (const device of [SUBGROUPS_48K, PORTABLE_48K, PORTABLE_32K]) {
        assertEquals(
          decideAttentionRoute(A8_NONE, depth, 512, device).onlineFallback,
          "shape",
          `D=${depth} ${JSON.stringify(device)}`,
        );
      }
    }
  });

  it("gives no reason where the online kernel runs, in either form (wg in place of sg32 is not a fallback)", () => {
    const sg32 = decideAttentionRoute(A8_NONE, 128, 512, SUBGROUPS_48K);
    assertEquals(sg32.route.online, "sg32");
    assert(!("onlineFallback" in sg32), JSON.stringify(sg32));
    const wg = decideAttentionRoute(A8_NONE, 128, 512, PORTABLE_48K);
    assertEquals(wg.route.online, "wg");
    assert(!("onlineFallback" in wg), JSON.stringify(wg));
  });

  it("gives no reason to seats that do not ask for the online kernel, on a device that would refuse it", () => {
    for (const seats of [
      { attentionCompute: "a8", attentionScoreStorage: "f16" },
      { attentionCompute: "a8", attentionScoreStorage: "f32" },
      { attentionCompute: "f32", attentionScoreStorage: "none" },
      { attentionCompute: "f16", attentionScoreStorage: "none" },
      { attentionCompute: "f32", attentionScoreStorage: "f32" },
    ] as const satisfies readonly AttentionSeats[]) {
      const decision = decideAttentionRoute(seats, 128, 512, PORTABLE_32K);
      assert(
        !("onlineFallback" in decision),
        `${JSON.stringify(seats)}: ${JSON.stringify(decision)}`,
      );
    }
  });

  it("warns with the depth, both forms' bytes, the device's limit and the ways out", () => {
    const message = attentionOnlineFallbackWarning(128, PORTABLE_32K, false);
    for (const part of [
      'attentionScoreStorage "none"',
      "head depth 128",
      'the three dispatches of attentionCompute "a8", with S stored in f32',
      "31232 B",
      "usable 32-lane subgroups, which this device does not have",
      "35328 B",
      "the device grants 32768 B",
      'acquireGpu({ subgroups: "available" })',
      "set attentionScoreStorage to 'f32'",
    ]) {
      assert(message.includes(part), `missing ${JSON.stringify(part)}:\n${message}`);
    }
  });

  it("offers the subgroup form only where the device lacks subgroups and its limit holds that form", () => {
    // Subgroups present, a limit below both forms: no subgroup advice
    const subgroups = attentionOnlineFallbackWarning(
      128,
      { subgroups: true, maxComputeWorkgroupStorageSize: 16384 },
      true,
    );
    assert(!subgroups.includes("acquireGpu"), subgroups);
    assert(!subgroups.includes("does not have"), subgroups);
    // No subgroups at the 16 KiB core default: the subgroup form would not fit either
    const core = attentionOnlineFallbackWarning(
      128,
      { subgroups: false, maxComputeWorkgroupStorageSize: 16384 },
      false,
    );
    assert(!core.includes("acquireGpu"), core);
    assert(core.includes("does not have"), core);
    assert(core.includes("set attentionScoreStorage to 'f32'"), core);
  });

  it("does not offer re-acquiring where the device enabled subgroups it cannot use for the form", () => {
    // The feature is enabled, but the lanes are not mapped linearly (or WGSL subgroup_id is
    // missing): the facts say no usable subgroups, and acquiring again would not change that.
    const enabled = attentionOnlineFallbackWarning(128, PORTABLE_32K, true);
    assert(!enabled.includes("acquireGpu"), enabled);
    assert(enabled.includes("does not have"), enabled);
    assert(enabled.includes("set attentionScoreStorage to 'f32'"), enabled);
  });
});
