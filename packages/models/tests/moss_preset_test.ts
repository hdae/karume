/**
 * The MOSS-Image presets (`../src/moss/preset.ts` — ADR 0138 decision 13, stage 5; ADR 0147
 * decision 7): the table of the knobs the checks were run on, the lookup and the acquisition
 * options, CPU only; and, on the distribution mirror's manifest, that every preset the distribution
 * publishes declares the knobs its checks were run on. The presets' effect on the Sessions and the
 * estimates is checked where they are used (`moss_dit_host_test.ts` for the estimates,
 * `packages/e2e/tests/e2e_moss_ab_test.ts` for the census of the Sessions).
 *
 * A quant runs the knobs its `session` declares (`mossPresetOf`), so the mirror case is what holds
 * a published preset to its checks: a revision that changes a preset's `session` turns it red until
 * the checks are redone and the table follows. Fault injected while writing it (2026-11-28): the
 * practical preset's `attentionScoreStorage` in the table set to `"f16"` — the case went red.
 *
 * What it reads: the local distribution mirror (`models/karume-moss-image` — its manifest and the
 * DiT pair's part 0, on which the preset is judged as the admission judges it), never the network.
 * MOSS-Image is a local distribution with no Hugging Face revision (ADR 0138 addendum of
 * 2026-11-01), so the mirror is the distribution the checks were run on and this protects it — a
 * `session` changed under a checked name in that mirror fails here. It does not protect a
 * manifest that is not in the mirror: another copy of the distribution, or a revision published
 * later, is held to its checks only once that revision is the mirror this test reads (the release
 * runbook's pinning, ADR 0073). On a machine without the mirror the case SKIPs.
 */

import { describe, expect, it } from "vite-plus/test";
import { assertRejects, assertThrows } from "@std/assert";
import { parseManifest } from "@karume/hub";
import { sessionOptionsViolation } from "@karume/runtime";
import { readTextFile } from "@karume/test-support/fs";
import {
  MOSS_PRACTICAL_PRESET,
  MOSS_PRESET_NAMES,
  MOSS_REFERENCE_PRESET,
  MOSS_SESSION_ROUTING,
  mossAcquireGpuOptions,
  mossPreset,
  mossPresetOf,
  requireMossPreset,
} from "../src/moss/preset.ts";
import { mossDitStageNeeds } from "../src/moss/dit-stage.ts";
import { generateMoss } from "../src/moss/generate.ts";
import { MOSS_GET_MIRROR, MOSS_MIRROR, mossMirrorPresent } from "./helpers/moss-dit.ts";
import { openMirrorComponent } from "./helpers/mirror.ts";
import { receivingSessions } from "../src/session/options.ts";

const MIRROR_PRESENT = mossMirrorPresent();
if (!MIRROR_PRESENT) {
  console.warn(
    `[karume] ${MOSS_MIRROR.pathname} has no karume.json, so the check of the published presets` +
      ` against the knobs their checks ran on SKIPs (get it with: ${MOSS_GET_MIRROR})`,
  );
}

describe("MOSS-Image presets", () => {
  it("holds the reference preset (no knob) and the practical preset (a8 linear and attention, online)", () => {
    expect(MOSS_PRESET_NAMES).toEqual(["f32+dit8", "f32+dit8-a8-attn8-online"]);
    expect(mossPreset(MOSS_REFERENCE_PRESET)).toEqual({ name: "f32+dit8", dit: {} });
    expect(mossPreset(MOSS_PRACTICAL_PRESET)).toEqual({
      name: "f32+dit8-a8-attn8-online",
      dit: { linearCompute: "a8", attentionCompute: "a8", attentionScoreStorage: "none" },
    });
  });

  it("gives knobs every Session accepts", () => {
    for (const name of MOSS_PRESET_NAMES) {
      expect(sessionOptionsViolation(mossPreset(name).dit)).toBeUndefined();
    }
  });

  it("refuses an unknown name, naming the presets there are", () => {
    assertThrows(
      () => mossPreset("i8"),
      Error,
      "no preset 'i8' (there are: f32+dit8 / f32+dit8-a8-attn8-online)",
    );
  });

  it("refuses a state without a preset by name at every entry that reads one (there is no default)", async () => {
    const practical = mossPreset(MOSS_PRACTICAL_PRESET);
    expect(requireMossPreset(practical)).toBe(practical);
    const message = "the state names no preset";
    assertThrows(() => requireMossPreset(undefined), Error, message);
    // A caller outside the types (JavaScript): Reflect.apply takes the arguments untyped. The check
    // comes before anything else is read, so the rest of the state and the plan may be absent.
    assertThrows(
      () => Reflect.apply(mossDitStageNeeds, undefined, [{}, undefined]),
      Error,
      message,
    );
    await assertRejects(() => Reflect.apply(generateMoss, undefined, [{}, {}]), Error, message);
  });

  it("asks for subgroups when available for the online preset only, and requires nothing", () => {
    expect(mossAcquireGpuOptions(mossPreset(MOSS_REFERENCE_PRESET))).toEqual({});
    expect(mossAcquireGpuOptions(mossPreset(MOSS_PRACTICAL_PRESET))).toEqual({
      subgroups: "available",
    });
  });
});

describe("MOSS-Image presets of the distribution", () => {
  it.skipIf(!MIRROR_PRESENT)(
    "every published preset declares the knobs its checks were run on, under the same name",
    async () => {
      const manifest = parseManifest(await readTextFile(new URL("karume.json", MOSS_MIRROR)));
      let checked = 0;
      for (const [model, entry] of Object.entries(manifest.models)) {
        expect(Object.keys(entry.quants).sort(), model).toEqual([...MOSS_PRESET_NAMES].sort());
        for (const [name, quant] of Object.entries(entry.quants)) {
          const where = `karume-moss-image ${model} '${name}'`;
          // The preset is judged on its DiT pair's part 0, as the admission judges it.
          const graphs = new Map<
            string,
            Awaited<ReturnType<typeof openMirrorComponent>>["graph"]
          >();
          for (const role of ["dit", "dit_skip22"]) {
            graphs.set(
              role,
              (await openMirrorComponent(MOSS_MIRROR, role, { model, quant: name })).graph,
            );
          }
          const receivers = receivingSessions(
            MOSS_SESSION_ROUTING,
            (role) => {
              const graph = graphs.get(role);
              if (graph === undefined) throw new Error(`${where}: no graph '${role}'`);
              return { graph };
            },
            ["dit", "dit_skip22"],
          );
          expect(mossPresetOf(name, quant.session, receivers, where), where).toEqual(
            mossPreset(name),
          );
          checked += 1;
        }
      }
      // A manifest without a preset would pass the loop vacuously.
      expect(checked).toBeGreaterThan(0);
    },
  );
});
