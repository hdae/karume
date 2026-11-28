// A check that, for **every model × every quant** of the distribution mirrors
// (`models/*/karume.json`), the shared resolution `resolveSessionOptions(receiving Sessions,
// quant.session, {})` — the receiving Sessions the family's routing gives, judged on part 0 of each
// component's container — returns the same `SessionOptions` as the mapping before the unification
// (no GPU and no weight block needed — it reads the manifests and the graphs' declarations).
//
// Before the unification, the 7 families other than gemma passed `toSessionOptions(quant.session)`
// straight to the Session, and gemma, given an explicit `{}`, copied the declaration's 4 fields as
// they were (= the same values as `toSessionOptions` for an accepted declaration). If the two agree
// here, the settings that reach the Session have not moved by a single byte = the grounds that the
// existing reference values (sha rows) do not move. If the judgement refuses the declaration of even
// one quant, that fails here as a regression that makes already-distributed assets unreadable.
//
// It also checks that the features every family requests from the GPU (`sessionGpuFeatures` —
// the declared ones ∪ the features the effective settings need) are exactly the declared ones (more
// requests would silently tighten the device requirements for reading the same asset).
//
// On a machine without the mirrors it **SKIPs explicitly** with a reason (the same rule as
// `runtime/tests/e2e_*_fusion_counts_test.ts` — the shape with no mirror at all is FAILed by
// `runtime/tests/distribution_gate_test.ts`).

import { isNotFound, readDir, readTextFile } from "@karume/test-support/fs";
import { test } from "vite-plus/test";
import { assertEquals } from "@std/assert";
import { type Manifest, parseManifest } from "@karume/hub";
import type { IrGraph } from "../../runtime/src/format/ir.ts";
import type { ContainerManifest } from "../../runtime/tests/helpers/container-graph.ts";
import { sessionGpuFeatures } from "../../models/src/session/gpu-features.ts";
import { resolveSessionOptions, toSessionOptions } from "../../models/src/session/options.ts";
import { presetReceivers } from "./helpers/preset-receivers.ts";

const MODELS_ROOT = new URL("../../../models/", import.meta.url);

/** The owner of the published distributions: a cross-repo reference `hdae/<name>` is `models/<name>`. */
const MIRROR_OWNER = "hdae";

/**
 * Reads one mirror's manifest (`undefined` when there is none).
 *
 * MUST: anything other than NotFound propagates — folding an I/O failure into "no mirror" would
 * turn a check that never ran green under the guise of a SKIP.
 */
const readMirror = async (
  dir: URL,
): Promise<readonly [Manifest, ContainerManifest] | undefined> => {
  try {
    const text = await readTextFile(new URL("karume.json", dir));
    return [parseManifest(text), JSON.parse(text)];
  } catch (cause) {
    if (isNotFound(cause)) return undefined;
    throw cause;
  }
};

/** Each mirror: its directory name, its parsed manifest and the same manifest as the graph reader reads it. */
const listMirrors = async (): Promise<
  readonly (readonly [string, Manifest, ContainerManifest])[]
> => {
  const mirrors: (readonly [string, Manifest, ContainerManifest])[] = [];
  try {
    for await (const entry of readDir(MODELS_ROOT)) {
      if (!entry.isDirectory) continue;
      const read = await readMirror(new URL(`${entry.name}/`, MODELS_ROOT));
      if (read !== undefined) mirrors.push([entry.name, ...read]);
    }
  } catch (cause) {
    if (!isNotFound(cause)) throw cause;
  }
  return mirrors.sort(([a], [b]) => a.localeCompare(b));
};

const MIRRORS = await listMirrors();
if (MIRRORS.length === 0) {
  console.warn(
    `[karume] ${MODELS_ROOT.pathname} has no distribution-mirror karume.json, so the equivalence` +
      " check of the SessionOptions composition against the pre-unification mapping is SKIPped",
  );
}

test.skipIf(MIRRORS.length === 0)(
  "for every quant of the distribution mirrors, the shared resolution returns the same SessionOptions as the pre-unification mapping",
  async () => {
    const mirrors = new Map<string, URL>(
      MIRRORS.map(([name]) => [`${MIRROR_OWNER}/${name}`, new URL(`${name}/`, MODELS_ROOT)]),
    );
    let checked = 0;
    for (const [mirror, manifest, raw] of MIRRORS) {
      // Every receiving Session of a preset, as a load that opens all of them judges it (an unknown
      // pipeline name fails in the family routing lookup rather than SKIPs).
      const source = {
        root: new URL(`${mirror}/`, MODELS_ROOT),
        manifest: raw,
        mirrors,
        cache: new Map<string, IrGraph>(),
      };
      for (const [modelName, entry] of Object.entries(manifest.models)) {
        const family = entry.pipeline.name;
        for (const [quantName, quant] of Object.entries(entry.quants)) {
          const where = `${mirror} ${modelName} '${quantName}'`;
          const receivers = await presetReceivers(source, family, modelName, quant.weights);
          const resolved = resolveSessionOptions(receivers, quant.session, {}, where);
          assertEquals(resolved, toSessionOptions(quant.session), where);
          assertEquals(sessionGpuFeatures(quant.gpuFeatures, resolved), quant.gpuFeatures, where);
          checked++;
        }
      }
    }
    // Do not let a zero-count run go green (manifests exist but not one quant was read).
    if (checked === 0) throw new Error("mirrors exist but not one quant was checked");
  },
);
