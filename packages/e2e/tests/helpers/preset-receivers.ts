/**
 * The receiving Sessions of a distributed preset, read from the mirror's part 0 graphs: the
 * components of the preset's weights that its family's routing lists, with the graph of the
 * component each borrows from — the Sessions a load judges the settings on (`receivingSessions` in
 * `packages/models/src/session/options.ts`), for a load that opens every component of the preset or
 * for a default load ({@link OPENED_ON_REQUEST}). No weight block is read.
 */

import type { IrGraph } from "../../../runtime/src/format/ir.ts";
import { familyRouting } from "../../../models/tests/helpers/session-routing.ts";
import { type ReceivingSession, receivingSessions } from "../../../models/src/session/options.ts";
import type { ContainerManifest } from "../../../runtime/tests/helpers/container-graph.ts";
import { readDistributionGraph } from "./fusion-counts.ts";

/** Where a preset's graphs are read from, and a cache of them by `model/component/storage`. */
export type PresetGraphSource = {
  readonly root: URL;
  readonly manifest: ContainerManifest;
  /** Referenced repo (`hdae/<name>`) → its local mirror, for cross-repository parts. */
  readonly mirrors: ReadonlyMap<string, URL>;
  readonly cache: Map<string, IrGraph>;
};

/**
 * The routed components a load opens only when the caller asks for them, by manifest pipeline name:
 * Gemma 4's drafter (under `speculative`), EmbeddingGemma's towers (`vision` / `audio`). A default
 * load (no option that opens a component) leaves them out; every other routed component of a preset
 * is opened by every load of its family.
 */
export const OPENED_ON_REQUEST: Readonly<Record<string, readonly string[]>> = {
  gemma4: ["drafter"],
  "gemma4-qat": ["drafter"],
  embeddinggemma: ["vision", "audio"],
};

/** Which load the receivers are those of: one that opens every component, or a default one. */
export type PresetLoad = "every component" | "default";

/**
 * The receiving Sessions of preset `weights` (component → storage label) of `model`, whose
 * manifest pipeline is `family`, on `load`.
 */
export const presetReceivers = async (
  source: PresetGraphSource,
  family: string,
  model: string,
  weights: Readonly<Record<string, string>>,
  load: PresetLoad = "every component",
): Promise<readonly ReceivingSession[]> => {
  const routing = familyRouting(family, `${model}`);
  const onRequest = Object.hasOwn(OPENED_ON_REQUEST, family) ? OPENED_ON_REQUEST[family] : [];
  // A name the routing does not list would leave the default load equal to the full one, silently.
  for (const role of onRequest) {
    if (!Object.hasOwn(routing, role)) {
      throw new Error(`${model}: '${role}' is not a routed component of '${family}'`);
    }
  }
  const roles = Object.keys(weights).filter(
    (role) => Object.hasOwn(routing, role) && (load !== "default" || !onRequest.includes(role)),
  );
  const needed = new Set(
    roles.flatMap((role) => {
      const { lender } = routing[role];
      return lender === undefined ? [role] : [role, lender];
    }),
  );
  const graphs = new Map<string, IrGraph>();
  for (const role of needed) {
    const key = `${model}/${role}/${weights[role]}`;
    let graph = source.cache.get(key);
    if (graph === undefined) {
      graph = await readDistributionGraph(
        source.root,
        source.manifest,
        model,
        role,
        weights[role],
        source.mirrors,
      );
      source.cache.set(key, graph);
    }
    graphs.set(role, graph);
  }
  return receivingSessions(
    routing,
    (role) => {
      const graph = graphs.get(role);
      if (graph === undefined) throw new Error(`${model}: the preset has no component '${role}'`);
      return { graph };
    },
    roles,
  );
};
