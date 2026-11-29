/**
 * The receiving Sessions of a distributed preset, read from the mirror's part 0 graphs: the
 * components of the preset's weights that its family's routing lists, with the graph of the
 * component each borrows from — the Sessions a load judges the settings on (`receivingSessions` in
 * `packages/models/src/session/options.ts`), for a load that opens every component of the preset or
 * for the roles a load opens (what the family's `sessionSettingChoices` reports for a load with
 * its options — the family's own load shape, not a copy of it). No weight block is read.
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
 * The receiving Sessions of preset `weights` (component → storage label) of `model`, whose
 * manifest pipeline is `family`: every routed component of the preset, or the routed roles
 * `opened` names (each one a routed component of the preset — a name outside them fails loudly).
 */
export const presetReceivers = async (
  source: PresetGraphSource,
  family: string,
  model: string,
  weights: Readonly<Record<string, string>>,
  opened?: readonly string[],
): Promise<readonly ReceivingSession[]> => {
  const routing = familyRouting(family, `${model}`);
  const routed = Object.keys(weights).filter((role) => Object.hasOwn(routing, role));
  for (const role of opened ?? []) {
    if (!routed.includes(role)) {
      throw new Error(`${model}: '${role}' is not a routed component of the preset (${family})`);
    }
  }
  const roles = opened === undefined ? routed : routed.filter((role) => opened.includes(role));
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
