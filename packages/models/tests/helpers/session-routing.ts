/**
 * The families' routing of the execution settings, by the manifest's pipeline name: the table the
 * tests judge a preset with, so a preset is judged on the Sessions its family's admission judges
 * (`resolveSessionOptions` in `../../src/session/options.ts`, over the family's own
 * `*_SESSION_ROUTING`).
 *
 * MUST: {@link familyRouting} fails on an unknown pipeline name — a family added without its row
 * would otherwise go unjudged.
 */

import { ANIMA_SESSION_ROUTING } from "../../src/anima/pipeline.ts";
import { BIREFNET_SESSION_ROUTING } from "../../src/birefnet/pipeline.ts";
import { DEPTH_ANYTHING_SESSION_ROUTING } from "../../src/depth-anything/pipeline.ts";
import { EMBEDDINGGEMMA_SESSION_ROUTING } from "../../src/embeddinggemma/pipeline.ts";
import { GEMMA_SESSION_ROUTING } from "../../src/gemma/pipeline.ts";
import { IRODORI_SESSION_ROUTING } from "../../src/irodori/admission.ts";
import { MOSS_SESSION_ROUTING } from "../../src/moss/preset.ts";
import { SBV2_SESSION_ROUTING } from "../../src/sbv2/pipeline.ts";
import type { SessionRouting } from "../../src/session/options.ts";
import { SIGLIP2_SESSION_ROUTING } from "../../src/siglip2/pipeline.ts";
import { UMT5_ENCODER_SESSION_ROUTING } from "../../src/umt5/encoder.ts";
import { WAN_SESSION_ROUTING } from "../../src/wan/family.ts";

/** Manifest pipeline name → the family's routing. */
export const FAMILY_SESSION_ROUTINGS: Readonly<Record<string, SessionRouting>> = {
  anima: ANIMA_SESSION_ROUTING,
  birefnet: BIREFNET_SESSION_ROUTING,
  "depth-anything": DEPTH_ANYTHING_SESSION_ROUTING,
  embeddinggemma: EMBEDDINGGEMMA_SESSION_ROUTING,
  gemma4: GEMMA_SESSION_ROUTING,
  "gemma4-qat": GEMMA_SESSION_ROUTING,
  irodori: IRODORI_SESSION_ROUTING,
  "moss-image": MOSS_SESSION_ROUTING,
  sbv2: SBV2_SESSION_ROUTING,
  siglip2: SIGLIP2_SESSION_ROUTING,
  "umt5-encoder": UMT5_ENCODER_SESSION_ROUTING,
  // Wan2.2 TI2V is the Wan family's admission (`family.ts`).
  "wan-ti2v": WAN_SESSION_ROUTING,
};

/** The routing of pipeline `family`, failing loudly on a name the table does not list. */
export const familyRouting = (family: string, where: string): SessionRouting => {
  if (!Object.hasOwn(FAMILY_SESSION_ROUTINGS, family)) {
    throw new Error(
      `${where}: pipeline '${family}' has no routing in the tests (add it to FAMILY_SESSION_ROUTINGS)`,
    );
  }
  return FAMILY_SESSION_ROUTINGS[family];
};
