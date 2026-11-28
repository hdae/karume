// Anima's admission refuses a quant its transformer's graph cannot run before any weight part is
// fetched: the distribution mirror with one quant added — the int8 transformer of `bf16+dit8`
// declaring `linearCompute: "f16"` (w8a16 is not implemented) — read through a source that records
// every file and fails on a weight part or asset of that quant (`helpers/weightless-mirror.ts`). No
// GPU: the refusal comes in the admission hook, on part 0 of the components (a fake shared device
// whose features and limits pass every check stands in for one).
//
// Fault (checked 2026-11-28): the admission composes the settings without judging them on the
// transformer's graph (`composeSessionOptions` in place of `resolveSessionOptions`) — the load goes
// on to the weight parts, the source throws on the first one, and the case goes red.
//
// On a machine without the mirror it SKIPs explicitly.

import { assert, assertRejects } from "@std/assert";
import { describe, it } from "vite-plus/test";
import { ModelInputError } from "../../models/src/errors.ts";
import { Pipeline } from "../../models/anima.ts";
import { readMirrorManifest, roomyFakeGpu, weightlessMirror } from "./helpers/weightless-mirror.ts";

const ROOT = new URL("../../../models/karume-anima/", import.meta.url);
const MANIFEST = await readMirrorManifest(ROOT);
if (MANIFEST === undefined) {
  console.warn(`[karume] ${ROOT.pathname} has no karume.json, so anima's admission check SKIPs`);
}

describe.skipIf(MANIFEST === undefined)("anima: admission before the weight parts", () => {
  it("refuses linearCompute f16 on the int8 transformer with no weight part requested", async () => {
    assert(MANIFEST !== undefined);
    const mirror = await weightlessMirror(ROOT, MANIFEST, {
      name: "unsupported",
      like: "bf16+dit8",
      session: { linearCompute: "f16" },
    });
    try {
      const error = await assertRejects(
        // A shared GPU that passes every device check, so only the refusal can stop the load.
        () => Pipeline.fromPretrained(mirror.source, { quant: "unsupported", gpu: roomyFakeGpu() }),
        Error,
        "anima.Pipeline: quant 'unsupported': linearCompute \"f16\" cannot run on 'transformer': linear ",
      );
      // A declaration the distribution makes is an asset inconsistency, not an input error.
      assert(!(error instanceof ModelInputError));
      assert(error.message.includes("(w8a16 is not implemented)"), error.message);
      assert(mirror.requested.includes("karume.json"));
      assert(!mirror.requested.some((path) => mirror.heavy.has(path)));
    } finally {
      await mirror.dispose();
    }
  });
});
