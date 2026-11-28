/**
 * A distribution mirror served through a source that fails on any weight part or asset of one quant:
 * the mirror's files are linked into a temporary directory beside an edited `karume.json` (one
 * quant added — the distribution and its weights are not rewritten), and every file the source
 * serves is recorded. A load whose admission refuses that quant must end with part 0 of its
 * components read and nothing else of it (`src/hub/components.ts`, step 1 then admission); a load
 * whose refusal came after the fetch would read a weight part, and the source throws on it instead.
 */

import {
  isNotFound,
  makeTempDir,
  readDir,
  readFile,
  readTextFile,
  remove,
  symlink,
  writeTextFile,
} from "@karume/test-support/fs";
import { assert } from "@std/assert";
import { type DistributionSource, localDirectory, type SessionSpec } from "@karume/hub";
import { GpuContext, readAdapterInfo } from "../../../runtime/src/gpu/device.ts";
import { fakeDevice } from "../../../runtime/tests/helpers/fake-gpu.ts";

/**
 * A shared GPU (a fake device) with shader-f16 and limits above any distribution's: the admission
 * checks of a shared GPU pass on it, so a load that is not refused before the weight parts goes on
 * to fetch them rather than failing first on the device (and no adapter is requested).
 */
export const roomyFakeGpu = (): GpuContext =>
  new GpuContext(
    fakeDevice({ features: ["shader-f16"] }),
    readAdapterInfo({}),
    {
      maxBufferSize: 2 ** 40,
      maxStorageBufferBindingSize: 2 ** 32 - 4,
      maxUniformBufferBindingSize: 65536,
      maxStorageBuffersPerShaderStage: 16,
      maxUniformBuffersPerShaderStage: 16,
      maxComputeWorkgroupStorageSize: 65536,
      maxComputeInvocationsPerWorkgroup: 1024,
      maxComputeWorkgroupSizeX: 1024,
      maxComputeWorkgroupSizeY: 1024,
      maxComputeWorkgroupSizeZ: 64,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    new Set(),
  );

/** The manifest's shape as far as the edit and the weight parts are read. */
type RawManifest = {
  readonly defaultModel: string;
  readonly models: Readonly<
    Record<
      string,
      {
        readonly weights: Readonly<
          Record<
            string,
            Readonly<
              Record<
                string,
                { readonly container: { readonly parts: readonly { readonly path: string }[] } }
              >
            >
          >
        >;
        readonly assets: Readonly<Record<string, { readonly path: string }>>;
        readonly quants: Readonly<
          Record<
            string,
            { readonly weights: Readonly<Record<string, string>>; readonly session?: SessionSpec }
          >
        >;
      }
    >
  >;
};

/** A mirror with one quant added, served through the recording source. */
export type WeightlessMirror = {
  readonly source: DistributionSource;
  /** Every file the source served, in order. */
  readonly requested: readonly string[];
  /** The weight parts (part 1 onward) and the assets of the added quant — never to be read. */
  readonly heavy: ReadonlySet<string>;
  readonly dispose: () => Promise<void>;
};

/** The mirror's `karume.json`, or `undefined` when the mirror is absent. */
export const readMirrorManifest = async (root: URL): Promise<string | undefined> => {
  try {
    return await readTextFile(new URL("karume.json", root));
  } catch (cause) {
    if (isNotFound(cause)) return undefined;
    throw cause;
  }
};

/**
 * `root`'s mirror with quant `name` added to its default model: the weights of quant `like` with
 * the session `session`.
 */
export const weightlessMirror = async (
  root: URL,
  text: string,
  added: { readonly name: string; readonly like: string; readonly session: SessionSpec },
): Promise<WeightlessMirror> => {
  const raw: RawManifest = JSON.parse(text);
  const model = raw.models[raw.defaultModel];
  const weights = model.quants[added.like].weights;
  const manifest = {
    ...raw,
    models: {
      ...raw.models,
      [raw.defaultModel]: {
        ...model,
        quants: {
          ...model.quants,
          [added.name]: { ...model.quants[added.like], session: added.session },
        },
      },
    },
  };
  const heavy = new Set([
    ...Object.entries(weights).flatMap(([component, storage]) =>
      model.weights[component][storage].container.parts.slice(1).map((part) => part.path),
    ),
    ...Object.values(model.assets).map((asset) => asset.path),
  ]);
  assert(heavy.size > 0, "the quant has no weight part to guard");
  const temp = await makeTempDir({ prefix: "weightless-mirror-" });
  for await (const file of readDir(root)) {
    if (file.name !== "karume.json")
      await symlink(new URL(file.name, root), `${temp}/${file.name}`);
  }
  await writeTextFile(`${temp}/karume.json`, JSON.stringify(manifest), { createNew: true });
  const requested: string[] = [];
  const source = localDirectory(
    {
      readFile: async (path) => {
        requested.push(path);
        assert(!heavy.has(path), `fetched a weight part or asset before the refusal: ${path}`);
        return await readFile(`${temp}/${path}`);
      },
    },
    { label: "weightless-mirror" },
  );
  return { source, requested, heavy, dispose: () => remove(temp, { recursive: true }) };
};
