/**
 * The Node run's `openInput` and `openTestAsset` (`run.ts`): a file under the repository's `inputs/`
 * or of the fetched test-asset root `outputs/test-assets/`, read from disk, one positional read per
 * range (the file is opened for each read, so nothing is left open when a run ends). The real path
 * is checked to stay inside the directory, which may itself be a link.
 *
 * SPEC: docs/spec/workbench.md#input-files
 */

import { open, readFile, realpath, stat } from "node:fs/promises";
import { join, sep } from "node:path";

import type { InputFacts, OpenInput, OpenTestAsset, RangedFile } from "./src/entry.ts";
import {
  areaSegments,
  type FileArea,
  INPUTS,
  missingFileMessage,
  TEST_ASSETS,
  TEST_ASSETS_REVISION_FILE,
} from "./src/inputs.ts";

const isNotFound = (error: unknown): boolean =>
  error instanceof Error &&
  "code" in error &&
  (error.code === "ENOENT" || error.code === "ENOTDIR");

/** The real path of a file of `area`, refused when it leaves the directory or is missing. */
const realFile = async (
  repositoryRoot: string,
  area: FileArea,
  path: string,
  segments: readonly string[],
): Promise<string> => {
  try {
    const root = await realpath(join(repositoryRoot, area.directory));
    const file = await realpath(join(root, ...segments));
    if (!file.startsWith(`${root}${sep}`)) {
      throw new Error(
        `${area.noun} ${area.directory}/${path}: its real path leaves ${area.directory}/`,
      );
    }
    return file;
  } catch (error) {
    if (isNotFound(error)) throw new Error(missingFileMessage(area, path), { cause: error });
    throw error;
  }
};

/** A file of `area` by ranges, and the facts a record carries about it. */
const openAreaFile = async (
  repositoryRoot: string,
  area: FileArea,
  path: string,
): Promise<{ readonly file: RangedFile; readonly facts: InputFacts }> => {
  const segments = areaSegments(area, path);
  const file = await realFile(repositoryRoot, area, path, segments);
  const { size } = await stat(file);
  return {
    file: {
      size,
      read: async (offset, length) => {
        const bytes = new Uint8Array(new ArrayBuffer(length));
        const handle = await open(file, "r");
        try {
          const { bytesRead } = await handle.read(bytes, 0, length, offset);
          if (bytesRead !== length) {
            throw new Error(
              `${area.noun} ${area.directory}/${path}: the range [${offset}, ${offset + length}) read ${bytesRead} bytes`,
            );
          }
        } finally {
          await handle.close();
        }
        return bytes;
      },
    },
    facts: { path: `${area.directory}/${segments.join("/")}`, size, read: "directory" },
  };
};

export const nodeInputs =
  (repositoryRoot: string): OpenInput =>
  (path) =>
    openAreaFile(repositoryRoot, INPUTS, path);

/** The revision the root's last complete fetch recorded, or `undefined` when none is there. */
const fetchedRevision = async (repositoryRoot: string): Promise<string | undefined> => {
  try {
    return (
      await readFile(join(repositoryRoot, TEST_ASSETS.directory, TEST_ASSETS_REVISION_FILE), "utf8")
    ).trim();
  } catch (error) {
    if (isNotFound(error)) return undefined;
    throw error;
  }
};

export const nodeTestAssets =
  (repositoryRoot: string): OpenTestAsset =>
  async (path) => {
    const opened = await openAreaFile(repositoryRoot, TEST_ASSETS, path);
    const revision = await fetchedRevision(repositoryRoot);
    return {
      file: opened.file,
      facts: { ...opened.facts, ...(revision === undefined ? {} : { datasetRevision: revision }) },
    };
  };
