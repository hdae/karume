/**
 * The browser's `openInput` and `openTestAsset`: a file under the repository's `inputs/` or of the
 * fetched test-asset root `outputs/test-assets/`, read by ranged requests to the dev server's
 * `/inputs/` or `/test-assets/` route (`@karume/local-distributions/plugin`), so a file larger than
 * one ArrayBuffer is never read whole. The size comes from a HEAD request. Every URL is resolved
 * against `base`, the page's `document.baseURI`.
 *
 * SPEC: docs/spec/workbench.md#input-files
 */

import type { InputFacts, OpenInput, OpenTestAsset, RangedFile } from "../entry.ts";
import {
  areaSegments,
  type FileArea,
  INPUTS,
  TEST_ASSETS,
  TEST_ASSETS_REVISION_FILE,
} from "../inputs.ts";

/** What the dev server's answer to the HEAD of a file means, in a message. */
const headFailure = (area: FileArea, path: string, status: number): string =>
  `${area.noun} ${area.directory}/${path}: the dev server answers ${status}` +
  (status === 404 && area.missing !== undefined ? ` — is it missing? ${area.missing}` : "") +
  ` (a production build serves no ${area.noun})`;

/** A file of `area` by ranges, and the facts a record carries about it. */
const openAreaFile = async (
  base: string,
  area: FileArea,
  path: string,
): Promise<{ readonly file: RangedFile; readonly facts: InputFacts }> => {
  const segments = areaSegments(area, path);
  const url = new URL(`${area.route}/${segments.map(encodeURIComponent).join("/")}`, base);
  const head = await fetch(url, { method: "HEAD" });
  const size = Number(head.headers.get("Content-Length"));
  if (!head.ok || !Number.isSafeInteger(size)) {
    throw new Error(headFailure(area, path, head.status));
  }
  return {
    file: {
      size,
      read: async (offset, length) => {
        if (length === 0) return new Uint8Array(new ArrayBuffer(0));
        const response = await fetch(url, {
          headers: { Range: `bytes=${offset}-${offset + length - 1}` },
        });
        const bytes = new Uint8Array(await response.arrayBuffer());
        if (response.status !== 206 || bytes.byteLength !== length) {
          throw new Error(
            `${area.noun} ${area.directory}/${path}: the range [${offset}, ${offset + length}) gave ${response.status} with ${bytes.byteLength} bytes`,
          );
        }
        return bytes;
      },
    },
    facts: { path: `${area.directory}/${segments.join("/")}`, size, read: "direct" },
  };
};

export const browserInputs =
  (base: string): OpenInput =>
  (path) =>
    openAreaFile(base, INPUTS, path);

/** The revision the root's last complete fetch recorded, or `undefined` when the server has none. */
const fetchedRevision = async (base: string): Promise<string | undefined> => {
  const response = await fetch(new URL(`${TEST_ASSETS.route}/${TEST_ASSETS_REVISION_FILE}`, base));
  return response.ok ? (await response.text()).trim() : undefined;
};

export const browserTestAssets =
  (base: string): OpenTestAsset =>
  async (path) => {
    const opened = await openAreaFile(base, TEST_ASSETS, path);
    const revision = await fetchedRevision(base);
    return {
      file: opened.file,
      facts: { ...opened.facts, ...(revision === undefined ? {} : { datasetRevision: revision }) },
    };
  };
