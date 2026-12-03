/**
 * The directories of the repository whose files a local entry reads by path — `inputs/` (a user's
 * weights file) and the fetched test-asset root `outputs/test-assets/` (a golden a check compares
 * against), both outside git — and the path of such a file as an entry names it (relative to the
 * directory), checked the same way by both hosts before either touches the file system or the
 * network.
 *
 * SPEC: docs/spec/workbench.md#input-files
 */

/** A directory of the repository a local entry reads files of. */
export type FileArea = {
  /** Relative to the repository root, without a trailing slash. */
  readonly directory: string;
  /** The dev server's route for it (`/<route>/<path>`). */
  readonly route: string;
  /** How a message names one of its files. */
  readonly noun: string;
  /** What to do when a file is missing (absent: nothing to suggest). */
  readonly missing?: string;
};

/** `inputs/`: a user's files (a weights file `anima-single-file` reads). */
export const INPUTS: FileArea = { directory: "inputs", route: "inputs", noun: "input file" };

/** The command that fetches the pinned test-asset dataset into `outputs/test-assets/`. */
export const FETCH_TEST_ASSETS = "node tools/test-assets/fetch.ts";

/** `outputs/test-assets/`: the fetched test assets (the pin: `packages/test-support`). */
export const TEST_ASSETS: FileArea = {
  directory: "outputs/test-assets",
  route: "test-assets",
  noun: "test-asset file",
  missing: `fetch the test assets: ${FETCH_TEST_ASSETS}`,
};

/**
 * The file the test-asset fetch writes after a complete download, holding the dataset revision it
 * fetched (`@karume/test-support/test-assets`' `REVISION_FILE`).
 */
export const TEST_ASSETS_REVISION_FILE = ".revision";

/**
 * The path's segments. Refused, naming the path: an empty path or segment, `.` and `..`, a
 * backslash and NUL — a path that could leave the directory or name a file ambiguously.
 */
export const areaSegments = (area: FileArea, path: string): readonly string[] => {
  const segments = path.split("/");
  const bad = segments.find(
    (segment) =>
      segment === "" ||
      segment === "." ||
      segment === ".." ||
      segment.includes("\\") ||
      segment.includes("\0"),
  );
  if (bad !== undefined) {
    throw new Error(
      `${area.noun} '${path}': not a path inside ${area.directory}/ (relative, '/'-separated, no empty, '.' or '..' segment)`,
    );
  }
  return segments;
};

/** The segments of a path relative to `inputs/` ({@link areaSegments}). */
export const inputSegments = (path: string): readonly string[] => areaSegments(INPUTS, path);

/** The message of a missing file of `area`. */
export const missingFileMessage = (area: FileArea, path: string): string =>
  `${area.noun} ${area.directory}/${path} is missing${area.missing === undefined ? "" : ` — ${area.missing}`}`;
