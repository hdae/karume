import { mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vite-plus/test";

import { nodeInputs, nodeTestAssets } from "../node-inputs.ts";
import { inputSegments } from "../src/inputs.ts";
import { browserInputs, browserTestAssets } from "../src/shell/inputs.ts";

const BYTES = Uint8Array.from({ length: 32 }, (_, index) => index * 3);

let repository = "";
/** A repository whose test-asset root holds files but no record of a complete fetch. */
let unfetched = "";
const REVISION = "b".repeat(40);

beforeAll(async () => {
  repository = await mkdtemp(join(tmpdir(), "karume-workbench-inputs-"));
  await mkdir(join(repository, "inputs", "anima"), { recursive: true });
  await writeFile(join(repository, "inputs", "anima", "model.safetensors"), BYTES);
  await writeFile(join(repository, "secret.txt"), "outside");
  await symlink(join(repository, "secret.txt"), join(repository, "inputs", "escape.txt"));
  const goldens = join(repository, "outputs", "test-assets", "goldens", "series");
  await mkdir(goldens, { recursive: true });
  await writeFile(join(goldens, "golden.safetensors"), BYTES);
  await writeFile(join(repository, "outputs", "test-assets", ".revision"), `${REVISION}\n`);
  await symlink(
    join(repository, "secret.txt"),
    join(repository, "outputs", "test-assets", "escape.txt"),
  );
  unfetched = await mkdtemp(join(tmpdir(), "karume-workbench-unfetched-"));
  await mkdir(join(unfetched, "outputs", "test-assets", "goldens"), { recursive: true });
  await writeFile(join(unfetched, "outputs", "test-assets", "goldens", "one.bin"), BYTES);
});

afterAll(async () => {
  await rm(repository, { recursive: true, force: true });
  await rm(unfetched, { recursive: true, force: true });
});

describe("the path of an input file", () => {
  it("is split into its segments", () => {
    expect(inputSegments("anima/a b/model.safetensors")).toEqual([
      "anima",
      "a b",
      "model.safetensors",
    ]);
  });

  it.each(["", "/abs.bin", "a//b", "../x", "a/./b", "a/..", "a\\b", "a\u0000b"])(
    "refuses %j, naming it",
    (path) => {
      expect(() => inputSegments(path)).toThrow(`input file '${path}': not a path inside inputs/`);
    },
  );
});

describe("the Node run's openInput", () => {
  it("reads a file under inputs/ by ranges and records its repository path, size and how it was read", async () => {
    const opened = await nodeInputs(repository)("anima/model.safetensors");
    expect(opened.facts).toEqual({
      path: "inputs/anima/model.safetensors",
      size: 32,
      read: "directory",
    });
    expect(await opened.file.read(4, 8)).toEqual(BYTES.slice(4, 12));
    expect(await opened.file.read(0, 0)).toEqual(new Uint8Array(0));
  });

  it("refuses a range past the end of the file", async () => {
    const opened = await nodeInputs(repository)("anima/model.safetensors");
    await expect(opened.file.read(30, 4)).rejects.toThrow("read 2 bytes");
  });

  it("refuses a link whose real path leaves inputs/, and a missing file", async () => {
    await expect(nodeInputs(repository)("escape.txt")).rejects.toThrow("leaves inputs/");
    await expect(nodeInputs(repository)("anima/missing.bin")).rejects.toThrow();
  });
});

describe("the Node run's openTestAsset", () => {
  it("reads a file of the test-asset root by ranges and records its path, size, how it was read and the fetched revision", async () => {
    const opened = await nodeTestAssets(repository)("goldens/series/golden.safetensors");
    expect(opened.facts).toEqual({
      path: "outputs/test-assets/goldens/series/golden.safetensors",
      size: 32,
      read: "directory",
      datasetRevision: REVISION,
    });
    expect(await opened.file.read(8, 4)).toEqual(BYTES.slice(8, 12));
  });

  it("leaves the revision out where no complete fetch recorded one", async () => {
    const opened = await nodeTestAssets(unfetched)("goldens/one.bin");
    expect(opened.facts).toEqual({
      path: "outputs/test-assets/goldens/one.bin",
      size: 32,
      read: "directory",
    });
  });

  it("names a missing file with the command that fetches the assets", async () => {
    await expect(nodeTestAssets(repository)("goldens/series/absent.safetensors")).rejects.toThrow(
      "test-asset file outputs/test-assets/goldens/series/absent.safetensors is missing — fetch the test assets: node tools/test-assets/fetch.ts",
    );
    await expect(nodeTestAssets(join(repository, "inputs"))("goldens/x.bin")).rejects.toThrow(
      "is missing — fetch the test assets",
    );
  });

  it("refuses a path that escapes the root, by its segments or by a link", async () => {
    await expect(nodeTestAssets(repository)("../../secret.txt")).rejects.toThrow(
      "test-asset file '../../secret.txt': not a path inside outputs/test-assets/",
    );
    await expect(nodeTestAssets(repository)("escape.txt")).rejects.toThrow(
      "test-asset file outputs/test-assets/escape.txt: its real path leaves outputs/test-assets/",
    );
  });
});

describe("the browser's openInput and openTestAsset", () => {
  /** The page's base URL (`document.baseURI`). */
  const BASE = "http://127.0.0.1:8791/";
  /** The files the fake dev server holds, by URL path. */
  const served = new Map<string, Uint8Array<ArrayBuffer>>([
    ["/test-assets/goldens/series/golden.safetensors", BYTES],
    ["/test-assets/.revision", new TextEncoder().encode(`${REVISION}\n`)],
    ["/inputs/anima/model.safetensors", BYTES],
  ]);

  const serve = (files: ReadonlyMap<string, Uint8Array<ArrayBuffer>>) =>
    vi.stubGlobal("fetch", (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(input instanceof Request ? input.url : input);
      const bytes = files.get(url.pathname);
      if (bytes === undefined) return Promise.resolve(new Response("not found", { status: 404 }));
      if (init?.method === "HEAD") {
        return Promise.resolve(
          new Response(null, { headers: { "Content-Length": String(bytes.byteLength) } }),
        );
      }
      const range = /^bytes=(\d+)-(\d+)$/.exec(new Headers(init?.headers).get("Range") ?? "");
      if (range === null) return Promise.resolve(new Response(bytes));
      const slice = bytes.slice(Number(range[1]), Number(range[2]) + 1);
      return Promise.resolve(new Response(slice, { status: 206 }));
    });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("reads a test-asset file by ranged requests to /test-assets/ and records the fetched revision", async () => {
    serve(served);
    const opened = await browserTestAssets(BASE)("goldens/series/golden.safetensors");
    expect(opened.facts).toEqual({
      path: "outputs/test-assets/goldens/series/golden.safetensors",
      size: 32,
      read: "direct",
      datasetRevision: REVISION,
    });
    expect(await opened.file.read(4, 4)).toEqual(BYTES.slice(4, 8));
  });

  it("leaves the revision out when the server has none", async () => {
    serve(new Map([...served].filter(([path]) => path !== "/test-assets/.revision")));
    const opened = await browserTestAssets(BASE)("goldens/series/golden.safetensors");
    expect(opened.facts.datasetRevision).toBeUndefined();
  });

  it("names a missing test-asset file with the command that fetches the assets", async () => {
    serve(served);
    await expect(browserTestAssets(BASE)("goldens/series/absent.safetensors")).rejects.toThrow(
      "test-asset file outputs/test-assets/goldens/series/absent.safetensors: the dev server answers 404 — is it missing? fetch the test assets: node tools/test-assets/fetch.ts",
    );
  });

  it("refuses a path that escapes the root before any request", async () => {
    const requests: string[] = [];
    vi.stubGlobal("fetch", (input: RequestInfo | URL) => {
      requests.push(input instanceof Request ? input.url : input.toString());
      return Promise.resolve(new Response("not found", { status: 404 }));
    });
    await expect(browserTestAssets(BASE)("goldens/../../../secret.txt")).rejects.toThrow(
      "not a path inside outputs/test-assets/",
    );
    expect(requests).toEqual([]);
  });

  it("reads an input file as before, under /inputs/", async () => {
    serve(served);
    const opened = await browserInputs(BASE)("anima/model.safetensors");
    expect(opened.facts).toEqual({
      path: "inputs/anima/model.safetensors",
      size: 32,
      read: "direct",
    });
    await expect(browserInputs(BASE)("anima/absent.bin")).rejects.toThrow(
      "input file inputs/anima/absent.bin: the dev server answers 404 (a production build serves no input file)",
    );
  });
});
