# @karume/models

The model layer of [Karume](https://github.com/hdae/karume), a general-purpose neural-network
inference stack that runs on WebGPU. This package turns a published distribution into a working
pipeline: it resolves the manifest through `@karume/hub`, runs the graphs through
`@karume/runtime`, and adds the host-side pieces a model needs on top of raw graph execution —
image pre- and post-processing, audio encode and decode, tokenizers, chat templates and sampling.
Everything is pure TypeScript; there is no Python, no native module and no build step at runtime.

Status: pre-1.0. Every pipeline has the same shape: a `fromPretrained` (fetches a distribution) or
`fromAssets` (bytes you already hold) constructor, one verb, and `dispose`.

The Anima pipeline also builds from a single weights file you hold — an upstream release or a
fine-tune, as a `File` / `Blob` or a ranged reader — with a distribution (`fromSingleFile`, the
counterpart of diffusers' `from_single_file`). The file's tensors are placed with the
distribution's name map and converted against its presets while each session reads them (with
`@karume/safetensors` and `@karume/convert`, which this package depends on); the pipeline reads
the file for as long as it lives. `retainConverted: true` keeps the converted weights in host
memory (Anima's transformer: about 1.8 GiB as int8, 3.6 GiB as bf16; the 40-block
Anima-2.9B's: about 2.6 and 5.2 GiB), so only the
first session build reads and converts the file
([spec](https://github.com/hdae/karume/blob/main/docs/spec/single-file.md)):

```ts
import { Pipeline, SOURCES } from "@karume/models/anima";

const painter = await Pipeline.fromSingleFile(file, SOURCES["anima"], { model: "anima-v1.0" });
```

Which compute and storage settings a preset takes is answered without a GPU and without
fetching its weights: `sessionSettingChoices` beside `fromPretrained` reads the manifest and the
graph declarations, and gives, for each Session setting, every value with the verdict of the
preset's graphs on it (accepted, or the refusal admission gives), its places in the graphs and the
device features its settings need. Gemma 4, Anima and Irodori take explicit settings as one
`session` option, so for them the verdict is what a load given that value would do; the other
eight classes have no option to pass a setting through, so no load of theirs is given one
([spec](https://github.com/hdae/karume/blob/main/docs/spec/numerics.md#the-per-preset-query)):

```ts
import { Pipeline, SOURCES } from "@karume/models/irodori";

const choices = await Pipeline.sessionSettingChoices(SOURCES["irodori-v4.1-small"], { quant: "i8" });
const tts = await Pipeline.fromPretrained(SOURCES["irodori-v4.1-small"], {
  quant: "i8",
  session: { linearCompute: "a8" },
});
```

## Install

```sh
deno add jsr:@karume/models
```

```sh
npx jsr add @karume/models
pnpm dlx jsr add @karume/models
bunx jsr add @karume/models
```

## Minimal usage

Each family has its own subpath export, so importing one pipeline does not pull in the others. A
subpath exports bare names — `Pipeline`, `SOURCES`, `PipelineOptions`, … — with no family prefix.
The `SOURCES` table of a family lists the distributions this package version was verified against,
pinned to a commit SHA.

```ts
import { Pipeline, SOURCES } from "@karume/models/birefnet";

// Fetches the manifest, admits the model from the container descriptors, fetches the parts, opens a GPU session.
const pipeline = await Pipeline.fromPretrained(SOURCES["birefnet-hr"]);

// `rgb` is a tight RGB8 pixel buffer (width * height * 3), decoded by the caller.
const matte = await pipeline.segment({ data: rgb, width, height });
console.log(matte.width, matte.height, matte.data.length);

await pipeline.dispose();
```

The barrel export (`@karume/models`) is for callers that use several families at once. It exports
the helpers shared by every family (`encodePng`, `encodeWav`, `decodeWav`, `ModelInputError`,
`KARUME_SOURCES`, …) and one namespace per family, named after the subpath in camelCase (`anima`,
`depthAnything`, `gemma4QatMobile`, `sbv2`, …). A namespace is the subpath module itself, so its members are
documented on the subpath's page:

```ts
import { anima, sbv2 } from "@karume/models";
// or, per family: import * as sbv2 from "@karume/models/sbv2";

const tts = await sbv2.Pipeline.fromPretrained(sbv2.SOURCES["sbv2-jvnv"]);
const painter = await anima.Pipeline.fromPretrained(anima.SOURCES["anima"]);
```

The package's modules are side-effect free, so a bundler drops the pipelines and members of the
families you do not use. A barrel import still keeps every family's source table (about 1.5 KB
minified) until the package declares `"sideEffects": false`
([backlog](https://github.com/hdae/karume/blob/main/docs/backlog.md)); a subpath import does not.

## Families

| Subpath                            | Task                                                      |
| ---------------------------------- | --------------------------------------------------------- |
| `@karume/models/gemma`             | text generation and chat (Gemma 4, its q4_0 QAT line too) |
| `@karume/models/gemma4-qat-mobile` | the same API on fixed mobile QAT weights                  |
| `@karume/models/anima`             | text to image                                             |
| `@karume/models/moss`              | text to image (MOSS-Image)                                |
| `@karume/models/sbv2`              | text to speech                                            |
| `@karume/models/irodori`           | text to speech                                            |
| `@karume/models/birefnet`          | image to alpha matte (background removal)                 |
| `@karume/models/depth-anything`    | image to relative depth map                               |
| `@karume/models/siglip2`           | image to embedding                                        |
| `@karume/models/embeddinggemma`    | text, images and audio to sentence embedding (EmbeddingGemma 2) |
| `@karume/models/umt5`              | text to encoder hidden states (umT5-XXL)                  |
| `@karume/models/wan`               | text to video and image to video (Wan2.2)                 |

## Requirements

- A WebGPU device with a real GPU adapter — the same requirement as `@karume/runtime`, since every
  pipeline opens a session. There is no CPU fallback.
- A browser, Node 24 or Deno 2 (tested on 2.9.6). Deno exposes WebGPU without a flag; a Node
  application passes its WebGPU implementation (e.g. Dawn, the npm package `webgpu`) to
  `acquireGpu({ gpu })` — see the `@karume/runtime` README.
- Network access when a pipeline is built with `fromPretrained`. A distribution that is already on
  disk is passed as a source handle instead, and then nothing goes over the network.

## Documentation

- [Repository](https://github.com/hdae/karume) — overview and runnable examples per family
- [docs/glossary.md](https://github.com/hdae/karume/blob/main/docs/glossary.md) — terms used across
  the stack
- [docs/quantization.md](https://github.com/hdae/karume/blob/main/docs/quantization.md) — the
  quantization schemes a distribution may declare
- [docs/decisions/](https://github.com/hdae/karume/tree/main/docs/decisions) — architecture
  decision records, the source of truth for the design

## License

MIT — see [LICENSE](./LICENSE).

Model weights are distributed separately and carry their own upstream licenses; the MIT license
here covers this package's code only. A few functions are ported from diffusers (Apache-2.0) and
Pillow (MIT-CMU); [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) lists them with the upstream
license texts.
