"""The model card (`README.md`) of the Anima distribution — pure functions over the manifest.

SPEC: docs/spec/distribution-cards.md#the-model-card

The generic rendering parts (frontmatter, model list, quant table, section assembly) live in
`karume.modelcard`. This module holds only **Anima-specific facts**: attribution (base model,
licence, the origin of baked-in LoRAs) and what this pipeline's card says.

MUST: **every number, download size, quant table and dtype label is derived from the manifest**
(the same MUST of `karume.modelcard` applies as is). The only constants allowed here are **facts
that do not exist** in the manifest.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from _shared.upstream import UPSTREAM_AUTHORS, hf_upstreams
from karume.modelcard import (
    RUNTIME_SENTENCE,
    CardMetadata,
    FileRefKey,
    Upstream,
    UpstreamQuote,
    changes_made_here,
    default_model,
    from_pretrained,
    frontmatter,
    hf_link,
    introduction,
    model_sections,
    models,
    pinned,
    quants,
    quotation,
    render,
    require_pipeline,
    settings_query,
    upstream_cards,
)

#: The pipeline contract this template can describe (ADR 0041 §2 — per model).
SUPPORTED_PIPELINE = "anima/1"

PIPELINE_TAG = "text-to-image"

#: Licence (checked at the source): the base model's repository declares no licence in its card's
#: front matter and points to the original model card, `circlestone-labs/Anima`. It still carries a
#: v1.0 LICENSE.md (last changed 2026-05-22 — stale), but its weights are byte-identical, tensor by
#: tensor, to files that `circlestone-labs/Anima@f973fc41` publishes under v1.2 (measured
#: 2026-10-29), so v1.2 governs (ruling 37 a; the evidence is in THIRD_PARTY_NOTICES.md).
#: `license_link` is pinned to the commit of the bundled text: pointing at `main` would let the link
#: and the bundled LICENSE.md disagree silently on the day upstream publishes a new version. That
#: commit is `6e0b2da2` (2026-11-12, upstream's fix of two section references in v1.2), not the
#: `f973fc41` above — the weights were compared at `f973fc41`, and the text moved on after it.
ANIMA_METADATA = CardMetadata(
    pipeline_tag=PIPELINE_TAG,
    base_model=("circlestone-labs/Anima-Base-v1.0-Diffusers",),
    base_model_relation="quantized",
    license="other",
    license_name="circlestone-labs-non-commercial-license",
    license_link=(
        "https://huggingface.co/circlestone-labs/Anima/blob/"
        "6e0b2da2112573380abfb6a1435a60a994b254f2/LICENSE.md"
    ),
    tags=("text-to-image", "webgpu"),
)

#: Title of the official repository (karume-anima — CircleStone's 5 variants together).
ANIMA_OFFICIAL_TITLE = "Anima — Karume"

#: Title of the extra repository (karume-anima-extra — third-party fine-tunes).
ANIMA_EXTRA_TITLE = "Anima Extra — Karume"

#: Title of the 2.9B repository.
ANIMA_2_9B_TITLE = "Anima 2.9B — Karume"


@dataclass(frozen=True)
class UpstreamModel:
    """The origin of one model in this repository (held here: **a fact absent from the manifest**).

    Third-party fine-tunes are Derivatives of the same base, so the upstream licence flows through
    unchanged, but the permission fields on the distribution pages differ per author. In
    particular, an origin with `allowDifferentLicense` false requires "distribute under the same
    terms", so the fields are **listed verbatim per origin**.
    """

    title: str
    author: str
    source: str
    #: File name of the conversion source (`None` = the upstream diffusers repository itself).
    file: str | None
    #: Permission fields of the origin page (checked at the source — retrieved on
    #: {@link PERMISSIONS_RETRIEVED} below).
    permissions: tuple[tuple[str, str], ...]
    #: The commit of the source repository the file was read at (an HF source — the card pins it).
    #: A repository may replace its file under the same name, so the row pins the bytes the
    #: conversion read.
    revision: str | None = None
    #: The model version of a source that has no commits (a Civitai page — the version the file
    #: was matched to, THIRD_PARTY_NOTICES.md); `None` for an HF source.
    version: str | None = None


#: The commit of `circlestone-labs/Anima` the official single-file checkpoints were read at (its
#: `main` at fetch time, from the HF cache's `refs/main` — THIRD_PARTY_NOTICES.md).
ANIMA_SINGLE_FILE_REVISION = "f973fc41ec7545364ac9776c2440285f43ff2a30"

#: The commit of `circlestone-labs/Anima-Base-v1.0-Diffusers` the base model and the shared
#: components (text encoder, VAE, tokenizers) were read at (fetched 2026-08-16 into the HF cache —
#: THIRD_PARTY_NOTICES.md).
ANIMA_BASE_REVISION = "073c3a9db359c31ad0e8aa268d15775473c2176c"

#: The commit of `Gazingstars123/Anima-2.9B` the layer expansion and its card were read at
#: (`inputs/anima/anima-2.9b-original/REVISION.txt`, fetched 2026-11-17).
ANIMA_2_9B_REVISION = "9f9cb502dbae7a616c3cc5a530633427fe735665"

#: Date the permission fields were checked at the source (shown "as of" in the card — the facts
#: may change later).
PERMISSIONS_RETRIEVED = "2026-08-22"

#: Model name → origin. The official CircleStone models (base / aesthetic / turbo) have no civitai
#: permission fields — only the CircleStone licence applies. The single-file checkpoints of the
#: official variants come from HF `circlestone-labs/Anima` (byte-identical to civitai 2458426).
UPSTREAM_MODELS: Mapping[str, UpstreamModel] = {
    "anima-turbo-v1.1": UpstreamModel(
        title="Anima Turbo v1.1",
        author=UPSTREAM_AUTHORS["circlestone-labs"],
        source="https://huggingface.co/circlestone-labs/Anima",
        file="anima-turbo-v1.1.safetensors",
        permissions=(),
        revision=ANIMA_SINGLE_FILE_REVISION,
    ),
    "anima-v1.0": UpstreamModel(
        title="Anima Base v1.0",
        author=UPSTREAM_AUTHORS["circlestone-labs"],
        source="https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers",
        file=None,
        permissions=(),
        revision=ANIMA_BASE_REVISION,
    ),
    "anima-aesthetic-v1.1": UpstreamModel(
        title="Anima Aesthetic v1.1",
        author=UPSTREAM_AUTHORS["circlestone-labs"],
        source="https://huggingface.co/circlestone-labs/Anima",
        file="anima-aesthetic-v1.1.safetensors",
        permissions=(),
        revision=ANIMA_SINGLE_FILE_REVISION,
    ),
    # The v1.0 generation is distributed alongside (maintainer ruling of 2026-09-01 — preferences
    # between versions differ for this family; an instance of ADR 0077's "the latest is not
    # necessarily better").
    "anima-turbo-v1.0": UpstreamModel(
        title="Anima Turbo v1.0",
        author=UPSTREAM_AUTHORS["circlestone-labs"],
        source="https://huggingface.co/circlestone-labs/Anima",
        file="anima-turbo-v1.0.safetensors",
        permissions=(),
        revision=ANIMA_SINGLE_FILE_REVISION,
    ),
    "anima-aesthetic-v1.0": UpstreamModel(
        title="Anima Aesthetic v1.0",
        author=UPSTREAM_AUTHORS["circlestone-labs"],
        source="https://huggingface.co/circlestone-labs/Anima",
        file="anima-aesthetic-v1.0.safetensors",
        permissions=(),
        revision=ANIMA_SINGLE_FILE_REVISION,
    ),
    "anima-wai-v1.0": UpstreamModel(
        title="WAI-ANIMA v1.0 (base 1.0)",
        author="WAI0731",
        source="https://civitai.com/models/2544636/wai-anima",
        file="waiANIMA_v10Base10.safetensors",
        permissions=(
            ("allowNoCredit", "true"),
            ("allowCommercialUse", "Image / RentCivit"),
            ("allowDerivatives", "true"),
            ("allowDifferentLicense", "true"),
        ),
        version="2983680",
    ),
    "anima-copycat-20260610": UpstreamModel(
        title="copycat-anima 20260610",
        author="calculater",
        source="https://civitai.com/models/2377376/copycat-anima",
        file="copycatAnima_20260610.safetensors",
        permissions=(
            ("allowNoCredit", "true"),
            ("allowCommercialUse", "Image / RentCivit"),
            ("allowDerivatives", "true"),
            ("allowDifferentLicense", "false"),
        ),
        version="3020450",
    ),
    # Anima-2.9B (a layer expansion with its own repository, karume-anima-2.9b). It is on the Hub,
    # so there are no permission fields; its card states the CircleStone license for a derivative
    # model. The revision is the one the conversion read
    # (`inputs/anima/anima-2.9b-original/REVISION.txt`).
    "anima-2.9b-preview-v1": UpstreamModel(
        title="Anima-2.9B preview v1",
        author=UPSTREAM_AUTHORS["Gazingstars123"],
        source="https://huggingface.co/Gazingstars123/Anima-2.9B",
        file="Anima-2.9B-preview-v1.safetensors",
        permissions=(),
        revision=ANIMA_2_9B_REVISION,
    ),
}

#: The Attribution Notice that §3(b) of the upstream licence requires **to be displayed verbatim**
#: (do not change a single character). Both `NOTICE.md` at the root of the distribution repository
#: (`anima/distribution.py`) and this card read it from here — holding the same legal wording in two
#: places independently lets one side silently drift into a form that fails the terms.
ATTRIBUTION_NOTICE = (
    "The CircleStone Model is licensed by CircleStone Labs LLC under the CircleStone"
    " Non-Commercial License. Copyright CircleStone Labs LLC.\n"
    "IN NO EVENT SHALL CIRCLESTONE LABS LLC BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,"
    " WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION"
    " WITH USE OF THIS MODEL."
)

#: The latter half of §3(a) of the upstream licence — the fixed sentence that **specifies** to
#: recipients that "the rights to use the CircleStone Models / Derivatives are granted directly by
#: the Company under this licence". The first half (providing a copy of the licence) is met by
#: bundling `LICENSE.md` verbatim, the latter half by this sentence (ruling of 2026-09-25). Party
#: names, defined terms and the licence name follow the spelling of the original
#: (`circlestone_license.txt`, its preamble and §1 / §3(a)). Like {@link ATTRIBUTION_NOTICE}, both
#: `NOTICE.md` (`anima/distribution.py`) and this card read it from here — holding the legal wording
#: in two places independently lets one side drift.
RIGHTS_GRANT_STATEMENT = (
    "Any rights to use the CircleStone Models and/or Derivatives in this repository are granted"
    " to you directly by CircleStone Labs LLC under the CircleStone Labs Non-Commercial License"
    " (LICENSE.md)."
)

#: The NVIDIA Open Model License part of the legal texts (rulings 39 a / 40 a, 2026-10-29). The
#: upstream card states that Anima is a "Derivative Model" of `nvidia/Cosmos-Predict2-2B-Text2Image`
#: and so is subject to that agreement insofar as it applies to Derivative Models. Agreement §3.1
#: requires its attribution notice, verbatim, in a "Notice" text file shipped with every copy (the
#: first paragraph — keep it on its own line, word for word); §3.2 requires "Built on NVIDIA Cosmos"
#: in the related product documentation (the last paragraph, shown in the card too). The agreement
#: text itself is the second part of `LICENSE.md` (`anima/distribution.py`, vendored from
#: <https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/>, version
#: of October 24, 2025). Like {@link ATTRIBUTION_NOTICE}, `NOTICE.md` and this card both read this
#: one constant so that the two copies of the legal wording cannot drift apart.
NVIDIA_NOTICE = (
    "Licensed by NVIDIA Corporation under the NVIDIA Open Model License\n"
    "\n"
    "The CircleStone Anima model is a Derivative Model of NVIDIA Cosmos-Predict2-2B-Text2Image"
    " (https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image), so the weights in this"
    " repository are also subject to the NVIDIA Open Model License Agreement"
    " (https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)"
    " insofar as it applies to Derivative Models. A copy of that agreement is included in"
    " LICENSE.md. Both licenses apply; the NVIDIA agreement does not widen the CircleStone"
    " Non-Commercial License.\n"
    "\n"
    "Built on NVIDIA Cosmos."
)

#: The HF license identifier of the NVIDIA Open Model License Agreement (the `license_name` that
#: `nvidia/Cosmos-Predict2-2B-Text2Image` writes with `license: other` — THIRD_PARTY_NOTICES.md),
#: the card's name for the second text of `LICENSE.md`.
NVIDIA_LICENSE_NAME = "nvidia-open-model-license"

#: The accepted set of the `resolution` knob in one line (**a fact absent from the manifest** — the
#: source of truth of the accepted set is `packages/models/src/anima/resolution.ts`, and per ADR
#: 0038 §2 it is not written into the manifest). Step = spatial compression 8 × patch 2; the lower
#: bound is latent 64 of the VAE tiled decoder (= 512px), the upper bound the 128 rows of the raw
#: rope table (= 2048px). This is a copy that follows when that file moves.
RESOLUTION_NOTE = (
    "Resolution — non-square is fine; each side on a 16 px grid, between 512 and 2048 px:"
)

#: Note for the top band (above 1920px). **The accepted set is not narrowed** (ruling of 2026-09-04
#: — the distribution's freedom is not cut without a measurement); instead the card says it runs at
#: positions outside the declaration. The row count of the raw table is set by the upper bound of
#: **the t axis** (128 rows), and the declaration of the h / w axes (`rope.max_size` = 120 tokens =
#: 1920px) is lower. Rows above 1920px are computed with the same formula as upstream, so the
#: numbers are defined and bit equality with the static form holds — any difference would only be
#: quality from positions outside the training distribution (unmeasured). A copy of the same fact as
#: the NOTE of `MAX_LATENT_SIDE` in `packages/models/src/anima/resolution.ts`.
RESOLUTION_EXTRAPOLATION_NOTE = (
    "  // Sides above 1920 px sit outside the range this model declares (its RoPE tables",
    "  // declare 120 tokens = 1920 px per side); those positions are extrapolated with the",
    "  // same formula, so what can differ there is the image quality.",
)

#: The cost of CFG in one line (**the same wording in both cards** — without a constant, the day
#: one side's line is rewrapped the other card's body moves too).
CFG_NOTE = "  // Classifier-free guidance runs a second (uncond) branch — twice the work per step."


def _official_overview(manifest: Mapping[str, Any]) -> list[str]:
    model_name = manifest["defaultModel"]
    defaults = default_model(manifest)["pipelineConfig"]["defaults"]
    base_model = ANIMA_METADATA.base_model[0]
    lines = [
        "## What is this",
        "",
        "The official CircleStone **Anima** models —"
        f" [{base_model}](https://huggingface.co/{base_model}) and its official variants —",
        "converted into the WebGPU inference runtime **Karume**'s container format (a `.krm` part",
        "sequence whose first part carries the graph and model descriptors).",
        RUNTIME_SENTENCE,
        "",
        f"- The default model is `{model_name}` — **{defaults['steps']} steps / guidance"
        f" {defaults['guidanceScale']}** by default.",
    ]
    if defaults["guidanceScale"] == 1:
        lines += [
            "  At guidance 1 the second CFG branch is skipped and **the negative prompt is not"
            " used** —",
            "  pick a model that runs classifier-free guidance (see the model list below) when"
            " you want",
            "  the negative prompt to take effect.",
        ]
    lines += [
        "- Not readable by diffusers (it's a different container with an embedded graph); the"
        f" reader is a pipeline that implements `{SUPPORTED_PIPELINE}`.",
        f"- Exporter used for the conversion: `{manifest['generator']}`. The distribution manifest"
        f" is `karume.json` (`{manifest['format']}`).",
    ]
    return lines


def _extra_overview(manifest: Mapping[str, Any]) -> list[str]:
    defaults = default_model(manifest)["pipelineConfig"]["defaults"]
    base_model = ANIMA_METADATA.base_model[0]
    return [
        "## What is this",
        "",
        "Community fine-tunes of the CircleStone **Anima** base model"
        f" ([{base_model}](https://huggingface.co/{base_model})),",
        "converted into the WebGPU inference runtime **Karume**'s container format (a `.krm` part",
        "sequence whose first part carries the graph and model descriptors).",
        RUNTIME_SENTENCE,
        "",
        f"- Ordinary many-step sampling — **{defaults['steps']} steps / guidance"
        f" {defaults['guidanceScale']}** by default. Classifier-free guidance is on, which is",
        "  what makes the **negative prompt take effect**. The official models (base / Aesthetic /",
        "  Turbo) live in [hdae/karume-anima](https://huggingface.co/hdae/karume-anima).",
        "- Not readable by diffusers (it's a different container with an embedded graph); the"
        f" reader is a pipeline that implements `{SUPPORTED_PIPELINE}`.",
        f"- Exporter used for the conversion: `{manifest['generator']}`. The distribution manifest"
        f" is `karume.json` (`{manifest['format']}`).",
    ]


#: The upstream card's sampling recommendation for Anima-2.9B (**a fact absent from the manifest** —
#: the distribution's defaults, 28 steps / guidance 4, sit inside it, at its low end in steps (the
#: visual verdict at `ANIMA_2_9B_PIPELINE_CONFIG` in `distribution.py`); read from
#: `inputs/anima/anima-2.9b-original/README.md`, "Generation (Recommendation)", 2026-11-24).
ANIMA_2_9B_UPSTREAM_RECOMMENDATION = "28–50 steps at guidance 3.5–5"

#: What the upstream card says about how Anima-2.9B was made, quoted **verbatim** (the same file,
#: "Overview" and "Training/Dataset", read 2026-11-24). What was trained is the author's statement
#: and cannot be measured from the weights, so the card quotes it rather than rewording it; the
#: block count is the one part this recipe states itself (read from the checkpoint's header).
#: The driver's test compares the quotes with the local copy of that file when it is present.
ANIMA_2_9B_UPSTREAM_DESCRIPTION = (
    "Anima-2.9B is a fine-tune and layer-expansion of"
    " [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima). The base Anima"
    " model targets anime, illustration, and non-photorealistic art; this release continues"
    " training on that foundation with the expanded architecture.",
    "As of preview v1, only the new layers have been trained, with roughly 70% of the compute"
    " spent on 1024px",
)

#: {@link ANIMA_2_9B_UPSTREAM_DESCRIPTION} with its source: the card at the commit the conversion
#: read.
ANIMA_2_9B_QUOTE = UpstreamQuote(
    repo="Gazingstars123/Anima-2.9B",
    revision=ANIMA_2_9B_REVISION,
    sections=("Overview", "Training/Dataset"),
    paragraphs=ANIMA_2_9B_UPSTREAM_DESCRIPTION,
)

#: Every upstream statement this family's cards quote (the driver's test checks each against the
#: quoted card at its commit).
UPSTREAM_QUOTES: tuple[UpstreamQuote, ...] = (ANIMA_2_9B_QUOTE,)


def _2_9b_overview(manifest: Mapping[str, Any]) -> list[str]:
    defaults = default_model(manifest)["pipelineConfig"]["defaults"]
    base_model = _anima_metadata(manifest).base_model[0]
    return [
        "## What is this",
        "",
        f"[{base_model}](https://huggingface.co/{base_model}), a layer expansion of the",
        "CircleStone **Anima** base model by a third party — its transformer deepened from 28 to",
        "40 blocks of the same width (about 2.9B parameters) — converted into",
        "the WebGPU inference runtime **Karume**'s container format (a `.krm` part sequence whose",
        "first part carries the graph and model descriptors).",
        RUNTIME_SENTENCE,
        "",
        *quotation(ANIMA_2_9B_QUOTE, "Its card"),
        "",
        f"- Ordinary many-step sampling — **{defaults['steps']} steps / guidance"
        f" {defaults['guidanceScale']}** by default. Classifier-free guidance is on, which is",
        "  what makes the **negative prompt take effect**. The default is inside the upstream",
        f"  card's recommendation, {ANIMA_2_9B_UPSTREAM_RECOMMENDATION}; pass `steps` /",
        "  `guidanceScale` to move within it.",
        "- The text encoder, VAE and tokenizers are the official Anima ones, shared with",
        "  [hdae/karume-anima](https://huggingface.co/hdae/karume-anima).",
        "- Not readable by diffusers (it's a different container with an embedded graph); the"
        f" reader is a pipeline that implements `{SUPPORTED_PIPELINE}`.",
        f"- Exporter used for the conversion: `{manifest['generator']}`. The distribution manifest"
        f" is `karume.json` (`{manifest['format']}`).",
    ]


def _usage(manifest: Mapping[str, Any], repo: str) -> list[str]:
    """Policy of the Usage example: keep the minimal working form, and **list the optionals an
    ordinary use case is likely to need as commented-out lines** (the selectable values are listed
    in the same line's comment — derived from the manifest, so the list follows as models / quants
    are added). The reader takes the next step just by uncommenting.

    NOTE: `fromAssets` is **not shown** (ruling of 2026-08-29). The split distribution can be read
    now too (X2-101), but that surface is for local debugging and assumes you hold the bytes
    yourself; the ordinary entry point for a reader using HF is `fromPretrained`. Listing both
    would make the reader decide "which one to use".
    """
    model_name = manifest["defaultModel"]
    model = default_model(manifest)
    quant = model["defaultQuant"]
    model_names = " / ".join(sorted(manifest["models"]))
    quant_names = " / ".join(sorted(model["quants"]))
    defaults = model["pipelineConfig"]["defaults"]
    resolution = defaults["resolution"]
    guidance = defaults["guidanceScale"]
    steps_note = (
        "the model is distilled for few-step sampling"
        if guidance == 1
        else "more steps trade time for detail"
    )
    cfg_lines = (
        [
            CFG_NOTE,
            "  // It is skipped at guidanceScale 1, where a negativePrompt is refused rather than",
            "  // silently ignored, so the two lines below only make sense together:",
            "  // guidanceScale: 5,",
            f'  // negativePrompt: "{defaults["negativePrompt"]}",',
        ]
        if guidance == 1
        else [
            CFG_NOTE,
            "  // It is on by default here, which is what makes the negative prompt take effect:",
            f"  // guidanceScale: {guidance}, // default",
            f'  // negativePrompt: "{defaults["negativePrompt"]}", // default',
        ]
    )
    return [
        "## Usage",
        "",
        "```ts",
        'import { encodePng } from "jsr:@karume/models";',
        'import { Pipeline } from "jsr:@karume/models/anima";',
        "",
        *from_pretrained(
            "Pipeline",
            repo,
            [
                f'  // model: "{model_name}", // default — available: {model_names}',
                f'  // quant: "{quant}", // default — available: {quant_names}',
            ],
            disposable="await using",
        ),
        "",
        "const image = await pipeline.generate({",
        '  prompt: "1girl, solo, long hair, blue eyes, school uniform, masterpiece",',
        "",
        f"  // steps: {defaults['steps']}, // default — {steps_note}",
        f"  // {RESOLUTION_NOTE}",
        *RESOLUTION_EXTRAPOLATION_NOTE,
        f"  // resolution: {{ width: {resolution['width']},"
        f" height: {resolution['height']} }}, // default",
        "",
        *cfg_lines,
        "",
        "  seed: 42, // same seed + same request → same image",
        "});",
        "",
        "const png = await encodePng(image.data, image.width, image.height);",
        'await Deno.writeFile("anima.png", png);',
        "```",
        "",
        "Weights are fetched once and cached (verified against `karume.json`'s `size` / `sha256`).",
        *settings_query("Pipeline"),
    ]


def _defaults(model: Mapping[str, Any]) -> list[str]:
    defaults = model["pipelineConfig"]["defaults"]
    resolution = defaults["resolution"]
    guidance = defaults["guidanceScale"]
    lines = [
        "### Defaults",
        "",
        "Any knob not passed to `generate()` is filled in from the manifest's defaults.",
        "",
        f"- **steps**: {defaults['steps']}",
        f"- **guidanceScale**: {guidance}",
        f"- **resolution**: {resolution['width']} × {resolution['height']}",
        f"- **negativePrompt**: `{defaults['negativePrompt']}`",
    ]
    if guidance == 1:
        lines += [
            "",
            f"At guidance {guidance}, the second CFG branch is skipped, so"
            " **the negative prompt is not used**",
            "(it only takes effect once guidance is raised).",
        ]
    return lines


def _upstream_model(name: str) -> UpstreamModel:
    """The origin of model `name` (the title's house sentence and the origins section read the
    same one); a model without one fails the render."""
    upstream = UPSTREAM_MODELS.get(name)
    if upstream is None:
        raise ValueError(f"Model {name!r} has no origin in card.py — cannot write its attribution")
    return upstream


#: The URL prefix of an HF repository (a source under it is named by its repository ID).
_HF_URL = "https://huggingface.co/"


def _source(upstream: UpstreamModel) -> str:
    """Where a model was converted from, as a plain-text link, with what pins its bytes: the
    commit of an HF source, the version of a source without commits (nothing is guessed for a row
    that records neither)."""
    if upstream.source.startswith(_HF_URL):
        repo = upstream.source.removeprefix(_HF_URL)
        return hf_link(repo) if upstream.revision is None else pinned(repo, upstream.revision)
    link = f"[{upstream.source.removeprefix('https://')}]({upstream.source})"
    return link if upstream.version is None else f"{link} (version `{upstream.version}`)"


#: The changes this repository made, as the attribution section sums them up (the notice lists
#: them in full — `anima.distribution`); the same for the three repositories, whose notices add only
#: what their models are.
ANIMA_CHANGES = (
    f"{changes_made_here()} conversion into the Karume container",
    "  format, and an int8-quantized series of the transformer beside the bf16 one; the bf16",
    "  series of every component keeps the upstream BF16 values unchanged. No retraining and no",
    "  fine-tuning.",
)


def _model_lines(name: str) -> list[str]:
    """One model of the repository: what it is, who made it, and where it was converted from (with
    its pin), followed by the permissions its source page lists when it has any."""
    upstream = _upstream_model(name)
    converted = "" if upstream.file is None else f"`{upstream.file}` of "
    permissions = (
        f" Permissions listed on the source page (as of {PERMISSIONS_RETRIEVED}):"
        if upstream.permissions
        else ""
    )
    return [
        f"- **`{name}`** — {upstream.title}, by {upstream.author}: {converted}"
        f"{_source(upstream)}.{permissions}",
        *(f"  - `{key}`: {value}" for key, value in upstream.permissions),
    ]


def _attribution(manifest: Mapping[str, Any], intro: tuple[str, ...]) -> list[str]:
    """The attribution section: where each model of the repository comes from, then the license
    terms — the **combination** of the upstream redistribution terms and the third-party
    fine-tunes' permissions — the changes and the upstream cards.

    MUST: the models come from the manifest — holding the origin table independently of the
    assembly arguments means that the day the repository is assembled with one model left out, a
    card carrying "the attribution of a model that is not included" goes out.

    MUST: **keep the manifest's order too** (do not sort by name). `karume.modelcard` builds the
    `models` table and the per-model sections in manifest order, so sorting only here mixes two
    orders in the same card (it actually happened — `anima-copycat-…` came first and was pointed
    out, 2026-08-22). The manifest order is the assembly order itself, with the default model
    first, and it is also the order recommended to the reader.

    The Attribution Notice is also shown verbatim in the card (the display requirement of §3(b)),
    and the statement of the rights grant in the latter half of §3(a)
    ({@link RIGHTS_GRANT_STATEMENT}) is emitted from the same single constant as `NOTICE.md`.
    """
    fine_tunes = [name for name in manifest["models"] if UPSTREAM_MODELS[name].permissions]
    same_license = [
        name
        for name in fine_tunes
        if dict(UPSTREAM_MODELS[name].permissions).get("allowDifferentLicense") == "false"
    ]
    lines = [
        "## Base weights and attribution",
        "",
        *intro,
        "",
        *(line for name in manifest["models"] for line in _model_lines(name)),
        "",
        "Every model here derives from the CircleStone Anima base model and is licensed",
        f"**{ANIMA_METADATA.license_name}** v1.2 (non-commercial use only). This repository ships",
        "`LICENSE.md` (the full text of that license, followed by the text of",
        f"**{NVIDIA_LICENSE_NAME}**) and `NOTICE.md` (these attribution notices plus the list of",
        "modifications).",
        "",
        RIGHTS_GRANT_STATEMENT,
        "",
        ATTRIBUTION_NOTICE,
        "",
        NVIDIA_NOTICE,
        "",
        "- Outputs you generate are yours to use for any purpose, including commercially",
        "  (license §2(e)); the non-commercial restriction applies to the model weights and",
        "  derivatives, not to outputs.",
    ]
    if fine_tunes:
        lines += [
            "- The community fine-tunes are redistributed under the permissions their source"
            " pages state",
            "  (listed per model above); those permissions do not widen the base model's license.",
        ]
    if same_license:
        listed = ", ".join(f"`{name}`" for name in same_license)
        lines += [
            f"- {listed}: the source page sets `allowDifferentLicense` to false, so this"
            " redistribution",
            "  keeps the same terms — do not relicense it.",
        ]
    lines += [
        "- This is not an official product of CircleStone Labs LLC, and it is not endorsed,"
        " approved or",
        "  validated by CircleStone Labs LLC.",
        *ANIMA_CHANGES,
        *upstream_cards(_upstream_card_links(manifest)),
    ]
    return lines


def notice_upstreams(models: Sequence[str]) -> list[str]:
    """How `NOTICE.md` names the upstreams of `models` (`anima.distribution.notice_markdown`): each
    HF source and the base model's Diffusers repository by its repository ID in code font, a
    source without one by its title and page address — the upstreams `base_model` and the house
    sentence name, in the same order."""
    off_hub = [
        f"{upstream.title} (`{upstream.source.removeprefix('https://')}`)"
        for upstream in (_upstream_model(name) for name in models)
        if not upstream.source.startswith(_HF_URL)
    ]
    repos = [
        upstream.source.removeprefix(_HF_URL)
        for upstream in (_upstream_model(name) for name in models)
        if upstream.source.startswith(_HF_URL)
    ]
    return [
        *off_hub,
        *(f"`{repo}`" for repo in dict.fromkeys([*repos, *ANIMA_METADATA.base_model])),
    ]


def _upstream_card_links(manifest: Mapping[str, Any]) -> list[str]:
    """Links to the card of every redistributed upstream: the source page of each model that is
    not on the Hub (manifest order), then the `base_model` repositories."""
    off_hub = [
        f"[{upstream.source.removeprefix('https://')}]({upstream.source})"
        for upstream in (_upstream_model(name) for name in manifest["models"])
        if not upstream.source.startswith(_HF_URL)
    ]
    return [*off_hub, *(hf_link(repo) for repo in _anima_metadata(manifest).base_model)]


#: Introduction of the attribution section (the facts differ per repository).
#: Where the shared components come from (the text encoder, VAE and tokenizers of the base model's
#: Diffusers repository, at the commit they were read at).
_SHARED_COMPONENTS = (
    "The text encoder, VAE and tokenizers are those of"
    f" {pinned(ANIMA_METADATA.base_model[0], ANIMA_BASE_REVISION)}"
)
OFFICIAL_ORIGINS_INTRO = (
    "Each model below is an official CircleStone release — the Anima base model itself or an",
    "official variant of it.",
    f"{_SHARED_COMPONENTS}, shared across them.",
)
EXTRA_ORIGINS_INTRO = (
    "Each model below is a community fine-tune of the CircleStone Anima base model.",
    f"{_SHARED_COMPONENTS}, shared with the official repository",
    "([hdae/karume-anima](https://huggingface.co/hdae/karume-anima)) through pinned",
    "cross-repository references in `karume.json`.",
)
ANIMA_2_9B_ORIGINS_INTRO = (
    "The model below is a third party's layer expansion of the CircleStone Anima base model,",
    "not an official CircleStone release.",
    f"{_SHARED_COMPONENTS} (the official ones), shared with the official repository",
    "([hdae/karume-anima](https://huggingface.co/hdae/karume-anima)) through pinned",
    "cross-repository references in `karume.json`.",
)


def _introduction(manifest: Mapping[str, Any], title: str) -> list[str]:
    """The title and the house sentence: the models whose source is not on the Hub by their titles
    and authors (the community fine-tunes, manifest order), then the `base_model` repositories with
    their publishers ({@link _anima_metadata} — the sentence follows the front matter).

    The §3(d) non-endorsement sentence of the License section stays as the licence words it; this
    one does not replace it.
    """
    off_hub = [
        Upstream(upstream.title, upstream.author)
        for upstream in (_upstream_model(name) for name in manifest["models"])
        if not upstream.source.startswith(_HF_URL)
    ]
    return introduction(title, [*off_hub, *hf_upstreams(_anima_metadata(manifest).base_model)])


def _anima_metadata(manifest: Mapping[str, Any]) -> CardMetadata:
    """The front matter of the repository the manifest describes: `base_model` lists the HF
    repository each model was converted from (manifest order) and the base model's Diffusers
    repository, the source of the text encoder, VAE and tokenizers every model runs — stored here
    or fetched from `karume-anima`. A model whose source is not on the Hub (a community fine-tune)
    has no repository to list; the house sentence names it by its title ({@link _introduction}).

    The relation stays `quantized` (re-encoded, an int8 series beside the bf16 one), and the
    license is the CircleStone one, linked to the text the repository bundles.
    """
    repos = [
        upstream.source.removeprefix(_HF_URL)
        for upstream in (_upstream_model(name) for name in manifest["models"])
        if upstream.source.startswith(_HF_URL)
    ]
    return replace(
        ANIMA_METADATA, base_model=tuple(dict.fromkeys([*repos, *ANIMA_METADATA.base_model]))
    )


def render_base_card(
    manifest: Mapping[str, Any],
    repo: str,
    abbreviations: Mapping[str, str],
    host_assets: Mapping[FileRefKey, int] = {},
) -> str:
    """The `README.md` body of the official repository's distribution (CircleStone's 5 variants).

    `abbreviations` maps the component-override tokens of preset names (source of truth:
    `anima.distribution` — ADR 0074 decision 4). It is a fact absent from the manifest, so it is
    taken as an argument rather than copied as a constant.
    """
    require_pipeline(manifest, SUPPORTED_PIPELINE)
    return render(
        (
            frontmatter(_anima_metadata(manifest)),
            _introduction(manifest, ANIMA_OFFICIAL_TITLE),
            _official_overview(manifest),
            [""],
            _attribution(manifest, OFFICIAL_ORIGINS_INTRO),
            [""],
            models(manifest),
            [""],
            _usage(manifest, repo),
            *model_sections(
                manifest,
                (partial(quants, abbreviations=abbreviations, host_assets=host_assets), _defaults),
            ),
        )
    )


def render_extra_card(
    manifest: Mapping[str, Any],
    repo: str,
    abbreviations: Mapping[str, str],
    host_assets: Mapping[FileRefKey, int] = {},
) -> str:
    """The `README.md` body of the extra repository's distribution (third-party fine-tunes)."""
    require_pipeline(manifest, SUPPORTED_PIPELINE)
    return render(
        (
            frontmatter(_anima_metadata(manifest)),
            _introduction(manifest, ANIMA_EXTRA_TITLE),
            _extra_overview(manifest),
            [""],
            _attribution(manifest, EXTRA_ORIGINS_INTRO),
            [""],
            models(manifest),
            [""],
            _usage(manifest, repo),
            *model_sections(
                manifest,
                (partial(quants, abbreviations=abbreviations, host_assets=host_assets), _defaults),
            ),
        )
    )


def render_2_9b_card(
    manifest: Mapping[str, Any],
    repo: str,
    abbreviations: Mapping[str, str],
    host_assets: Mapping[FileRefKey, int] = {},
) -> str:
    """The `README.md` body of the 2.9B repository's distribution (Anima-2.9B).

    The house sentence names the repositories of its `base_model` ({@link _anima_metadata}) — the
    model's author and CircleStone, the source of the shared components; the License section
    states CircleStone's non-endorsement in the licence's words besides.
    """
    require_pipeline(manifest, SUPPORTED_PIPELINE)
    return render(
        (
            frontmatter(_anima_metadata(manifest)),
            _introduction(manifest, ANIMA_2_9B_TITLE),
            _2_9b_overview(manifest),
            [""],
            _attribution(manifest, ANIMA_2_9B_ORIGINS_INTRO),
            [""],
            models(manifest),
            [""],
            _usage(manifest, repo),
            *model_sections(
                manifest,
                (partial(quants, abbreviations=abbreviations, host_assets=host_assets), _defaults),
            ),
        )
    )
