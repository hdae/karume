"""The model card (`README.md`) of the gemma4 distribution — a pure function derived by machine
from the manifest.

SPEC: docs/spec/distribution-cards.md#the-model-card

The general-purpose rendering parts (frontmatter, model list, quant table, assembling the
sections) live in `karume.modelcard`. What lives here is **the gemma4-specific facts** only:
attribution (source, license) and what this pipeline's card says.

Attribution is **determined by the model name alone** ({@link GEMMA4_UPSTREAM}), so it is not
split into a profile axis — splitting it would let an operator make the mix-up "ship another
checkpoint under another attribution".

License policy (the maintainer's ruling of 2026-09-01 — the top of `gemma4/README.md`): upstream
is **Apache 2.0**, and the card carries the Apache 2.0 attribution and a link to the license text,
and **points to the upstream model card for the details of use** (this project does not keep that
information). The card names the license by its HF identifier and links the text through the
shared wording (`karume.modelcard.APACHE_LICENSE_REFERENCE`), and its front matter links the
license page Google's cards link (`_shared.upstream.GEMMA_LICENSE_PAGE`). The files with the
redistribution terms (`LICENSE.md` / `NOTICE.md`) are placed at the distribution repository's root
by `gemma4.distribution.gemma4_root_files`, not by the card.

MUST: **every number, download size, quant table and dtype label is derived from the manifest**
(the same MUST of `karume.modelcard` applies unchanged). The only constants this module may hold
are facts that **do not exist in the manifest**.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

from _shared.upstream import GEMMA_LICENSE_PAGE, hf_upstreams
from karume.modelcard import (
    APACHE_LICENSE_REFERENCE,
    APACHE_MODIFICATION_CLAUSE,
    RUNTIME_SENTENCE,
    CardMetadata,
    FileRefKey,
    Measurement,
    UpstreamQuote,
    changes_made_here,
    default_model,
    from_pretrained,
    frontmatter,
    hf_link,
    introduction,
    knob,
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

if TYPE_CHECKING:
    from .sources import HubPin

#: The pipeline contract this template can describe (ADR 0041 §2 — per model).
GEMMA4_SUPPORTED_PIPELINE = "gemma4/1"

#: The HF pipeline tag. The distribution carries **only the text decoder**, so it cannot claim the
#: upstream card's `any-to-any` (which includes the image and audio towers).
GEMMA4_PIPELINE_TAG = "text-generation"

#: The title names only **what this distribution carries**. MUST: do not bake a model's spelling
#: (`E2B` and the like) into it — gemma4 is one repository per family (ADR 0092 decision 1) and the
#: models listed in the manifest can grow, so a title that names one model becomes false on the day
#: another model is added. The spellings to name are read from the manifest by
#: {@link _gemma4_upstream_spellings}.
GEMMA4_TITLE = "Gemma 4 Text Decoder — Karume"

#: Model name → the HF repository ID of the upstream checkpoint. **This one table is the only
#: record of "which model is which weights"**, and `gemma4.distribution` derives the series names /
#: input directory names from it. A model name it does not list cannot be attributed, so the card
#: fails instead of rendering.
GEMMA4_UPSTREAM: Mapping[str, str] = {
    "e2b": "google/gemma-4-E2B-it",
    "e4b": "google/gemma-4-E4B-it",
    "12b": "google/gemma-4-12B-it",
    "26b": "google/gemma-4-26B-A4B-it",
}

#: Model → the checkpoint its weights are read from, for a model whose weights do not come from its
#: {@link GEMMA4_UPSTREAM} repository. 12B's are Google's quantization-aware-trained (QAT) Q4_0
#: checkpoint — "half-precision weights extracted from the QAT pipeline, for custom downstream
#: compilation", whose README front matter names `google/gemma-4-12B-it` as `base_model` and says
#: `license: apache-2.0`. {@link GEMMA4_UPSTREAM} stays the base model, and the source of the
#: tokenizer, the chat template and the generation defaults (`gemma4.sources.HUB_PINS`).
GEMMA4_WEIGHTS_UPSTREAM: Mapping[str, str] = {
    "12b": "google/gemma-4-12B-it-qat-q4_0-unquantized",
    "26b": "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized",
}

#: Model → Google's q4_0 quantization-aware-trained checkpoint of its `-it` model (README front
#: matter at the pinned revisions: `license: apache-2.0`, `base_model` the regular `-it` model).
#: Same architecture and config as the regular checkpoint; every 2-D text weight lies on a q4_0
#: grid (`gemma4.export_product_qat`). Unlike the regular checkpoints, the KV-shared layers carry
#: no k / v residues. Read by `gemma4.sources.QAT_PINS` and attributed by the q4_0 QAT line's card
#: ({@link render_gemma4_qat_q4_0_model_card}).
GEMMA4_QAT_WEIGHTS_UPSTREAM: Mapping[str, str] = {
    "e2b": "google/gemma-4-E2B-it-qat-q4_0-unquantized",
    "e4b": "google/gemma-4-E4B-it-qat-q4_0-unquantized",
}

#: Model → the weights of its q4_0 QAT line (the line `karume-gemma4-qat` ships): E2B / E4B's
#: QAT checkpoints ({@link GEMMA4_QAT_WEIGHTS_UPSTREAM}) and 12B's one line, whose weights are
#: already its QAT checkpoint ({@link GEMMA4_WEIGHTS_UPSTREAM} — `gemma4.sources.QAT_TARGET_PINS`
#: pairs them the same way).
GEMMA4_QAT_Q4_0_WEIGHTS_UPSTREAM: Mapping[str, str] = {
    **GEMMA4_QAT_WEIGHTS_UPSTREAM,
    "12b": GEMMA4_WEIGHTS_UPSTREAM["12b"],
    "26b": GEMMA4_WEIGHTS_UPSTREAM["26b"],
}

#: Model → Google's q4_0 quantization-aware-trained MTP drafter (the "assistant") of its QAT
#: target ({@link GEMMA4_QAT_Q4_0_WEIGHTS_UPSTREAM}). Google's model card: with a QAT target, the
#: assistant "must also be a QAT checkpoint with the same precision" — the regular E2B assistant
#: ({@link GEMMA4_DRAFTER_UPSTREAM}) does not pair with the QAT line. Read by
#: `gemma4.sources.QAT_DRAFTER_PINS`; the q4_0 QAT line ships every one of them.
GEMMA4_QAT_DRAFTER_UPSTREAM: Mapping[str, str] = {
    "e2b": "google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant",
    "e4b": "google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant",
    "12b": "google/gemma-4-12B-it-qat-q4_0-unquantized-assistant",
    "26b": "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant",
}

#: Models whose text decoder carries per-layer embeddings (PLE — container assets the host
#: gathers). 12B has none (`text_config.hidden_size_per_layer_input` is 0 and its class,
#: `gemma4_unified`, has no PLE branch). A checkpoint fact the manifest does not carry (the PLE
#: sits inside the `model` container), so the card keeps it here; `gemma4.distribution.gemma4_plan`
#: checks it against the upstream config of every model it assembles, so the two cannot drift.
GEMMA4_PLE_MODELS: frozenset[str] = frozenset({"e2b", "e4b"})

#: Models whose text decoder routes every layer through a block of experts (26B A4B — upstream's
#: `enable_moe_block`; ADR 0145). A checkpoint fact like {@link GEMMA4_PLE_MODELS}: the expert
#: weights are the one weight of the q4_0 QAT line stored with f16 steps, which the card and the
#: notice state, and 26B has its own export script (`gemma4.export_moe`).
GEMMA4_MOE_MODELS: frozenset[str] = frozenset({"26b"})

#: The storage of the upstream checkpoints' weights (BF16). A manifest `weights` dtype label other
#: than this one is a weight re-encoded in another storage form ({@link _gemma4_relation}); the
#: regular line's main model stores exactly this one ({@link _gemma4_storage_lines}).
GEMMA4_CHECKPOINT_DTYPE = "bf16"

#: Model → what the upstream checkpoint carries besides the text decoder (never read here, never
#: shipped, unless the manifest declares its {@link GEMMA4_VISION_ROLE} — {@link
#: _gemma4_front_end_bullet}). E2B / E4B hold vision and audio encoder towers; 12B is encoder-free
#: and projects image patches and audio frames into the embedding space through lightweight linear
#: layers (upstream model card at the pinned revision). Key set = {@link GEMMA4_UPSTREAM} (tests).
GEMMA4_FRONT_ENDS: Mapping[str, str] = {
    "e2b": "vision and audio towers",
    "e4b": "vision and audio towers",
    "12b": "encoder-free vision and audio embedders",
    "26b": "a vision tower",
}

#: The role name of the MTP drafter's weights (the key in the manifest's `weights`). The card reads
#: "the models that carry a drafter" from this manifest key, so the canonical spelling lives here
#: and `gemma4.distribution` imports it (to keep the distribution → card direction one-way).
GEMMA4_DRAFTER_ROLE = "drafter"
#: The role name of the encoder-free vision embedder's weights (12B of the q4_0 QAT line —
#: `gemma4.export_vision`); like the drafter's, the card reads who carries it from the manifest.
GEMMA4_VISION_ROLE = "vision"
#: The main model's weights role (the spelling `gemma4.distribution.GEMMA4_ROLE` imports — the card
#: reads the storage of the main model from it, {@link _gemma4_storage_lines}).
GEMMA4_MODEL_ROLE = "model"

#: Model name → the upstream of its MTP drafter (ADR 0096 step 2). Kept apart from the attribution
#: table (model name → upstream) — one model is built from two upstream checkpoints.
#: **A model not in this table ships no drafter** (`gemma4.distribution` decides from this table
#: whether the drafter role exists). Being redistributed, it falls under the Apache 2.0 §4(b)
#: notice, and this is the one place of the canonical spelling (read by the pins
#: `gemma4.sources.REGULAR_DRAFTER_PINS` and the prose of `NOTICE.md`).
GEMMA4_DRAFTER_UPSTREAM: Mapping[str, str] = {
    "e2b": "google/gemma-4-E2B-it-assistant",
    "e4b": "google/gemma-4-E4B-it-assistant",
}

#: The devices of the Gemma 4 measurements behind the cards' notes, with the runtime the records
#: name (the bench runs under Node 24 with Dawn on Vulkan, and Chrome on Windows (D3D12) and macOS
#: (Metal) — research 2026-11-19 §1, research 2026-11-06 and 2026-11-10 §2 for the RTX 3080 Ti).
_GEMMA4_RTX_3080_TI = "NVIDIA GeForce RTX 3080 Ti, Node with Dawn"
_GEMMA4_RTX_5070_TI = "NVIDIA GeForce RTX 5070 Ti, Chrome"
_GEMMA4_APPLE_M2 = "Apple M2, Chrome"
_GEMMA4_APPLE_M5 = "Apple M5, Chrome"


def _bf16_fast_decode(device: str, fast: str, reference: str, runs: str = "") -> Measurement:
    """What `bf16-fast` measured against `bf16` on one device on 2026-11-19 (`fast` and
    `reference` are the decode ms per token of the two presets)."""
    return Measurement(
        "bf16-fast",
        f"without the drafter, the median decode took {fast} ms per token against {reference} ms"
        f" with `bf16`{runs}, over 96 greedy tokens with the two presets interleaved and the same"
        " tokens from both",
        device,
        "2026-11-19",
    )


#: Model → what its presets measured, written under its quant table (the maintainer's ruling of
#: 2026-11-27: a measurement is a note naming its device and date, never a preset's description).
#: Source: research 2026-11-19 §2 (perf-ledger K-110 — the workbench's `gemma4-bench` entry:
#: greedy, a 21-token prompt and 96 new tokens, the two presets interleaved over four rounds in one
#: process, the median decode ms/token of the eight warm chats; each device ran its own geometry
#: table, the Apple M5 the default profile). Neither model's decode with its drafter was measured
#: against `bf16-fast` then, so each note names the decode measured: "without the drafter" (the
#: maintainer's ruling of 2026-11-27). E2B's first record with the drafter (2026-11-26, one run on
#: the RTX 3080 Ti) is not evidence for a card (perf-ledger K-110).
GEMMA4_MEASUREMENTS: Mapping[str, tuple[Measurement, ...]] = {
    "e2b": (
        _bf16_fast_decode(
            _GEMMA4_RTX_3080_TI, "12.97 and 12.07", "16.70 and 16.47", " in two runs"
        ),
        _bf16_fast_decode(_GEMMA4_RTX_5070_TI, "9.96", "19.12"),
        _bf16_fast_decode(_GEMMA4_APPLE_M2, "60.77", "65.36"),
        _bf16_fast_decode(_GEMMA4_APPLE_M5, "44.77", "48.49"),
    ),
    "e4b": (
        _bf16_fast_decode(
            _GEMMA4_RTX_3080_TI, "18.28 and 21.35", "32.23 and 29.68", " in two runs"
        ),
        _bf16_fast_decode(_GEMMA4_RTX_5070_TI, "16.57", "32.71"),
        _bf16_fast_decode(_GEMMA4_APPLE_M2, "113.89", "119.90"),
        _bf16_fast_decode(_GEMMA4_APPLE_M5, "90.93", "98.61"),
    ),
}

#: License (checked first-hand on 2026-09-01 — the README frontmatter of the checkpoint snapshot
#: says `license: apache-2.0`, and its `license_link` target carries the Apache 2.0 text).
GEMMA4_LICENSE = "apache-2.0"


def _gemma4_metadata(manifest: Mapping[str, Any]) -> CardMetadata:
    """Build the frontmatter from the models listed in the manifest (`base_model` is every
    redistributed upstream).

    MUST: do not render for an unknown model name — silently dropping a model missing from the
    attribution table quietly emits a card one `base_model` short (= a redistribution that does
    not name its source).
    """
    upstream: list[str] = []
    for name in manifest["models"]:
        if name not in GEMMA4_UPSTREAM:
            raise ValueError(
                f"model '{name}' has no upstream in the attribution table"
                f" (known: {sorted(GEMMA4_UPSTREAM)}) — a card that cannot name its source is not"
                " drawn"
            )
        upstream.append(GEMMA4_UPSTREAM[name])
    # MUST: the drafter's upstream goes into `base_model` too — two checkpoints are redistributed,
    # and dropping one is "a redistribution that does not name its source" (the MUST of
    # `GEMMA4_DRAFTER_UPSTREAM`). Conversely, the drafter of a model that carries none is not named
    # (an upstream that is not shipped is not written as a source).
    upstream.extend(_gemma4_drafter_upstreams(manifest))
    return CardMetadata(
        pipeline_tag=GEMMA4_PIPELINE_TAG,
        base_model=tuple(upstream),
        base_model_relation=_gemma4_relation(manifest),
        license=GEMMA4_LICENSE,
        # NOTE: `license_link` is the field HF reads with `license: other`, but it is set to the
        # spelling **the upstream card itself writes next to the SPDX identifier** (so that readers
        # reach the same single license URL as upstream — the 2026-09-01 license policy).
        license_link=GEMMA_LICENSE_PAGE,
        tags=(GEMMA4_PIPELINE_TAG, "webgpu", "gemma", "llm"),
    )


def _gemma4_relation(manifest: Mapping[str, Any]) -> str | None:
    """`base_model_relation`: `quantized` when the manifest stores some weight in another storage
    than the checkpoints' own bf16 (E2B's int8 drafter), else none — a distribution that keeps the
    storage form is none of the Hub's relations (`karume.modelcard.CardMetadata`)."""
    stored = {
        dtype
        for model in manifest["models"].values()
        for dtypes in model["weights"].values()
        for dtype in dtypes
    }
    return "quantized" if stored - {GEMMA4_CHECKPOINT_DTYPE} else None


def _gemma4_drafter_upstreams(manifest: Mapping[str, Any]) -> list[str]:
    """The drafter upstreams of the models whose manifest entry **actually carries** a drafter
    (in the models' order — {@link _gemma4_drafters})."""
    return [upstream for _, upstream in _gemma4_drafters(manifest)]


def _gemma4_drafters(manifest: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(model, drafter upstream) for every model whose manifest entry **actually carries** a
    drafter (in the models' order).

    Whether a drafter exists differs per model (one outside the table ships none), so it is read
    from the manifest's `weights` (the MUST that the card's numbers and facts come from the
    manifest — module docstring).

    MUST: do not render for a model that carries a drafter but is not in the upstream table — it
    would be a redistribution that cannot name its source (the same reason as the attribution
    table's check in {@link _gemma4_metadata}).
    """
    drafters: list[tuple[str, str]] = []
    for name, model in manifest["models"].items():
        if GEMMA4_DRAFTER_ROLE not in model["weights"]:
            continue
        if name not in GEMMA4_DRAFTER_UPSTREAM:
            raise ValueError(
                f"model '{name}' carries a drafter, but its drafter upstream is not in the table"
                f" (known: {sorted(GEMMA4_DRAFTER_UPSTREAM)}) — a card that cannot name its source"
                " is not drawn"
            )
        drafters.append((name, GEMMA4_DRAFTER_UPSTREAM[name]))
    return drafters


def _gemma4_upstream_spellings(
    manifest: Mapping[str, Any], upstream: Mapping[str, str] = GEMMA4_UPSTREAM
) -> str:
    """The upstreams the prose names, each a link (`karume.modelcard.hf_link`) — read from the
    manifest for **the models this distribution actually carries** only.

    `upstream` is the line's attribution table (the base models for the regular line, the QAT
    checkpoints for the q4_0 QAT line — {@link GEMMA4_QAT_Q4_0_WEIGHTS_UPSTREAM}).

    MUST: do not bake model spellings into the prose (the same reason as {@link GEMMA4_TITLE}'s
    MUST).
    """
    return " / ".join(hf_link(upstream[name]) for name in manifest["models"])


def _spell_models(names: Iterable[str]) -> str:
    return " / ".join(f"`{name}`" for name in names)


def _gemma4_ple_bullet(manifest: Mapping[str, Any]) -> list[str]:
    """The overview's per-layer-embedding bullet, per model when the manifest mixes PLE and
    PLE-free models (the text of an all-PLE manifest — E2B / E4B — is the one it always was)."""
    names = list(manifest["models"])
    carriers = [name for name in names if name in GEMMA4_PLE_MODELS]
    if carriers == names:
        return [
            "- **Per-layer embeddings are container assets, not graph weights.** They are gathered",
            "  on the host and handed to the graph as an input, which keeps them out of the GPU's",
            "  resident set; the loader reads only the vocabulary ranges a conversation actually",
            "  touches.",
        ]
    others = _spell_models(name for name in names if name not in GEMMA4_PLE_MODELS)
    if not carriers:
        return [
            f"- **No per-layer embeddings**: {others} has none, so every weight is a graph weight."
        ]
    return [
        f"- **Per-layer embeddings** ({_spell_models(carriers)}) **are container assets, not graph",
        "  weights.** They are gathered on the host and handed to the graph as an input, which",
        "  keeps them out of the GPU's resident set; the loader reads only the vocabulary ranges a",
        f"  conversation actually touches. {others} has no per-layer embeddings.",
    ]


def _gemma4_vision_models(manifest: Mapping[str, Any]) -> list[str]:
    """The models whose manifest entry carries the vision embedder (the manifest says which, the
    {@link _gemma4_drafter_upstreams} rule)."""
    return [
        name for name, model in manifest["models"].items() if GEMMA4_VISION_ROLE in model["weights"]
    ]


def _gemma4_front_end_bullet(manifest: Mapping[str, Any]) -> list[str]:
    """The overview's bullet on images and audio (one sentence when every model's checkpoint
    carries the same kind of multimodal front end — the E2B / E4B text — else one clause per kind;
    a model whose entry carries the vision embedder gets its own sentence)."""
    vision = _gemma4_vision_models(manifest)
    by_kind: dict[str, list[str]] = {}
    for name in manifest["models"]:
        if name not in vision:
            by_kind.setdefault(GEMMA4_FRONT_ENDS[name], []).append(name)
    if vision:
        lines = [
            f"- **Image input ({_spell_models(vision)})**: the encoder-free vision embedder ships"
            f" as the `{GEMMA4_VISION_ROLE}` weights, in the",
            "  checkpoint's bf16 values, and is fetched only when asked for. The audio embedder",
            "  was not read, so audio is not taken.",
        ]
        if by_kind:
            kinds = "; ".join(
                f"{kind} for {_spell_models(names)}" for kind, names in by_kind.items()
            )
            lines += [
                f"- **Not multimodal for the others.** Their checkpoints also carry {kinds}; this",
                "  distribution contains none of them, and they cannot take images or audio.",
            ]
        return lines
    if len(by_kind) == 1:
        return [
            "- **Not multimodal here.** The published checkpoint also carries"
            f" {next(iter(by_kind))};",
            "  this distribution contains neither, and cannot take images or audio.",
        ]
    kinds = "; ".join(f"{kind} for {_spell_models(names)}" for kind, names in by_kind.items())
    return [
        "- **Not multimodal here.** The published checkpoints also carry multimodal front ends",
        f"  ({kinds}); this distribution contains none of them, and cannot take images or audio.",
    ]


def _gemma4_position_limits(manifest: Mapping[str, Any]) -> str:
    """The overview's position limit: one number when every model declares the same (the E2B /
    E4B text), else one per model (12B declares 262144, E2B / E4B 131072)."""
    by_limit: dict[int, list[str]] = {}
    for name, model in manifest["models"].items():
        by_limit.setdefault(model["pipelineConfig"]["maxPosition"], []).append(name)
    if len(by_limit) == 1:
        return f"{next(iter(by_limit))} (the model's declared position limit)"
    limits = ", ".join(f"{limit} for {_spell_models(names)}" for limit, names in by_limit.items())
    return f"the model's declared position limit ({limits})"


def _gemma4_overview(
    manifest: Mapping[str, Any],
    upstream: Mapping[str, str] = GEMMA4_UPSTREAM,
    extra: Sequence[str] = (),
) -> list[str]:
    """The overview; `upstream` names the line's checkpoints ({@link _gemma4_upstream_spellings})
    and `extra` is the line's own bullets, placed after the tokenizer bullet."""
    config = default_model(manifest)["pipelineConfig"]
    seeing = sorted(
        name for name, model in manifest["models"].items() if "vision" in model["weights"]
    )
    decoder = (
        "the **text decoder** of"
        if not seeing
        else f"the **text decoder** and {_spell_models(seeing)}'s **vision embedder** of"
    )
    io = (
        "String in, string out."
        if not seeing
        else f"Messages in (images on {_spell_models(seeing)}), text out."
    )
    return [
        "## What is this",
        "",
        f"A chat distribution: {decoder} {_gemma4_upstream_spellings(manifest, upstream)},",
        "converted into the WebGPU inference runtime **Karume**'s container format (a `.krm` part",
        "sequence whose first part carries the graph and model descriptors).",
        RUNTIME_SENTENCE,
        io,
        "",
        "- **Tokenizer and chat format ship with the weights.** `chat()` renders the turns,",
        "  encodes them, samples, and decodes incrementally, so callers hand over messages and",
        "  read back text fragments as they are decided.",
        *extra,
        *_gemma4_ple_bullet(manifest),
        f"- **Context**: the default capacity is {config['capacity']} tokens per conversation, and",
        "  the loader accepts any capacity between the chunk length in use and",
        f"  {_gemma4_position_limits(manifest)}; rotary cos/sin are",
        "  generated on the host per chunk from the declared `rope` parameters, so no position",
        f"  table ships. Prefill runs in chunks of {config['chunkLength']} rows by default, and",
        f"  the chunk length itself can be raised up to {config['maxChunkLength']} — the traced",
        "  upper bound of the chunk symbol, which the graph does not carry.",
        *_gemma4_front_end_bullet(manifest),
        "- Not readable by transformers (it's a different container with an embedded graph); the",
        f"  reader is a pipeline that implements `{GEMMA4_SUPPORTED_PIPELINE}`.",
        f"- Exporter used for the conversion: `{manifest['generator']}`. The distribution manifest",
        f"  is `karume.json` (`{manifest['format']}`).",
    ]


def _gemma4_storage_lines(manifest: Mapping[str, Any]) -> list[str]:
    """The attribution's opening sentence: the main model's weights ship as the checkpoint's own
    bf16 values, and the drafters' (when the manifest carries any) as int8. MUST: a manifest whose
    `model` role stores anything else is not drawn — the sentence would state a storage the
    distribution does not carry."""
    dtypes = {
        dtype
        for model in manifest["models"].values()
        for dtype in model["weights"][GEMMA4_MODEL_ROLE]
    }
    if dtypes != {GEMMA4_CHECKPOINT_DTYPE}:
        raise ValueError(
            f"the main model's weights are stored as {sorted(dtypes)} — this card states the"
            f" checkpoint's {GEMMA4_CHECKPOINT_DTYPE} values unchanged"
        )
    drafters = _gemma4_drafters(manifest)
    if not drafters:
        return [
            "Converted from the upstream checkpoint, its weights shipped unchanged (bf16) — the"
            " original",
            "checkpoint files are not distributed here.",
        ]
    # The drafters are int8 throughout (`gemma4.distribution.GEMMA4_STORAGE_REQUIREMENTS`), which
    # the opening would otherwise contradict.
    rounded = "the drafter's" if len(drafters) == 1 else "the drafters'"
    return [
        "Converted from the upstream checkpoints: the main model's weights shipped unchanged"
        f" (bf16), {rounded}",
        "quantized to int8 — the original checkpoint files are not distributed here.",
    ]


def _pinned(repo: str, pins: Mapping[str, HubPin], name: str) -> str:
    """`repo` at the commit its stored bytes were taken from: model `name`'s pin in `pins` (a table
    of `gemma4.sources`), spelled by `karume.modelcard.pinned`.

    MUST: a model without a pin, or a pin of another repository, fails the render — the card would
    name no commit, or one the upstream it names does not have.
    """
    pin = pins.get(name)
    if pin is None or pin.repo != repo:
        raise ValueError(f"model '{name}': no pinned commit of {repo} (pin: {pin})")
    return pinned(repo, pin.revision)


def tokenizer_fix_clause(tokenizer: HubPin, weights_repository: str) -> str:
    """How a card names the glitch-token fix a tokenizer pin sits at, after the pinned base model:
    `the commit "<title>" ([pull request #<n>](…), <date>), which changed that file alone; the
    <weights_repository> repository's own `tokenizer.json` at the commit above is the file from
    before that change` — the commit's own record, attributed to no one and true at the pins.

    MUST: a pin without a {@link TokenizerFix} fails the render — the clause would describe a
    change its commit is not.

    SPEC: docs/spec/distribution-cards.md#what-the-upstream-says
    """
    fix = tokenizer.tokenizer_fix
    if fix is None:
        raise ValueError(f"{tokenizer.label} is not a glitch-token fix of `tokenizer.json`")
    discussion = f"https://huggingface.co/{tokenizer.repo}/discussions/{fix.pull_request}"
    return (
        f'the commit "{fix.title}" ([pull request #{fix.pull_request}]({discussion}), {fix.date}),'
        f" which changed that file alone; the {weights_repository} repository's own"
        " `tokenizer.json` at the commit above is the file from before that change"
    )


def _gemma4_base_weights(manifest: Mapping[str, Any]) -> list[str]:
    """The attribution section. Use (capabilities, limitations, safety, evaluation) is **left to
    the upstream card**."""
    # `gemma4.sources` builds its pins from this module's attribution tables, so it is imported
    # when a card is drawn rather than at module scope (the two modules would import each other).
    from .sources import REGULAR_DRAFTER_PINS, REGULAR_TOKENIZER_PINS

    lines = [
        "## Base weights and attribution",
        "",
        *_gemma4_storage_lines(manifest),
        "",
    ]
    for name in manifest["models"]:
        # The regular line's checkpoints are hand-placed (`inputs/gemma4/`): their tokenizer files
        # were fetched at the commit `REGULAR_TOKENIZER_PINS` names, their weights at an earlier one
        # whose `model.safetensors` is the same blob (`THIRD_PARTY_NOTICES.md`), so every byte
        # stored here is the repository's at that commit.
        pin = _pinned(GEMMA4_UPSTREAM[name], REGULAR_TOKENIZER_PINS, name)
        lines.append(
            f"- **`{name}`**: {pin}, licensed **{GEMMA4_LICENSE}** {APACHE_LICENSE_REFERENCE}."
        )
    # Each drafter is labelled by its model (the q4_0 QAT card's form): with more than one, a label
    # taken from the repository name would read `assistant` for every one of them.
    for name, drafter in _gemma4_drafters(manifest):
        lines.append(
            f"- **`{name}` drafter**: {_pinned(drafter, REGULAR_DRAFTER_PINS, name)}, the"
            " multi-token-prediction drafter head,"
            f" licensed **{GEMMA4_LICENSE}** under the same terms."
            " It is redistributed here with its clustered sparse output head replaced by a dense"
            " projection over the full vocabulary, and it reads the key/value states and embedding"
            " table of its main model rather than carrying its own. Its own weights are quantized"
            " to int8 throughout, linear layers included."
        )
    lines += [
        *_gemma4_changes(manifest),
        "  No retraining and no fine-tuning.",
        *upstream_cards([hf_link(repo) for repo in _gemma4_metadata(manifest).base_model]),
    ]
    return lines


#: The "Changes made here" item up to its last line (the regular line's models all carry
#: per-layer embeddings); {@link _gemma4_changes} ends it.
_GEMMA4_CHANGES: tuple[str, ...] = (
    f"{changes_made_here(APACHE_MODIFICATION_CLAUSE)} the text",
    "  decoder was extracted and re-expressed in the Karume container format; the weights keep",
    "  the checkpoint's bf16 values unchanged; the per-layer embeddings were moved out of the",
    "  graph into container assets that the host gathers; the exit was narrowed to the selected",
)


def _gemma4_changes(manifest: Mapping[str, Any]) -> list[str]:
    """The "Changes made here" item. A manifest that ships a drafter ({@link _gemma4_drafters})
    gets the drafter's int8 clause, the one rounded form `NOTICE.md` lists — without it the summary
    would state every weight as the checkpoint's bf16 values."""
    drafters = _gemma4_drafters(manifest)
    last = "  rows' logits and hidden states; rotary cos/sin arrive as host-generated inputs"
    if not drafters:
        return [*_GEMMA4_CHANGES, last + "."]
    heads = "the drafter head's" if len(drafters) == 1 else "the drafter heads'"
    return [
        *_GEMMA4_CHANGES,
        f"{last};",
        f"  {heads} own weights are quantized to int8 throughout, linear layers included.",
    ]


def gemma4_usage(
    manifest: Mapping[str, Any],
    repo: str,
    extra_options: Sequence[str] = (),
    *,
    module: str = "gemma",
) -> list[str]:
    """The usage example. Shows one **minimal working form** (`fromPretrained` → `chat`), with the
    options one would commonly touch alongside as comments (the selectable values derived from the
    manifest by machine).

    `extra_options` is the line's own commented-out option lines, after `model` / `quant`. `module`
    is the JSR subpath of `@karume/models` whose `Pipeline` reads the line: the regular and q4_0
    QAT lines read `gemma`, the mobile QAT line `gemma4-qat-mobile`, which shares this chat
    surface (`gemma4_qat.distribution`).

    NOTE: `fromAssets` is not shown (ruling of 2026-08-29 — the same for every family).
    """
    model_name = manifest["defaultModel"]
    model = default_model(manifest)
    quant = model["defaultQuant"]
    sampler = model["pipelineConfig"]["sampler"]
    model_names = " / ".join(sorted(manifest["models"]))
    quant_names = " / ".join(sorted(model["quants"]))
    return [
        "## Usage",
        "",
        "```ts",
        f'import {{ Pipeline }} from "jsr:@karume/models/{module}";',
        "",
        *from_pretrained(
            "Pipeline",
            repo,
            [
                f'  // model: "{model_name}", // default — available: {model_names}',
                f'  // quant: "{quant}", // default — available: {quant_names}',
                *extra_options,
            ],
            disposable="await using",
        ),
        "",
        "const stream = pipeline.chat([",
        '  { role: "user", content: "What is the capital of France?" },',
        "], {",
        "  maxNewTokens: 128,",
        "  // sampler: { temperature: 0 }, // greedy — overrides the recommended default below",
        "});",
        "",
        "// Fragments arrive as the decoder settles them (multi-byte characters are held back",
        "// until they are complete).",
        "for await (const text of stream) Deno.stdout.write(new TextEncoder().encode(text));",
        'console.log(await stream.done); // { reason: "eos" | "max-tokens" | "capacity" | … }',
        "```",
        "",
        "Messages are plain `system` / `developer` / `user` / `assistant` turns with text content;",
        "content parts such as images or audio are rejected rather than silently dropped.",
        "For function calling and thinking, use",
        "`new ChatSession(pipeline, { tools, enableThinking })`: a turn can end on a tool call,",
        "and `sendToolResults` continues it.",
        "With no `sampler` in the request, generation uses this repository's recommended default:"
        f" temperature {knob(sampler['temperature'])}, top-k {knob(sampler['topK'])},"
        f" top-p {knob(sampler['topP'])}.",
        "Weights are fetched once and cached (verified against `karume.json`'s `size` / `sha256`).",
        *settings_query("Pipeline"),
    ]


def _gemma4_device_limits(quants: Mapping[str, Mapping[str, Any]]) -> str:
    """Fold `requiredLimits` per limit name (one name and one value when every quant has the same
    value).

    Only when the value splits between quants (including a quant that does not declare that
    limit) is each value given with its quant names — a single folded value must not read as "the
    limit of every seat".
    """
    names = dict.fromkeys(
        name for quant in quants.values() for name in quant.get("requiredLimits", {})
    )
    parts: list[str] = []
    for name in names:
        holders: dict[int | None, list[str]] = {}
        for quant_name, quant in quants.items():
            holders.setdefault(quant.get("requiredLimits", {}).get(name), []).append(quant_name)
        if len(holders) == 1:
            parts.append(f"`{name}` ≥ {next(iter(holders)):,} B")
            continue
        split = "; ".join(
            f"≥ {value:,} B for {', '.join(f'`{quant_name}`' for quant_name in quant_names)}"
            for value, quant_names in holders.items()
            if value is not None
        )
        parts.append(f"`{name}` {split}")
    return " / ".join(parts)


def _gemma4_generation(model: Mapping[str, Any]) -> list[str]:
    """The generation-side declarations of this distribution (what the user passes, the limits and
    the recommended defaults are readable here)."""
    config = model["pipelineConfig"]
    sampler = config["sampler"]
    limits = _gemma4_device_limits(model["quants"])
    lines = [
        "### Generation",
        "",
        "Derived from the exported graph and the checkpoint's own `generation_config.json`, and",
        "checked against each other when this repository was assembled.",
        "",
        f"- **context**: {config['capacity']} tokens per conversation (prompt + generated) by"
        f" default; any capacity from the chunk length in use up to {config['maxPosition']}"
        " can be chosen at load time",
        f"- **prefill chunk**: {config['chunkLength']} rows per step by default, up to"
        f" {config['maxChunkLength']} (the traced upper bound of the chunk symbol)",
        f"- **recommended sampler**: temperature {knob(sampler['temperature'])}, top-k"
        f" {knob(sampler['topK'])}, top-p {knob(sampler['topP'])} — used when a request omits",
        "  `sampler`; pass `{ temperature: 0 }` for greedy decoding",
        "- **stop tokens** come from the tokenizer asset in this repository, not from the caller",
    ]
    if limits:
        lines.append(f"- **device limits**: {limits} (the largest single tensor must bind)")
    return lines


# SPEC: docs/spec/distribution-cards.md#presets-and-the-quant-tables
def gemma4_model_sections(
    manifest: Mapping[str, Any],
    host_assets: Mapping[FileRefKey, int],
    measured: Mapping[str, Sequence[Measurement]],
    extra: Sequence[Callable[[Mapping[str, Any]], list[str]]] = (),
) -> list[Sequence[str]]:
    """One `## Model: <name>` section per model (`karume.modelcard.model_sections`): its quant
    table with the measurement notes of that model in `measured` (model name → what its presets
    measured), then the line's own sections `extra`.

    A Gemma 4 repository holds several models, so each model's notes are given to its own table
    alone (the reason `karume.modelcard.model_measurements` refuses a manifest of several models).
    """
    return [
        section
        for name, model in manifest["models"].items()
        for section in model_sections(
            {"models": {name: model}},
            (
                partial(quants, host_assets=host_assets, measured=measured.get(name, ())),
                *extra,
            ),
        )
    ]


def render_gemma4_model_card(
    manifest: Mapping[str, Any], repo: str, host_assets: Mapping[FileRefKey, int] = {}
) -> str:
    """Build the body of the gemma4 distribution's `README.md` (a pure function, trailing
    newline)."""
    require_pipeline(manifest, GEMMA4_SUPPORTED_PIPELINE)
    metadata = _gemma4_metadata(manifest)
    return render(
        (
            frontmatter(metadata),
            introduction(GEMMA4_TITLE, hf_upstreams(metadata.base_model)),
            _gemma4_overview(manifest),
            [""],
            _gemma4_base_weights(manifest),
            [""],
            models(manifest),
            [""],
            gemma4_usage(manifest, repo),
            *gemma4_model_sections(
                manifest, host_assets, GEMMA4_MEASUREMENTS, (_gemma4_generation,)
            ),
        )
    )


# ---------------------------------------------------------------------------
# The q4_0 QAT line (`karume-gemma4-qat` — `gemma4.distribution.QAT_Q4_0_PIPELINE`)
# ---------------------------------------------------------------------------

#: The q4_0 QAT line's title (the regular title's MUST: no model spelling).
GEMMA4_QAT_Q4_0_TITLE = "Gemma 4 q4_0 QAT Text Decoder — Karume"


#: The model whose QAT checkpoint's card the line's card quotes on what the QAT checkpoints and
#: their drafters are ({@link UPSTREAM_QUOTES}): the line's default model. Every Gemma 4 QAT card
#: of the line, the drafters' included, opens with the same note at its pin (read 2026-11-28), so
#: the quotation holds for every model the card carries.
GEMMA4_QAT_QUOTED_MODEL = "e2b"

#: What the QAT checkpoints are, in the words of the note that opens their card (before its first
#: heading): the source of the line's weights.
GEMMA4_QAT_CHECKPOINTS_QUOTE = UpstreamQuote(
    repo=GEMMA4_QAT_WEIGHTS_UPSTREAM[GEMMA4_QAT_QUOTED_MODEL],
    revision="6befbaca7398925921802abd1f277b495b78b738",
    sections=(),
    paragraphs=(
        "**Unquantized QAT checkpoints** (Q4_0): Half-precision weights extracted from the QAT"
        " pipeline, ideal for custom downstream compilation and research. Available for Gemma 4"
        " E2B, E4B, 12B, 26B A4B, and 31B, and their drafter models.",
    ),
)

#: Why the line ships Google's QAT drafters and not the regular ones (the same note):
#: {@link GEMMA4_QAT_DRAFTER_UPSTREAM}.
GEMMA4_QAT_ASSISTANT_QUOTE = UpstreamQuote(
    repo=GEMMA4_QAT_CHECKPOINTS_QUOTE.repo,
    revision=GEMMA4_QAT_CHECKPOINTS_QUOTE.revision,
    sections=(),
    paragraphs=(
        "**Assistant Compatibility**: When using multi-token prediction (speculative decoding)"
        " with an assistant model alongside a QAT target model, the assistant model must also be"
        " a QAT checkpoint with the same precision to ensure compatibility.",
    ),
)

#: Every quotation of an upstream card the Gemma 4 cards write (checked against the cached card by
#: `tests/test_dist_driver.py`). The regular and mobile cards quote none: what they state of their
#: upstreams is the recipe's own measurement or the card's machine-read front matter.
UPSTREAM_QUOTES: tuple[UpstreamQuote, ...] = (
    GEMMA4_QAT_CHECKPOINTS_QUOTE,
    GEMMA4_QAT_ASSISTANT_QUOTE,
)


#: Model → what its presets measured, written under its quant table (the ruling of
#: {@link GEMMA4_MEASUREMENTS}). MUST: a model gets the parallel and fused preset `i4-fast` only
#: with a measurement of it here (`gemma4.distribution.gemma4_qat_q4_0_quants`). Sources, each
#: `i4` and `i4-fast` interleaved in one process, the tokens the same in both: E2B / E4B on
#: 2026-11-04 with and without the drafter (`outputs/diag/gemma4-lines-2026-11-04/legA/`, two runs
#: of greedy decoding of up to 128 new tokens on two prompts, 8 measured turns per arm and prompt),
#: 12B on 2026-11-06 (research 2026-11-06 §3, the same harness), 26B on 2026-11-10 (research
#: 2026-11-10 §2 and §5: 12 GB cannot hold it resident, so it decoded under the exact expert cache,
#: without a drafter, which it did not ship then).
GEMMA4_QAT_Q4_0_MEASUREMENTS: Mapping[str, tuple[Measurement, ...]] = {
    "e2b": (
        Measurement(
            "i4-fast",
            "decode was 2.1 to 2.5 times as fast as with `i4` without the drafter and 1.2 to 1.5"
            " times as fast with it, over two prompts of up to 128 greedy tokens in two runs",
            _GEMMA4_RTX_3080_TI,
            "2026-11-04",
        ),
    ),
    "e4b": (
        Measurement(
            "i4-fast",
            "decode was 2.1 to 2.9 times as fast as with `i4` without the drafter and 1.2 to 1.5"
            " times as fast with it, over two prompts of up to 128 greedy tokens in two runs",
            _GEMMA4_RTX_3080_TI,
            "2026-11-04",
        ),
    ),
    "12b": (
        Measurement(
            "i4-fast",
            "without the drafter, decode took 27.4 and 26.1 ms per token on two prompts of 128"
            " tokens against 54.5 and 55.0 ms with `i4`; with the drafter it was slower than `i4`"
            " with the drafter, 38.2 and 25.9 ms against 32.6 and 19.1 ms",
            _GEMMA4_RTX_3080_TI,
            "2026-11-06",
        ),
    ),
    "26b": (
        Measurement(
            "i4-fast",
            "without the drafter, under the expert cache with 64 slots per layer and every expert"
            " in the host tier, a decode forward without a miss took 17.6 and 17.5 ms against 24.6"
            " and 25.7 ms with `i4` in two rounds of three prompts of 96 greedy tokens",
            _GEMMA4_RTX_3080_TI,
            "2026-11-10",
        ),
    ),
}


#: The models the long-context section reports on ({@link _qat_q4_0_long_context}).
GEMMA4_QAT_Q4_0_LONG_CONTEXT_MODELS: frozenset[str] = frozenset({"e2b", "12b"})


def _qat_q4_0_weights(name: str) -> str:
    """The QAT checkpoint model `name`'s weights come from; a model the line does not know fails
    the render (a card that cannot name its source is not drawn)."""
    weights = GEMMA4_QAT_Q4_0_WEIGHTS_UPSTREAM.get(name)
    if weights is None:
        raise ValueError(
            f"model '{name}' has no q4_0 QAT checkpoint in the attribution table"
            f" (known: {sorted(GEMMA4_QAT_Q4_0_WEIGHTS_UPSTREAM)}) — a card that cannot name its"
            " source is not drawn"
        )
    return weights


def _qat_q4_0_drafters(manifest: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(model, QAT drafter upstream) for every model whose manifest entry carries a drafter, in
    the manifest's order (the regular card's rule: the manifest says which drafters ship)."""
    drafters: list[tuple[str, str]] = []
    for name, model in manifest["models"].items():
        if GEMMA4_DRAFTER_ROLE not in model["weights"]:
            continue
        upstream = GEMMA4_QAT_DRAFTER_UPSTREAM.get(name)
        if upstream is None:
            raise ValueError(
                f"model '{name}' carries a drafter, but no QAT drafter upstream is listed"
                f" (known: {sorted(GEMMA4_QAT_DRAFTER_UPSTREAM)}) — a card that cannot name its"
                " source is not drawn"
            )
        drafters.append((name, upstream))
    return drafters


def _qat_q4_0_metadata(manifest: Mapping[str, Any]) -> CardMetadata:
    """Every redistributed upstream: per model its base model, then its QAT checkpoint (the QAT
    checkpoint names the base model its `base_model`, so the base model comes first), then the
    QAT drafters the manifest carries."""
    upstream: list[str] = []
    for name in manifest["models"]:
        weights = _qat_q4_0_weights(name)
        upstream += [GEMMA4_UPSTREAM[name], weights]
    upstream += [drafter for _, drafter in _qat_q4_0_drafters(manifest)]
    return CardMetadata(
        pipeline_tag=GEMMA4_PIPELINE_TAG,
        base_model=tuple(upstream),
        # The stored int4 codes and steps are refitted from the checkpoint's BF16 values of a
        # quantization-aware-trained model — a quantized form of the base model.
        base_model_relation="quantized",
        license=GEMMA4_LICENSE,
        license_link=GEMMA_LICENSE_PAGE,
        tags=(GEMMA4_PIPELINE_TAG, "webgpu", "gemma", "llm", "qat"),
    )


def _qat_q4_0_overview_bullets(manifest: Mapping[str, Any]) -> list[str]:
    """The line's own overview bullets: the stored grid and the drafters (each derived from the
    manifest's models)."""
    names = list(manifest["models"])
    carriers = [name for name in names if name in GEMMA4_PLE_MODELS]
    stored = [
        "the linear weights",
        "the embedding table (also the output head)",
        *([f"the per-layer embeddings of {_spell_models(carriers)}"] if carriers else []),
    ]
    listed = f"{', '.join(stored[:-1])} and {stored[-1]}"
    subject = "Every text weight keeps" if _gemma4_vision_models(manifest) else "Every weight keeps"
    lines = [
        f"- **{subject} the checkpoint's own 4-bit grid.**"
        f" {listed[0].upper()}{listed[1:]} are stored as the q4_0 codes",
        "  with one step per group of 32 values (packed int4) — not rounded again.",
    ]
    moe = [name for name in names if name in GEMMA4_MOE_MODELS]
    if moe:
        lines += [
            f"- **Routed experts ({_spell_models(moe)})**: each layer sends every token through 8",
            "  of its 128 experts. By default all of them are resident on the GPU. Passing",
            "  `expertCache: { slots: 64 }` when loading keeps 64 experts of each layer there and",
            "  loads another when a token picks it. A run that needed an expert that was not",
            "  loaded is repeated after loading it, so no token is computed without its experts;",
            "  this trades decode speed for GPU memory. The expert weights keep the same codes,",
            "  each step stored as f16.",
        ]
    drafters = [name for name, _ in _qat_q4_0_drafters(manifest)]
    # The runtime's expert cache refuses speculative decoding, so a model that ships both says the
    # two options do not combine.
    if [name for name in moe if name in drafters]:
        lines += [
            "  `speculative` cannot be combined with `expertCache`: the drafter runs only with",
            "  every expert resident.",
        ]
    if drafters:
        lines += [
            f"- **Speculative decoding**: {_spell_models(drafters)} also ship Google's QAT",
            "  multi-token-prediction drafter, which borrows the main model's key/value states and",
            "  embedding table; pass `speculative: {}` when loading to use it.",
        ]
    return lines


def _qat_q4_0_base_weights(manifest: Mapping[str, Any]) -> list[str]:
    """The attribution section: each model's QAT checkpoint and base model, each drafter, the
    changes made, and a pointer to the upstream card (the regular card's rule)."""
    # The pins are imported here for the reason of `_gemma4_base_weights`.
    from .sources import QAT_DRAFTER_PINS, QAT_LINE_PINS

    weights_pins = {model: pins.weights for model, pins in QAT_LINE_PINS.items()}
    base_pins = {model: pins.tokenizer for model, pins in QAT_LINE_PINS.items()}
    # MUST: the quoted card is the pinned one — a quotation of another commit would cite words the
    # checkpoint the card pins may not carry.
    quoted = weights_pins[GEMMA4_QAT_QUOTED_MODEL]
    for quote in UPSTREAM_QUOTES:
        if (quote.repo, quote.revision) != (quoted.repo, quoted.revision):
            raise ValueError(f"{quote.repo} is quoted at {quote.revision}, not at its pin {quoted}")
    lines = [
        "## Base weights and attribution",
        "",
        "Converted from Google's quantization-aware-trained (QAT, Q4_0) checkpoints — the original",
        "checkpoints are not distributed here.",
        "",
    ]
    for name in manifest["models"]:
        weights = _pinned(_qat_q4_0_weights(name), weights_pins, name)
        base = _pinned(GEMMA4_UPSTREAM[name], base_pins, name)
        # A base model pinned at its glitch-token fix says so: the QAT repository's own
        # `tokenizer.json` is the earlier file, and the card names the change that tells them apart.
        fix = (
            "; the tokenizer is `tokenizer.json` at that commit,"
            f" {tokenizer_fix_clause(base_pins[name], 'QAT')}. Both"
            if base_pins[name].tokenizer_fix is not None
            else "; both"
        )
        lines.append(
            f"- **`{name}`**: the weights are {weights}, Google's QAT (Q4_0) checkpoint of the base"
            f" model {base}, which is also the source of the tokenizer, the chat template and the"
            f" generation defaults{fix} are licensed **{GEMMA4_LICENSE}**"
            f" {APACHE_LICENSE_REFERENCE}."
        )
    lines += quotation(
        GEMMA4_QAT_CHECKPOINTS_QUOTE,
        f"- **The QAT checkpoints**: the upstream model card of the `{GEMMA4_QAT_QUOTED_MODEL}`"
        " weights",
        indent="  ",
    )
    drafters = _qat_q4_0_drafters(manifest)
    for name, drafter in drafters:
        lines.append(
            f"- **`{name}` drafter**: {_pinned(drafter, QAT_DRAFTER_PINS, name)}, the QAT"
            f" multi-token-prediction drafter head, licensed **{GEMMA4_LICENSE}** under the same"
            " terms."
            " It reads the key/value states and the embedding table of the main model rather than"
            " carrying its own, and runs its output head over the full vocabulary (a clustered"
            " sparse head an assistant checkpoint carries is not used)."
        )
    if drafters:
        lines += quotation(
            GEMMA4_QAT_ASSISTANT_QUOTE,
            "- **The QAT drafters**: the same upstream model card",
            indent="  ",
        )
    carriers = [name for name in manifest["models"] if name in GEMMA4_PLE_MODELS]
    ple = (
        f" the per-layer embeddings of {_spell_models(carriers)} were moved out of the graph into"
        " container assets that the host gathers, on the same grid;"
        if carriers
        else ""
    )
    moe = [name for name in manifest["models"] if name in GEMMA4_MOE_MODELS]
    experts = (
        f" the routed experts of {_spell_models(moe)} keep the same codes with f16 steps;"
        if moe
        else ""
    )
    vision = _gemma4_vision_models(manifest)
    embedder = (
        [
            f"  The encoder-free vision embedder of {_spell_models(vision)} was extracted as its"
            " own",
            "  graph with the checkpoint's bf16 values unchanged; its image rows reach the main",
            "  graph as inputs. The audio embedder was not read.",
        ]
        if vision
        else []
    )
    lines += [
        f"{changes_made_here(APACHE_MODIFICATION_CLAUSE)} the text",
        "  decoder was extracted and re-expressed in the Karume container format; the linear",
        "  weights and the embedding table keep the checkpoint's own 4-bit grid, stored as packed",
        "  int4 (group 32: its codes and one step per group, refitted from the stored values)",
        f"  rather than rounded again;{ple}{experts} the exit was narrowed to the selected rows'"
        " logits and",
        "  hidden states; rotary cos/sin arrive as host-generated inputs"
        + ("; the drafters' weights" if drafters else "."),
        *(["  keep their own grid the same way."] if drafters else []),
        *embedder,
        "  No retraining and no fine-tuning.",
        *upstream_cards([hf_link(repo) for repo in _qat_q4_0_metadata(manifest).base_model]),
    ]
    return lines


def _qat_q4_0_long_context(manifest: Mapping[str, Any]) -> list[str]:
    """What the long-context checks found (measured facts the manifest cannot carry: research
    2026-11-05 and 2026-11-06). A repository without both measured models gets no section, since
    the text compares them; a carried model that was not measured is stated as not checked rather
    than left to borrow another model's result."""
    names = list(manifest["models"])
    if not set(names) >= GEMMA4_QAT_Q4_0_LONG_CONTEXT_MODELS:
        return []
    unchecked = [name for name in names if name not in GEMMA4_QAT_Q4_0_LONG_CONTEXT_MODELS]
    return [
        "",
        "## Long context",
        "",
        "`chat()` takes a longer context through `capacity`, for example",
        "`{ capacity: 32768, maxNewTokens: 256 }`. Measured on an RTX 3080 Ti under Node + Dawn",
        "with greedy decoding, except where the text says Chrome.",
        "",
        "| Model | Quant | Compared with upstream up to | Facts found in a long document |",
        "| ----- | ----- | ---------------------------- | ------------------------------ |",
        "| `e2b` | `i4-fast` | 128K prompt tokens |"
        " 158 of 160 up to 32K, 25 of 32 at 64K, 23 of 32 at 128K |",
        "| `12b` | `i4` | 32K prompt tokens | 160 of 160 up to 32K |",
        "",
        "- **The conversion follows upstream.** Against `transformers` running the same QAT",
        "  checkpoint in f32, KL on the logits does not grow with position (at most 7.0e-4 on",
        "  `e2b`, 8.7e-3 on `12b`), the top-1 token agrees on every compared prefill row, and all",
        "  5 prompts run through both gave the same text.",
        "- **`e2b` itself loses facts in long documents.** The test places 8 short facts in a",
        "  document and asks for them. From 64K, `e2b` misses some, mostly on varied prose.",
        "  Upstream gave the same wrong answers on the 3 such prompts compared, so this is the",
        "  model, not the conversion. For answers that depend on the whole document, treat 32K as",
        "  the practical limit of `e2b`.",
        "- **Not covered**: tasks other than finding short facts, such as summaries or reasoning",
        "  over a long text; non-greedy sampling; `12b` above 32K."
        + (f" {_spell_models(unchecked)} was not checked." if unchecked else ""),
        "",
        "| Decode, ms per token | 32K prompt | 128K prompt |",
        "| -------------------- | ---------- | ----------- |",
        "| `e2b` `i4` | 110 | 385 |",
        "| `e2b` `i4-fast` | 12 | 26 |",
        "| `e2b` `i4`, Chrome on an RTX 5070 Ti | 147 | 444 |",
        "| `12b` `i4` | 183 | not run |",
        "| `12b` `i4-fast` | 50 | not run |",
        "",
        "`i4-fast` is the quant to pick for long context: decode time grows far more slowly than",
        "on `i4`, and it gave the same tokens as `i4` in these runs. It was not run at long",
        "context in Chrome. The RTX 3080 Ti rows were under thermal slowdown.",
        "",
        "Prefill is the wait before the first token: in Chrome on the RTX 5070 Ti, `e2b` `i4` took",
        "22 s for a 32K prompt and 175 s for a 128K prompt. `12b` `i4` took about 110 s at 32K on",
        "the RTX 3080 Ti. Whole-GPU memory held about 3,000 MiB on `e2b` `i4` at capacity 32768,",
        "about 4,900 MiB at capacity 131072, and about 10,500 MiB on `12b` `i4` at capacity 32768;",
        "short peaks about 550 MiB above that were sampled at capacity 65536.",
    ]


def render_gemma4_qat_q4_0_model_card(
    manifest: Mapping[str, Any], repo: str, host_assets: Mapping[FileRefKey, int] = {}
) -> str:
    """The q4_0 QAT line's `README.md` (a pure function, trailing newline): the regular card's
    overview, usage and per-model sections, with the line's own title, attribution and bullets."""
    require_pipeline(manifest, GEMMA4_SUPPORTED_PIPELINE)
    drafters = [name for name, _ in _qat_q4_0_drafters(manifest)]
    speculative = (
        [f"  // speculative: {{}}, // load the MTP drafter — available for: {' / '.join(drafters)}"]
        if drafters
        else []
    )
    metadata = _qat_q4_0_metadata(manifest)
    return render(
        (
            frontmatter(metadata),
            introduction(GEMMA4_QAT_Q4_0_TITLE, hf_upstreams(metadata.base_model)),
            _gemma4_overview(
                manifest, GEMMA4_QAT_Q4_0_WEIGHTS_UPSTREAM, _qat_q4_0_overview_bullets(manifest)
            ),
            [""],
            _qat_q4_0_base_weights(manifest),
            [""],
            models(manifest),
            [""],
            gemma4_usage(manifest, repo, speculative),
            _qat_q4_0_long_context(manifest),
            *gemma4_model_sections(
                manifest, host_assets, GEMMA4_QAT_Q4_0_MEASUREMENTS, (_gemma4_generation,)
            ),
        )
    )
