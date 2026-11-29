/**
 * `@karume/models/anima` — the subpath surface of the Anima (text → image) family.
 *
 * ADR 0008: this is an **explicitly designed thin surface**; internal modules are not re-exported
 * wholesale. The surface follows the user's stories — build ({@link Pipeline.fromPretrained} /
 * {@link Pipeline.fromAssets}, or {@link Pipeline.fromSingleFile} from a single weights file — its
 * file type is {@link SingleFileSource}, its options {@link FromSingleFileOptions}) / generate
 * (`generate`) / subscribe to generation progress
 * (`onEvent` — {@link GenerateEvent}) / **approximate a preview from an intermediate latent**
 * ({@link approximatePreview}) / release (`dispose`) / handle the spelling of resolutions
 * ({@link parseResolution} / {@link formatResolution}) / build Sessions of the VAE decoder graph
 * with its fusion rule ({@link VAE_RMS_SILU_RULE}, experimental).
 *
 * MUST: every module is free of side effects (no execution at import, no global mutable state —
 * CLAUDE.md). Tree-shaking through the barrel (`mod.ts`) works only on top of this invariant.
 */

export { Pipeline } from "./src/anima/pipeline.ts";
export type {
  Assets,
  FromPretrainedOptions,
  FromSingleFileOptions,
  GenerateEvent,
  GenerateRequest,
  LatentSnapshot,
  PipelineOptions,
  RunComponent,
  SessionSettingChoicesOptions,
  GeneratedImage,
} from "./src/anima/pipeline.ts";

/**
 * The weights file {@link Pipeline.fromSingleFile} reads: a `Blob` (a browser `File`) or a ranged
 * reader `{ size, read(offset, length) }`. A type of its own so that a caller can write a reader
 * over its storage without restating the shape.
 */
export type { SingleFileSource } from "./src/hub/single-file.ts";

/**
 * The vocabulary of denoise update rules (the values `GenerateRequest.sampler` accepts). When
 * omitted, `pipelineConfig.scheduler.type` of the manifest decides the default, so **giving one is an
 * explicit departure from the distributor's recommendation**. A type alone cannot enumerate the
 * choices, and consumers (CLI argument checks / UI choices) would have to respell the values, so the
 * list of values (frozen) is on the surface too.
 */
export type { SamplerType } from "./src/anima/config.ts";
export { SAMPLER_TYPES } from "./src/anima/config.ts";

/**
 * The vocabulary of DiT residency (ADR 0112): the values accepted by `residency` of
 * {@link PipelineOptions} / {@link GenerateRequest}, and `action` / `reason` of the
 * `residency` event ({@link GenerateEvent}). The types are exported so that consumers branching
 * on the reason (showing a downgrade in the UI and the like) do not have to respell the values.
 */
export type { Residency, ResidencyAction, ResidencyReason } from "./src/anima/residency.ts";

/**
 * **The table of sources verified with this package version** (one table per family; keys are the
 * Hugging Face repository name without `karume-`, values are pinned commit SHAs — ADR 0073 / 0092).
 * The repositories are split by "official / further training" (ADR 0087), plus one for a
 * layer-expanded model, so three entries:
 *
 * - `SOURCES["anima"]` = `hdae/karume-anima` (the official models; default = Turbo)
 * - `SOURCES["anima-extra"]` = `hdae/karume-anima-extra` (third-party fine-tunes;
 *   default = wai)
 * - `SOURCES["anima-2.9b"]` = `hdae/karume-anima-2.9b` (Anima-2.9B, a layer-expanded model; one
 *   model)
 *
 * In the first two, models other than the default are chosen with `{ model }`. **There is no
 * default entry** (the caller spells out which entry to use).
 *
 * **An opt-in for callers who want to follow the package version automatically** — pass an entry as
 * is as the first argument of `fromPretrained`. To pin reproducibility yourself, write your own
 * `{ repo, revision }` instead of using this table (`fromPretrained` has no default).
 *
 * NOTE: the entry of the old turbo-only repository (`hdae/karume-anima-turbo`) was removed
 * (2026-09-01, breaking — see the NOTE in `src/anima/config.ts`).
 */
export { SOURCES } from "./src/anima/config.ts";

/**
 * An approximate RGB preview from an intermediate latent. Passing the two fields returned by
 * `copyLatents()` of the `denoise-step` event ({@link LatentSnapshot}) **as they are** (without
 * denormalizing) returns RGBA at latent resolution (1/8 of the image) —
 * `const { data, shape } = event.copyLatents(); approximatePreview(data, shape)`.
 *
 * The VAE can be loaded only **after** the DiT is released (a VRAM MUST), so the pipeline does not
 * provide a VAE preview per step — this approximation is the only way to show per-step progress as
 * a picture, so it is on the surface. It is not an exact decode (a linear projection from 16 to 3
 * channels). The origin of the coefficients, the measurements of the calibration space and the
 * limits are in the implementation's doc.
 */
export { approximatePreview } from "./src/anima/preview.ts";

/**
 * The constants for denormalizing an intermediate latent (get them with
 * `const { mean, std } = latentStats()` and pass them to
 * `denormalizeLatents(latents, shape, mean, std)`). **Not needed for previews** — the coefficients of
 * {@link approximatePreview} are calibrated in **the normalized space** (measured 2026-08-24), so
 * passing denormalized values gives a blown-out, different picture. Pass the return value of
 * `copyLatents()` as is.
 *
 * This is exported for consumers that want to handle latents on the same footing as the VAE decode
 * (their own decode, latent analysis, calibrating another projection). The two constants exist only
 * in the VAE's config, in neither the IR nor the distributed assets, so rewriting the
 * denormalization on the consumer side would duplicate the constants.
 *
 * MUST: export an **accessor**, not the constants themselves — {@link latentStats} returns an
 * independent copy on every call. Handing out the mutable TypedArray itself would let a consumer's
 * modification silently leak into the denormalization of `generate` (no global mutable state — a
 * cross-cutting invariant in CLAUDE.md).
 * {@link denormalizeLatents} is a pure function that takes mean / std as arguments, so it is
 * exported as is.
 */
export { latentStats, denormalizeLatents } from "./src/anima/latents.ts";

/**
 * The spelling of resolutions (`1344x768` / the square shorthand `512`) and the accepted set.
 *
 * **This package is the source of truth for the accepted set** (ADR 0038 §2 — it is not written in
 * the manifest), so CLIs and UIs that interpret `WxH` go through the same implementation. Without
 * this export the spelling contract would be duplicated.
 */
export { formatResolution, parseResolution } from "./src/anima/resolution.ts";
export type { ImageSize } from "./src/anima/resolution.ts";

/**
 * **Experimental**: the fusion rule `models/vae_rms_silu` ({@link VAE_RMS_SILU_RULE_NAME} — the
 * VAE's channel RMS norm and the SiLU after it in one dispatch, u32-identical to the unfused plan),
 * which {@link Pipeline} passes by default to the Session of its VAE decoder (not the DiT's or the
 * text stages'). Wan and anima share it (the same norm in both VAEs; `@karume/models/wan` exports
 * the same rule). Exported for code that builds its own Sessions from the family's components — to
 * pass it as `SessionOptions.fusionRules`, or to compare a Session with and without it; its name
 * is its counter in `lastRunFusions`. Built with `defineRule` of `@karume/runtime/kernel` (ADR
 * 0148), so it may change in a minor version while the packages are 0.x. Not for
 * `PipelineOptions.fusionRules`: the pipeline already passes it to that Session, and a rule given
 * twice is refused.
 */
export { VAE_RMS_SILU_RULE, VAE_RMS_SILU_RULE_NAME } from "./src/vae/vae-rms-silu.ts";

/**
 * A failure caused by the input (the request itself cannot be accepted = fixing the input makes it
 * pass — the range of `seed`, the spelling of the resolution). **One type across all families**, so
 * a host serving several families can tell 400 from 500 with this alone. Broken internal
 * invariants, asset mismatches and GPU capacity are thrown as plain `Error`s.
 */
export { ModelInputError } from "./src/errors.ts";
