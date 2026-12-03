# DeBERTa export recipe

**Outside the wheel** — this recipe is repo-only (ADR
[0065](../../../docs/decisions/0065-exporter-core-recipe-split.md)) and the authoritative model card
is the exemplary `README.md` that `dist` generates into the distribution directory.

Upstream provenance: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Scripts are started as
modules from `tools/export-recipes/` (`uv run --with 'transformers==5.14.1' python -m
deberta.export …`). This recipe has no dist recipe of its own: the series it writes is shipped as
the `text_encoder` seat of the [SBV2 distribution](../sbv2/README.md), which picks the output up
**by path**.

## Real-weight DeBERTa export and E2E

Where the tiny goldens take on "op contract coverage", `deberta/export.py` takes on **numerical
agreement on real weights and real token sequences**. The target is the very BERT the SBV2 text
front uses (HF `ku-nlp/deberta-v2-large-japanese-char-wwm`).

```sh
# 1. generate (transformers fetches the weights and tokenizer from HF; ~1.3GB download on the first run)
cd tools/export-recipes
uv run --with 'transformers==5.14.1' python -m deberta.export            # every variant: 2 + 22 + 24 layers
uv run --with 'transformers==5.14.1' python -m deberta.export --layers 2 # 2 layers only (development)

# 1b. i8 series (ADR 0019 storage + ADR 0025 w8a8 mirror goldens)
uv run --with 'transformers==5.14.1' python -m deberta.export --dtype i8 --act-quant

# 1c. i4 series — the shipped variant only (the seat of the SBV2 `i8+bert4` quant)
uv run --with 'transformers==5.14.1' python -m deberta.export --dtype i4 --layers 22

# 2. real-GPU comparison — the TypeScript-side E2E, from the repository root (see the note below)
cd ../..
vp test --project models:deberta
```

- **transformers is pinned to 5.14.1** (`docs/research/2026-08-02-deberta-front-recon.md` §6,
  item 5 — the graph shape changes when the modeling code changes). It is not added to
  `pyproject.toml` / `uv.lock`; `--with` brings it in temporarily.
- The outputs go to **`outputs/series/deberta/<variant>/`** (kept out of commits by the `outputs/`
  entry in the top-level `.gitignore` — the 24-layer weights are 1.3GB). `--dtype i8` is a
  **separate series** `outputs/series/deberta-i8/<variant>/`.
- **`--dtype i4` is a mixed series** `outputs/series/deberta-i4/<variant>/`: `nn.Linear` and
  `nn.Embedding` weights in group-32 i4 (ADR 0069), everything else (conv, and any weight whose
  quantization axis the group size does not divide) in per-channel i8 exactly as in the i8 series.
  i4 is eligible for the linear, embedding and conv1d (`groups == 1`) weight slots (ADR 0069
  addenda 6 / 7), but this series does not select conv1d for i4, so the series stays mixed. Only
  `sbv2-22layer` is worth writing — it is the seat of the SBV2 distribution's `i8+bert4` quant,
  and no other consumer reads this series.
- **The i4 encoder linears are rounded with GPTQ calibration** (`deberta/calib.py`, always on — there
  is no flag). The stored bytes are unchanged: the grid stays RTN i4 g32, so only the rounded values
  and the scale ledger differ. The calibration inputs are the 48 sentences of
  `deberta/calib_texts.py` pushed through the same input-building path as the goldens; the word
  embedding table (outside the encoder stages) keeps the plain RTN rounding and is rounded **first**,
  so the encoder is calibrated on the activations it will actually see when shipped.
- **Every run computes on the AVX2 CPU kernels with 6 threads** (`_shared/cpu_pin.py`) — the values
  depend on the kernels torch picks (GPTQ amplifies last-bit differences, so about a quarter of the
  i4 codes change between AVX2 and AVX-512 or with the thread count), and the published series were
  made under these conditions. `python -m deberta.export` re-executes itself with
  `ATEN_CPU_CAPABILITY=avx2`, `MKL_ENABLE_INSTRUCTIONS=AVX2` and `ONEDNN_MAX_CPU_ISA=AVX2`, a run
  without them fails, and `export_provenance.json` records the pin. This rests on torch's
  implementation behaviour, so a torch upgrade must re-check that a rebuild reproduces the series.
- **`sbv2-22layer` is what the SBV2 distribution ships.** SBV2 only ever reads
  `hidden_states[-3]` (= index 22 = the output of layer 21), so the last two layers are dead weight;
  the truncated model's final output is **bit-identical** to the 24-layer model's `hidden_states[-3]`
  (measured — see `docs/research/2026-08-11-deberta-size-recon.md`). That variant also emits **only
  that one tensor** instead of the whole `hidden_states` tuple, because the runtime reads every
  `graph.output` back on every run. The other variants keep the full tuple so the per-layer error
  growth stays readable off the goldens (ADR 0026).

```
outputs/series/deberta/dev-2layer/model-NNNNN-of-NNNNN.krm      2 layers (130 nodes / 208MB)
outputs/series/deberta/dev-2layer/io.<case>.safetensors
outputs/series/deberta/sbv2-22layer/model-NNNNN-of-NNNNN.krm    22 layers (1 output) — the f32
                                                                counterpart of the shipped i8 / i4 series
outputs/series/deberta/sbv2-22layer/io.<case>.safetensors
outputs/series/deberta/full-24layer/model-NNNNN-of-NNNNN.krm    24 layers (1230 nodes / 1.32GB / 25 outputs)
outputs/series/deberta/full-24layer/io.<case>.safetensors

outputs/series/deberta-i8/dev-2layer/model-NNNNN-of-NNNNN.krm   2 layers in i8 storage
outputs/series/deberta-i8/sbv2-22layer/model-NNNNN-of-NNNNN.krm 22 layers in i8 storage (1130 nodes /
                                                                294.5MB / 1 output) — shipped
outputs/series/deberta-i8/full-24layer/model-NNNNN-of-NNNNN.krm 24 layers in i8 storage (319MB)
outputs/series/deberta-i8/<variant>/io.<case>.safetensors       w8 goldens (activations in f32)
outputs/series/deberta-i8/<variant>/io-i8a8.<case>.safetensors  w8a8 mirror (--act-quant)

outputs/series/deberta-i4/sbv2-22layer/model-NNNNN-of-NNNNN.krm 22 layers, linear in i4 / the rest in
                                                                i8 (1128 nodes / 202.5MB / 1 output)
outputs/series/deberta-i4/sbv2-22layer/io.<case>.safetensors    goldens taken after the i4 rounding

outputs/series/<series>/<variant>/export_provenance.json        the symbolic-dimension ceiling this
                                                                variant was baked at (--sym-max)
                                                                and the CPU kernel pin
```

Each container is one component written as a numbered part sequence — `model-00001-of-00003.krm`
(the header and the two descriptors, no weights), `model-00002-of-00003.krm` (the const region) and
the weight parts after it (container-v1 §8) — and the byte counts are the component totals. The node
counts and byte sizes above are point-in-time values measured on the earlier safetensors form.
`export_provenance.json` is the only way the `--sym-max` ceiling travels: DeBERTa promoted its
relative-position index tables to graph **inputs** (ADR 0045 wave 3), so no baked constant carries
that ceiling any more and the distribution recipe has to read the record instead
(`sbv2.distribution.assert_sym_provenance`).

The io tensor key naming is the same as the tiny goldens (`input.<graph input name>` /
`output.<position>`). The only difference is that a single model has **several io files, one per
case**. There are 4 cases:

| Case     | Content                             | T  |
| -------- | ----------------------------------- | -- |
| `case0`  | short sentence                      | 11 |
| `case1`  | longer                              | 26 |
| `case2`  | long sentence with symbols          | 35 |
| `padded` | `case0` + `[PAD]`×5 (0 in the mask) | 16 |

The wrapper is `forward(input_ids, attention_mask, c2p_pos, p2c_pos) -> hidden_states` (a tuple of
all layers, or the single last one for the shipped variant). Because every layer can be compared,
**how the error grows with depth** can be read directly off the goldens (which puts the tolerances on
a measured footing). `padded` is the only case that mixes in `attention_mask=0` and therefore
exercises the mask path (mul → cast → bitwise_not → masked_fill, plus the zero fill on the conv
path).

`c2p_pos` / `p2c_pos` are the disentangled-attention gather indices. They depend only on T, so the
exporter used to constant-fold them into two `[1,512,512]` i32 tensors (2MiB of dead weight); they
are now **graph inputs** built on the host (`deberta/patch.py` is the reference
implementation, mirrored by `packages/models/src/sbv2/text/rel-pos-tables.ts`). The mirror is pinned
byte-for-byte by `packages/models/tests/sbv2_rel_pos_parity_test.ts`.

On the Deno side: the real-weight DeBERTa E2E is `packages/e2e/tests/e2e_deberta_test.ts`
(ported 2026-08-16 — 3 variants × 4 cases against the regular `io.<case>` series, with per-variant
measured tolerances and the storage-declaration check that catches a series-root mix-up). The
`io-i8a8.<case>` mirror series is read by `packages/e2e/tests/e2e_deberta_w8a8_test.ts` (ADR 0026
decision 3, `full-24layer` only): it runs `linearCompute: "a8"` against the mirror with a strict
tolerance on output.0/1, a collapse ceiling on the deeper layers, and a pipeline-key census (every
linear runs as an i8a8 GEMM plus `quantize_rows`). The output.0/1 tolerance is a historical value;
the collapse ceiling (a per-output relative RMS error ceiling, from 0.020 on output.2 to 0.33 on
output.24, plus no non-finite values) was derived on 2026-10-07 as twice the worst measured error of
each output across the legitimate samples, rounded up to two significant figures (ADR 0026, addendum
of 2026-10-07; the collapse ceiling of ADR 0147 decision 2). Every run records each output's error in `results.json`.

Do **not** regenerate the `io-i8a8.<case>` mirror goldens on a different machine's CPU. The strict
output.0/1 tolerance depends on which way the CPU that took the goldens rounds the layer-0
activation quantization: regenerating them on another CPU moved output.1 of `case0` / `padded` by
1.285e-3 from the stored files, which turns the strict check (atol 5e-5) red while the GPU still
matches the stored files. Regenerating the mirror is not a fix for a mismatch in this gate.

The `io-i8a8.<case>` files written by `--act-quant` are the **w8a8** (`linearCompute: "a8"`)
mirror. The regular `io.<case>` MUST be taken **without the hook** (taking it with the hook still
applied would contaminate the w8-side E2E expectations with activation quantization). The prefix is
kept apart from `io.` so that a Deno-side enumeration of regular cases (startsWith `io.`) does not
pick up the mirror.

Historical measurement (from the pre-migration numerical E2E, kept here as background for both
gates' tolerances): the w8 tolerance was a dedicated value matched to the error
accumulation of 24 layers and separate from the tiny goldens' `GOLDEN_TOLERANCE`, with **the f32 and
i8 series running through the same structure and the tolerance alone derived from measurements per
series** (no reuse across series); the w8a8 mirror was **not a numerical parity net** (activation
quantization is discontinuous, so after a few layers the GPU and torch become "different samples of
the same distribution").
