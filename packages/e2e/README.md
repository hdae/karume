# @karume/e2e

Private workspace package: the real-weight end-to-end tests of the Karume packages. The
real-weight tests need local model assets (`models/` distribution mirrors, `outputs/series/`
exporter output, `inputs/`) and a GPU; the all-skip gates (`KARUME_ALLOW_NO_ASSETS`,
`KARUME_ALLOW_NO_DISTRIBUTION`, `KARUME_ALLOW_NO_GPU`) make a machine without them fail loudly
instead of passing empty. Two kinds of file here need less:

- The twelve files that run in the core lane (`CORE_E2E_TESTS` in
  `packages/runtime/tests/verify_lanes_test.ts`) need no weights: `e2e_ab_gate_test.ts` judges
  synthetic inputs, `e2e_assets_gate_test.ts` checks that the asset roots are complete,
  `e2e_session_options_mirror_test.ts` reads only the mirrors' manifests and
  `e2e_option_applicability_mirror_test.ts` only part 0 of their containers;
  `e2e_fusion_candidates_report_test.ts` (opt-in) writes the fusion candidate tables of the mirrors'
  graphs; `ew_chain_rule_plan_test.ts`, `vae_rms_silu_rule_plan_test.ts`,
  `fusion_candidates_test.ts` and `fusion_counts_context_test.ts` plan small synthetic graphs; and
  `e2e_ew_chain_rule_test.ts`, `e2e_vae_rms_silu_rule_test.ts` and
  `e2e_external_fusion_rule_test.ts` run fusion rules on the GPU on small synthetic graphs (an
  explicit SKIP without an adapter).
- The `*_host*_test.ts` files compare host-side code with goldens from the local assets and need
  no GPU.

The tests are grouped into lanes by model family (`packages/test-support/src/lanes.ts`); a lane is
run with

```bash
vp test --project models:wan-ti2v
```

and the full suite with `vp test`. Runs that use the GPU should be serialised with
`flock /tmp/karume-gpu.lock …` when another session may own the device. The sha256 reference rows
are keyed by environment (ADR 0106): a machine without rows runs the sha-gated cases as explicit
skips and the reference gate turns red until `KARUME_REFERENCE=write vp test --project <lane>`
creates its rows.

The files were moved here from `packages/runtime/tests` (12) and `packages/models/tests` (49) in
the 0.15 migration (ADR 0129); their helpers still live next to the package they test
(`packages/runtime/tests/helpers`, `packages/models/tests/helpers`).
