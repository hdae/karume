# GLOSSARY.ja — 対話で使う日本語の用語（草案 2026-10-15・利用者のフィードバック反映済み）

> 性格: 草案。英語化（0.15 の組み直し）後のコード・docs の用語と、日本語の対話で使う言い方の対応表。
> 意味の正本は各 ADR / docs（ここは索引）。「やめる言い方」は旧い家言葉で、対話・docs・コメントのいずれでも使わない。
> ◆ = 利用者の指示で確定。△ = 提案（要確認）。

## 用語の決め方（利用者の方針 2026-10-15）

- **意味から決める。英語の直訳はしない。** 英語の用語を見て訳語を作るのではなく、その概念が何かを
  言い表す日本語を選ぶ（例: series → 「シリーズ」ではなく「中間成果物」、spike → 「試作」、
  kill criterion → 「打ち切りの基準」）。
- 英語の用語は業界の標準語を使う。日本語は「カタカナで通じる語」か「ふつうの日本語」にする。
- 演算（numerics）の話と重み（weights / quants）の話で、同じ語（実用・参照・忠実）を使い回さない。
- 1 つの概念に 1 つの語。同じターンの中で揺らさない。
- 作業の単位は **計画 → フェーズ → ステップ** の 3 段で呼ぶ。

## 演算（numerics）と重み（weights）

| 英語（コード・docs） | 日本語（対話） | 意味 | やめる言い方 | 正本 |
| --- | --- | --- | --- | --- |
| numerics profile ◆ | 数値プロファイル | 見送り（2026-10-18・ADR 0126 は deferred — 0.15.0 には無い）。`SessionOptions` の実行形の束。`practical` / `reference` の 2 値 | 層（実用層・参照層）・既定経路 | ADR 0126（deferred・0058 / 0110 の改定は発効せず） |
| practical profile ◆ | 実用プロファイル | 見送り（同上）。実装されれば既定で、形と adapter の能力で E / C / R の変種を選ぶ。近似（Q）は含まない。今の既定の実用側は manifest の実用プリセット（`session` の束） | 実用層・実用経路 | 同上 |
| reference profile ◆ | 参照プロファイル | 見送り（同上）。opt-in の knob の値として予定していた「省略値の束（自動選択なし）」。今はその状態が runtime の既定そのもの = 参照経路（次の行） | 参照層・既定経路 | 同上 |
| reference path ◆ | 参照経路 | runtime の省略値の経路（数値ノブを全て省略した Session）。sha 行の参照行・オラクル・上流一致の根。2-8 の裁定（2026-10-18・1-1）で「やめる言い方」から戻した | 参照層・既定経路・参照席 | ADR 0147 決定 1・6 |
| requirement level △ | 要求水準 | プリセットが計算ごとに宣言する「基準カーネルからどれだけ離れてよいか」。`exact`（この機で基準カーネルと同じビット）/ `reorder`（加算順が違ってよい・op の帯の内）/ 名前つきの近似。`exact` / `reorder` は `SessionOptions.numerics`（`level` = モデル全体・`ops` = op の種類ごと: linear / attention / rms_norm）と manifest の `session.numerics` で宣言する。近似は個別のオプションのまま | E / C / R / Q の 1 文字 | ADR 0152 決定 2 |
| reference kernel △ | 基準カーネル | op ごとに 1 つ、ビットを凍結するカーネル。`exact` で走る。未実装の呼び分け（今は参照経路のカーネル） | — | ADR 0152 決定 3 |
| strategy registry △ | 戦略の登録簿 | op ごとのカーネルの実装戦略の一覧。recipe・融合・見積もり・census・検証キャッシュが同じものを読む。`linear`（`linear-strategies.ts`）と states 系の attention（`state-attention-strategies.ts`）には有り・ほかの op は未実装 | — | ADR 0152 決定 8 |
| regression corpus △ | 回帰コーパス | 実モデルのグラフを数層に切ったもの（幅は実寸）+ seed から生成した重みで、runtime が自分のテストとして回す集合。融合の同一性・決定性（u32）と環境ごとの sha256 行を確かめる。`exact` と `reorder` の距離は記録だけ | — | spec/verification.md |
| kernel-set fingerprint △ | カーネルの集合の指紋 | テストファイルが dispatch した WGSL（ラベルと sha256）の集合。テストの setup が記録し、sha の参照値に一致した run ごとに `outputs/references/` に残すので、不一致のメッセージが変わったカーネルを示す。参照値の行への格納と集合による fail / warn の規則、検証キャッシュのキーとしての利用は未実装 | — | ADR 0152 決定 4・6・spec/verification.md |
| verification cache △ | 検証キャッシュ | 環境・データ・コードのキーが変わっていないテストファイルの結果を再利用する仕組み。既定（`record`）は全部走らせて記録だけ、`KARUME_VERIFY_CACHE=reuse` で記録が有効なファイルを走らせず skip 1 件として表示する（pass としては数えない） | — | spec/verification.md |
| module identity △ | モジュールの同一性 | 検証キャッシュのコード層が閉包の各モジュールを比べる値。位置を除いた構文木の sha256（`ast:`、コメントとトークン間の空白は含まない、template literal の本文は含む）か、バイトの sha256（`bytes:`、TS / JS 以外・構文解析できないもの・`?raw` の import・ソースを束ねるテストの閉包） | — | spec/verification.md |
| original weights ◆ | オリジナルの重み（忠実な重み） | Karume 側で量子化していない重み。上流の格納のまま（f32 → f32・bf16 → bf16・上流が f16 なら f16・QAT はその整数）で演算は f32 | 忠実席・参照席・忠実な席 | ADR 0128 決定 4・0131 |
| q4_0 QAT line △ | q4_0 QAT 系 | Gemma 4 の配布 `karume-gemma4-qat`。Google の q4_0 QAT チェックポイント（E2B / E4B / 12B / 26B A4B）を、チェックポイント自身が持つ 4-bit の格子のまま丸め直さずに取り込み（格子の取り込み・26B の expert は step が f16 の `int4-sym-g-f16`）、各モデルに QAT の MTP drafter が付く（26B の drafter は expert を全常駐したときだけ動く）。契約は通常の `gemma4/1` | — | ADR 0097 追記 10 |
| mobile QAT line △ | モバイル QAT 系 | Gemma 4 の配布 `karume-gemma4-qat-mobile`（旧 `karume-gemma4-qat`）。公式モバイル版の固定 INT2 / INT4 / INT8 と SRQ を保つ E2B / E4B。契約は `gemma4-qat/1` | 「QAT 版」だけで呼ぶ（2 系統あるので取り違える） | ADR 0097 追記 10 |
| quantized weights ◆ | 量子化された重み | i8 / i4 / i2 の格納型。`quant` の明示指定で選ぶ | 実用席の重み | 同上 |
| storage dtype | 格納型 | コンテナに書いた重みの形（f32 / f16 / bf16 / i8 / i4 / i4f16 / i2 / i32） | — | glossary.md |
| activation quantization | 活性量子化（a8） | 活性を int8 に量子化して計算する実行形。品質に効くのでプリセットの中身（明示） | — | ADR 0025 / 0030 |
| oracle | オラクル | 正しさの物差しになる自前の参照実装（TS 鏡像・f64 参照） | — | ADR 0005 / 0147 |
| tolerance band △ | 許容帯 | オラクルとの差の上限（`atol + rtol·\|ref\|`） | 帯 | op-tolerance.ts |
| contract class (exact / composition / reorder / approximation) | 契約クラス（Exact・Composition・Reorder・近似） | 数値を変える変種がどの形で正しさを示すか: Exact = TS の鏡像と atol 0 / Composition = ホストで丸めた入力 + 既存の f32 カーネルと atol 0 / Reorder = 加算順だけが違う（帯は参照の op と同じ）/ 近似 = 誤差モデルから導いた広い帯 | E / C / R / Q の 1 文字 | ADR 0147 決定 2 |
| variant | 変種 | あるノブの値 1 つに対応するカーネル経路 | 入居者 | ADR 0147 決定 6 |
| option / knob △ | オプション（ノブ） | `SessionOptions` の個別の設定 | 席（実行の席） | ADR 0147 決定 6 |
| fallback △ | フォールバック | 形や limit が適格でないとき参照の変種へ落ちること。診断のパイプラインキーに必ず出る | 縮退・沈黙縮退 | ADR 0147 決定 8 |
| auto-selection | 自動選択 | 見送り（2026-10-18・ADR 0126 は deferred）。実用プロファイルが形 / adapter で変種を選ぶこと。選択は確認可能で、ノブで上書きできる ◆ | auto | ADR 0126（deferred） |
| packed | packed | 1 語 / 1 byte に複数の整数要素を詰めた格納（`i4` は 1 byte 2 要素・`i2` は 4 要素） | — | ADR 0069 決定 2 |
| group_size | group_size | `i4` の scale 1 個が担当する K 方向の連続要素数（exporter 側の名前・容器では `groupSize`） | グループ量子化（「group 量子化」で統一する） | ADR 0069 決定 2 |
| scale companion | scale companion | 量子化重みの復元係数を持つ別 block（束縛表の `encoding.scale`） | — | ADR 0108 決定 11 |
| split scale △ | 分割 scale | 1 block に収まらない scale companion を、データの piece と同じ行範囲で piece ごとの block に分けたもの（束縛表の `encoding.scale.pieces`・全部 piece 1 の part に置く）。読み手は 1 本につないで Session 構築へ渡す | — | ADR 0108 追記 15 |
| PLE (Per-Layer Embedding) | PLE | 層ごとに足し込む補助 embedding。グラフの外の表からホストが行を読む | — | ADR 0085 |
| SRQ (Static Range Quantization) | SRQ | 学習時に決めた固定 scale で活性を int8 の格子へ丸めて戻す処理（計算は f32 のまま） | — | ADR 0097 追記 2 |
| w8a8 | w8a8（重み 8bit × 活性 8bit 整数内積） | 重み i8 × 活性 per-token i8 の整数内積の経路（`linearCompute: "a8"`） | — | ADR 0025 |
| channel-major quantiser (per-pixel quantiser of conv3d w8a8) △ | conv3d w8a8 の画素ごとの量子化（チャネル順の形） | conv3d の入力 `x[Cin, P]` を格納の並びのまま 1 dispatch で読み、画素ごとにチャネル方向の amax を取って `quantize_rows` と同じ語と scale を書く量子化（ビット同一・2026-10-26 に転置コピー + `quantize_rows` から置き換え） | — | ADR 0133 追記 2026-10-26（channel-major quantiser の節） |
| w4a8 | w4a8 | 重み i4 × 活性 per-token i8 の整数内積の経路 | — | ADR 0076 |
| integer dot product | 整数内積 | 量子化した整数どうしを int32 累算で掛け合わせる実行形 | — | ADR 0025 / 0076 |
| integer GEMV (`integerGemv`) △ | 整数 GEMV | packed 活性の SRQ コードと重みの整数コードの積をグループごとに厳密な整数で足し、scale は最後に決まった順で 1 回だけ掛ける decode 用 GEMV（opt-in・QAT E2B の計測した形だけ） | — | ADR 0140 |
| byte-plane GEMV (`linearGemvPlanes`) △ | バイトプレーン GEMV | i2 の重みの語をバイトプレーンに分け、`unpack4x8unorm` と厳密な変換で −2..1 の値にして f32 の活性と掛けて足す decode 用 GEMV。参照との違いは足す順と、チャネルの scale を和の後で 1 回掛けることだけ（契約クラス R・linear が `reorder` のときに private な Session キー `[REORDER_STRATEGIES]` でだけ選ぶ・QAT E2B の lm_head の形だけ） | — | ADR 0141 |
| row block of a parallel row (`rowBlock`) | 並列 GEMV の行ブロック | プロファイルの行がこの欄を持つ形状が M = 2〜8 で取る並列 GEMV の形。1 スレッドが 1 列の 1 レーンを複数行ぶん受け持ち、重みの読み出しと decode を 1 回にまとめる。出力は同じ lanes の並列 GEMV と語単位で同一 | 逐次 GEMV の行ブロック（スレッド数の目標から高さが決まる）とは別 | `docs/spec/geometry-profiles.md` |
| sequential variant (`c<cols>u<unroll>`) | 逐次 GEMV の変種（`c32u4` のように書く） | 1 行の逐次 GEMV の形。`cols` = 1 workgroup が受け持つ出力列数、`unroll` = 積和の前にまとめて読む重みの語数。どの変種も同じ積を同じ順に足すので出力の語は同じで、選択は速さだけ | — | `docs/spec/geometry-profiles.md` |
| per-shape exception (of the sequential variant) | 形状ごとの例外 | プロファイルの `linearGemv.sequential.shapes` の行。格納型と重みの形状ごとに、1 行のときだけ一般の変種の代わりに走る変種を持つ。既定プロファイルには計測済みのどの機でも遅くならない行だけを置き、ある機だけが得をする行はその機のテーブルに置く | — | `docs/spec/geometry-profiles.md` |
| visit (decode bench) | visit | `gemma4-bench` の 1 ラウンドの中の、あるアームの 1 回ぶん（パイプラインを作って chat を回して解放するまで。プロファイルのスイッチがある bench ではデバイスも visit ごとに取る）。数 % の差は chat ではなく visit を単位にし、ラウンドで対にして比べる | 訪問 | `docs/spec/workbench.md` |
| packed int8 activations | packed 活性 | 固定 SRQ の int8 コード 4 個を u32 1 語に詰めて並列 GEMV へ渡す形 | — | ADR 0105 |
| fake-quant | fake-quant | 重みを量子化格子へ丸めて f32 のまま持つ処理 | — | `tools/exporter/src/karume/quantize.py` |
| quality measurement (`quality.json`) | 品質計測 | export 時に torch CPU で測る量子化誤差の記録 | — | ADR 0113 決定 4・5 |
| preset derivation rule (BiRefNet) | プリセットの導出規則 | checkpoint ごとに上流の格納型からプリセットを導く規則 | 席の導出規則 | ADR 0113 追記 2026-10-11 |
| RTN (Round To Nearest) | RTN | 校正なしの最近接丸め | — | ADR 0019 / 0069 |
| GPTQ | GPTQ | 校正データで丸めを補正する方式（出荷は格子が RTN と同じ版） | — | perf-ledger Q-6 |
| fixed quantization (importing QAT) | 固定量子化 | 上流 checkpoint の整数と scale を再量子化せずに書く経路 | — | ADR 0097 追記 3 |
| grid import (QAT) △ | 格子の取り込み | QAT のチェックポイントが持つ 4-bit の格子（32 要素ごとの整数 [-8, 7] と 1 つの step）を丸め直さずに取り込むこと。q4_0 QAT 系（`karume-gemma4-qat`）の E2B / E4B / 12B の重み、E2B / E4B の PLE（索引 schema 4）、QAT の drafter で使う | 丸め直し | glossary.md・ADR 0128 追記 2026-11-03 |
| level (reference / practical / opt-in / preset) △ | 参照レベル / 実用レベル / opt-in レベル / プリセット | 経路の目的と受け入れの道筋（契約クラスとは別の軸） | 層・参照層・実用層 | ADR 0147 決定 1 |
| approximate reference / declared approximation △ | 宣言した近似（近似を含む参照） | 唯一の経路にある近似。オラクル・上流との距離・理由を記録する | — | ADR 0147 決定 10 |
| default-on fusion △ | 既定オンの融合 | 融合前とビット同一で、オプションなしで走る融合 | — | ADR 0147 決定 5・9 |
| Session canary △ | Session 構築時のカナリア | 融合と融合前を同じ入力で走らせ u32 で比べる。不一致なら警告して外す | — | ADR 0147 決定 9 |
| canary | カナリア | 実行時に小さな入力で正しさを確かめる仕組み | — | ADR 0147 決定 6・9 |
| known-answer canary △ | 既知解カナリア | 事前に計算した答えと比べるカナリア | — | ADR 0147 決定 6・9 |
| applicability check △ | 適用可否の判定 | オプションがグラフに効く場所を持つか、構造的に不可能かを admission で判定する | 受理表 | ADR 0147 決定 7 |
| applicability query (`sessionSettingChoices`) △ | 適用可否の問い合わせ | 同じ判定をプリセットごとに公開 API で返す（manifest と part 0 だけで・GPU も重みも読まない）。設定ごと・値ごとに、プリセットの宣言にその設定だけを足したときの判定 | — | spec/numerics.md、ADR 0147 決定 7 |
| session settings (`SessionSettings`) △ | セッション設定 | 呼び出し側が Session に渡す数値オプション 8 つ。`session` オプション 1 つにまとめて渡し（Gemma 4・Anima・Irodori）、プリセットの `session` に重ねる | — | spec/numerics.md |
| place (of an option) △ | 置き場 | オプションの値が、ある束縛でカーネルを選ぶ演算。受け取る Session のどれにも置き場がない値は admission で拒否する（何も変えないため） | — | spec/numerics.md |
| receiving Session, routing (`SessionRouting`) △ | 受け取る Session、ルーティング | ファミリーが合成した設定を渡すコンポーネントと、それぞれが受け取るキー、借り手の貸し手。admission はこれらの Session のグラフで設定を判定する | — | spec/numerics.md |
| device-capability switch △ | 機能不足による切り替え | adapter に機能が無いとき定めた経路へ移る（警告とパイプラインキー） | 縮退・沈黙縮退 | ADR 0147 決定 8 |
| dominated configuration △ | 劣位の構成 | 同じ速さで明らかに品質が悪い、または同じ品質で遅い構成 | — | ADR 0147 決定 3 |
| `int4-sym-g-f16` (`i4f16`) △ | i4f16 | int4 と同じ詰め方のバイトに、グループごとの step を f16 で持つ codec。`expert_linear` だけが読む（Gemma 4 26B の expert） | — | ADR 0145 決定 3 |
| conv3d w8a8 / `conv8` △ | conv3d の w8a8（`conv8`） | conv3d の整数内積の経路。入力の画素ごとにチャネルにわたって int8 にした活性 × int8 の重み（`convCompute: "a8"`） | — | ADR 0133 |

## 配布と資産

| 英語（コード・docs） | 日本語（対話） | 意味 | やめる言い方 | 正本 |
| --- | --- | --- | --- | --- |
| preset ◆ | プリセット（会話では「quant の選択肢」でもよい） | 配布形が「重みの格納型 + 実行ノブ」を束ねた名前（`i4-fast` など）。manifest の `quants` の項目 | 席・quant 席・実用席・参照席 | ADR 0074 / 0075 |
| default preset ◆ | 既定のプリセット | manifest の `defaultQuant`。モデルごとに保守者が実測（速度 / メモリ / 品質）で選んで記録する実用のプリセット（量子化を含むことがある）。オリジナルの重みのプリセットは努力目標で opt-in | 既定席・忠実席 | ADR 0128（2026-10-17 書き換え） |
| family ◆ | ファミリー | モデルの種類（anima / wan / gemma4 …）。`@karume/models/<family>` | 系列（モデルの意味で） | CLAUDE.md |
| series ◆ | 中間成果物 | exporter が書く中間成果物のディレクトリ（`outputs/series/<name>/`）。配布形の 1 つ手前 | 系列（資産の意味で）・シリーズ | assets-layout |
| test assets | テスト資産 | 配布物に入らないテストの入力と参照（golden と corpus）。private dataset `hdae/karume-test-assets` を pin した版で `outputs/test-assets/` に取得する | テストアセット | ADR 0139 |
| distribution △ | 配布形 | HF に置く形（manifest + `krm`）。`models/` のミラー | — | ADR 0109 / container-v1 |
| container (`krm`) | コンテナ | 配布形の実体ファイル | — | container-v1 |
| export recipe | レシピ | モデル別の export 手順（`tools/export-recipes/`） | — | ADR 0065 |
| rebuild (a distribution) △ | 作り直す | 配布形を exporter から生成し直すこと | 焼き直す・焼く | release-runbook |
| dtype label | dtype ラベル | manifest の `quants[].weights` に書く綴り（格納型と同じ語彙） | — | ADR 0074 決定 2 |
| practical preset | 実用プリセット | `session` が空でないプリセット（実用の経路を束ねる）。自機 A/B で参照側のプリセットと比べる側。決定 1 の実用レベルとは別の語（実用プリセットが持つ R / Q のオプションは opt-in レベル） | 実用層・実用席 | ADR 0147 決定 1・11 |
| `krm` | krm | 重み block を持つコンテナ（model） | — | ADR 0108 決定 1 |
| `krg` | krg | 重み block を持たないコンテナ（graph）。`krm` からバイトコピーで抜ける | — | ADR 0108 決定 1 / 4 |
| descriptor (graph descriptor / model descriptor) | descriptor | コンテナ先頭に置く 2 文書の JSON（グラフ記述 / モデル記述） | ヘッダ（先頭 24 B 固定長の「ヘッダ」と混ぜない） | ADR 0108 決定 2 |
| const region | const 領域 | 重み非依存の定数を置く区画（グラフ記述が所有） | — | ADR 0108 決定 3 |
| block | block | 取得・検証・解放の単位（32 MiB 以下） | チャンク | ADR 0108 決定 5 / 7 |
| part | part | 配信粒度（ファイルの分割の単位） | — | ADR 0108 決定 6 |
| binding table | 束縛表（初出で「binding table」を併記） | `(グラフ名, initializer 名)` → 重みの供給 の対応表 | — | ADR 0108 決定 1 |
| supply form / shared declaration | 供給形 / shared 宣言 | 束縛表の値の唯一の形と、別 Session からの借用の IR 側の宣言 | — | container-v1 §5 |
| codec | codec（展開経路の名前で呼ぶときは「格納型」） | 量子化格納の詰め方・値域・scale の形・復元式をまとめた登録名 | — | ADR 0108 決定 12 / 13 |
| codec ledger | codec 台帳 | codec の格納形式をリポ内の不変データとして 1 か所に置いたもの | — | ADR 0108 決定 12・追記 12 |
| `encoding` | encoding | 束縛表の各エントリが持つ供給記述 | — | container-v1 §6 |
| `packing` | packing | 1 packing block の要素数・バイト数・先頭の整列（bit 数は派生値） | — | ADR 0108 決定 10 |
| layout (decode path) | 展開経路 / layout | codec の登録名から派生するランタイムの復元経路の種別 | — | `packages/runtime/src/format/container/codecs.ts` |
| `rowAxis` | rowAxis | scale の「行」に当たる軸（`0` / `1`） | — | ADR 0108 決定 11 |
| `groupSize` | groupSize（exporter の Python 側の `group_size` と同じ概念） | 1 個の scale が担当する行方向の連続要素数 | — | ADR 0108 決定 11 |
| ternary | 三値 | 値域 `{−1, 0, +1}` の codec（詰め方は `int2-off` と同じ） | 1.58bit | ADR 0108 決定 13 |
| scale-ledger uniqueness | 台帳の単一性 | 1 つの重みに scale 台帳は 1 本で、確定したら引き直さない規律 | — | ADR 0108 追記 9 |
| bit-plane decomposition | ビット面分解 | 奇数 bit（3 / 5 / 6 / 7）のための予約方式 | — | ADR 0108 決定 14 |
| single form / split form | 単一形 / 分割形 | 全 part を 1 ファイルへ連結した形 / part ごとに独立ファイルへ割った形 | — | ADR 0108 決定 3 |
| scan-type / seek-type sources | scan 型 / seek 型・保持枠 | hub の取得面が block を読む 2 形（part を全量読む / block ごとに位置読み） | — | ADR 0109 決定 7 |
| verified / unverified source | 検証済みの取得元 / 未検証の取得元 | 取得元が part のバイト列を既に検証したか（`BlockSource.verified`） | — | ADR 0109 決定 7 |
| merged concurrent fetches (single-flight) | 同時取得の合流（single-flight） | 同じ内容キーへの並行の全量取得をプロセス内で 1 本に束ねる仕組み | — | ADR 0080 追記 2026-10-10 |
| in-memory container | メモリ内容器 | 手元のバイト列を、容器ファイルを書かずに `krm` と同じ経路へ載せる runtime の面 | — | ADR 0108 追記 4 |
| merge layer | 合流層 | グラフ宣言と束縛表を重み取得前に合わせ、格納の規則を 1 か所で掛ける層 | — | container-v1 §13.3 |
| admission | admission | 重みを 1 バイトも取る前に、宣言だけで Session を作れるかを判定すること | — | container-v1 §13.3 |
| sequential block upload (lazy items) | block の逐次転送 | Session 構築が block を 1 本ずつ GPU へ上げて手放す形 | — | container-v1 §11 |
| supply read-ahead (Session build) △ | 供給の先読み | Session 構築が、上げている item の先の block を最大 2 本読んでおくこと。供給の順番全体で数えるので part の境界をまたぎ、今の part のフェンスを待つ間に次の part を読む | — | ADR 0108 追記 14・`READ_AHEAD_BLOCKS`（executor.ts） |
| migration CLI | 移行 CLI | 旧形式を新コンテナへ変換する Python の道具 | — | ADR 0108 決定 18 |
| three hash roles | ハッシュの役割 3 分離 | 期待ハッシュ・派生キャッシュキー・内容ハッシュを同じ欄で兼ねない規律 | — | ADR 0108 決定 8 |
| piece | piece | 上限を超えるテンソルの行範囲分割（束縛表の `pieces[]`） | — | container-v1 §5 |
| shard | shard（旧配布形の話に限る — 現行の話では part と言う） | 旧配布形のファイル分割単位 | — | ADR 0081 / 0090 |
| manifest `karume/6` | manifest v6 / `karume/6` | コンテナ配布形の入口の manifest（`karume/5` に `nameMap` を足した形） | — | ADR 0109・ADR 0153 |
| cross-repository reference | 越境参照 | manifest の FileRef が別の HF リポの commit を指して部品を読む形 | — | ADR 0038 §7 追記・ADR 0109 決定 3 |
| component replacement (`components`) | 部品の差し替え（`components`） | 別の `karume/6` リポの同じ役割の部品で差し替えること | 部品差し替え席 | ADR 0108 決定 19・ADR 0109 決定 10 |
| PLE index schema 3 | PLE 索引 schema 3 | コンテナの資産に入れた PLE の索引。scale は行ごとに f32 が 1 つ | — | ADR 0085 追記 2026-09-22 |
| PLE index schema 4 △ | PLE 索引 schema 4 | schema 3 に必須の `groupSize` を足し、`groupSize` 個の値ごとに f32 の scale を 1 つ持つ PLE の索引。q4_0 QAT 系の int4 の表（`groupSize` 32）の形 | — | ADR 0085 追記 2026-11-04（schema 4） |
| PLE index schema 5 △ | PLE 索引 schema 5 | bf16 の表の PLE の索引。値はチェックポイントの bf16 のまま（1 値 2 バイト）で、scale の表を持たない。通常の gemma4 の `bf16` プリセットの形 | — | ADR 0085 追記 2026-11-04（schema 5） |
| converting source △ | 変換しながら供給する取得元 | `@karume/convert` の `BlockSource`（`openConvertingSource`）。読まれる block ごとにテンソル一覧の重みをその場で符号化し、配布形のプリセットのコンテナとして渡す（`int8-sym` / `bf16` / `f32`・exporter とビット単位で同じ） | — | spec/convert.md |
| plan (of a conversion) △ | 変換先の割り付け | 変換先プリセットの part 0 を「何を作るか」として読んだもの（初期化子ごとの codec・`rowAxis`・`groupSize`・scale・piece の行範囲・各 block の位置）。グラフからは導かない | 計画（作業の計画とは別の語） | spec/convert.md |
| tensor list △ | テンソル一覧 | 変換の入力。テンソル名 → 要素型（`F32` / `F16` / `BF16`）・形状・バイトを読む関数 | — | spec/convert.md |
| name map △ | 名前の対応表（name map） | 上流の重みファイルのキーが、どの部品のどの初期化子かを書いた JSON（`karume-name-map/1`）。配布形は `name-map.json` に持ち、manifest の `nameMap` が指す | — | spec/convert.md・ADR 0153 |
| layout (of a name map) △ | 上流ファイルの構成 | 上流の重みがどの形で置かれているか（1 ファイルか、部品ごとのファイルか）。ファイルのキーから見分ける。codec の展開経路の layout とは別 | — | spec/convert.md |
| ranged reader (safetensors) △ | 範囲読み出しのリーダー | `{ size, read(offset, length) }`。ヘッダだけで開き、テンソルごとにちょうどそのバイトを 1 回の範囲読み出しで読む | — | spec/safetensors.md |
| single file (weights) △ | 単一ファイルの重み | 利用者が持つ上流形式の重みファイル（上流の公開版やファインチューン・1 ファイルに複数の部品）。`fromSingleFile` が配布形と組み合わせてパイプラインを作る | 単一形（コンテナを 1 ファイルにまとめた形とは別） | spec/single-file.md |
| converted component △ | 変換して読む部品 | 重みがテンソル一覧から来る部品。part 0・const part・資産の part だけを取得し、残りの part は変換で作る | — | spec/single-file.md |
| role table (single file) △ | 部品の役割の表 | ファミリーが `fromSingleFile` に宣言する、ファイルから取る部品・ファイルに必須かどうか・変換先のコンテナ | — | spec/single-file.md |

## 検証

| 英語（コード・docs） | 日本語（対話） | 意味 | やめる言い方 | 正本 |
| --- | --- | --- | --- | --- |
| check ◆ | チェック | 自動テストの検証項目 1 つ | 門 | ADR 0005 |
| sha256 regression check △ | sha256 の回帰チェック | 出力の成果物の sha256 を環境ごとの参照値と突き合わせる検査。決定性（同機ビット不変）を見る | sha 門・移植の門 | ADR 0106 |
| reference value / row △ | 参照値（の行） | 環境キーごとに持つ期待 sha256。書くのは `write` / `rewrite` | 行・参照行・実用行・ゴールデン（参照値の意味で — torch 由来の golden と混ぜない） | ADR 0106 |
| artifact ◆ | 成果物 | sha256 を採る出力ファイル（PNG / WAV / f32 safetensors） | 実物 | ADR 0106 追記決定 6 |
| environment key | 環境キー | `<runtime>-<adapter>` の綴り（`deno-…` / `chrome-…` / `node-…`） | デバイス ID | ADR 0106 決定 2 |
| all-skip guard △ | 全 SKIP ガード | 検査が 1 本も走らなかった状態を赤にする検出器（GPU / 資産 / 配布形 / 参照値）。分かりにくいが頻出ではない。良い言い方があれば差し替える | 門番・参照門 | ADR 0005 / 0106 |
| lane | レーン | verify の実行単位（core / ファミリーごと） | シャード・グループ | ADR 0005 追記 |
| golden | golden | 上流（torch）由来の期待値。許容差つき | — | ADR 0005 |
| cut model △ | カットモデル | 26B を先頭の N 層だけで書き出したモデル。GPU に載らない機で移植を確かめる | 切ったモデル・短縮モデル | ADR 0145 |
| near-tie (routing) △ | ニアタイ | router の確率の差が床より小さく、どちらの順・どちらの expert でも正しい行。別枠で報告する | 僅差・同点 | ADR 0145 |
| exact expert cache △ | expert キャッシュ | 各層の expert のうち slots 個だけを GPU に置き、ミスした run はやり直して、全常駐とビット同一の出力にする仕組み | 近似キャッシュ（別物） | ADR 0146 |
| host tier △ | RAM 層 | expert キャッシュで配布物の手前に置く RAM（`hostBytes` の予算内で expert を保持し、ミスをここから上げる） | ホスト席・RAM 席 | ADR 0146 追記 2026-11-10 |
| staging ring △ | ステージングリング | expert をプールへ上げるための MAP_WRITE の upload buffer の環（sliding KV の ring とは別物） | 中継リング | ADR 0146 決定 5 |
| self-speculation (expert cache) △ | 自己投機 | expert キャッシュ上で、今ある expert だけで数トークン下書きし、それを 1 回の run で検証して、ミスより前の正確な行だけを確定する decode | 自己推測 | ADR 0146 決定 8・追記「scheme B as built」 |
| peek (sampler) △ | peek | 乱数を消費せずに、`next` が先で引くトークンを覗く sampler の呼び出し | 先読み抽選 | ADR 0146 追記「scheme B as built」 |
| slot table △ | スロット表 | expert id → プールのスロット番号の表（−1 = 未常駐） | 席表 | ADR 0146 |
| fake-quant golden △ | fake-quant の golden | torch に活性量子化を掛けて採った期待値 | 鏡像 golden | glossary.md |
| census | census | 変種のパイプラインキーが実際に走った本数の検査（黙って落ちるのを防ぐ） | — | ADR 0147 決定 2 |
| self A/B △ | 自機 A/B | 同じ機で参照経路（省略値）と実用プリセットの出力を比べる検査 | 自機 A/B 門 | ADR 0147 決定 2 |
| difference floor △ | 差の下限 | 自機 A/B で「1 bit 以上違う」こと（束が丸ごと効いていない状態の検出） | 床 | ADR 0147 決定 2 |
| collapse ceiling | 崩壊上限 | 自機 A/B の相対 RMS の上限 | — | ADR 0147 決定 2 |
| fault injection | 故障注入 | チェックが空振りでないことの証明（わざと壊して赤にする） | — | ADR 0147 決定 2 |
| determinism | 決定性 | 同じ機・同じ入力・同じプリセットで出力バイトが同一 | ビット同一（主張としての） | ADR 0147 決定 11 |
| upstream parity | 上流との一致 | 数値または意図の水準で上流と合っていること。上流のバグは写さない | 100% 一致 | ADR 0005 追記 2026-10-11 |
| port △ | 移植 | 上流の処理を Karume に書き写すこと | 写す | — |
| acceptance | 検収 | ステップの完了条件を満たしたことの確認 | — | — |
| decision | 裁定 | 利用者が選んだ結論（ADR に記録） | — | docs/decisions |
| retrieval test △ | 検索テスト | 長いプロンプトの決まった位置に事実を置き、それを問う試験（長いコンテキストでの再現率を見る） | — | research 2026-11-06 |
| recording mode (`KARUME_REFERENCE`) | 作るモード | 参照値の行を実測から作る指定（`write` / `rewrite`） | — | ADR 0106 決定 3 |
| held row (explicit SKIP per environment key) | held 行 | その機でプロセスごと落ちるファミリーを、環境キーの行で明示 SKIP する表 | — | ADR 0106 追記決定 8 |
| results directory (`outputs/verify/`) | 結果のディレクトリ | 走行ごとの `results.json` と成果物の置き場（追跡外・消して安全） | 結果の席 | ADR 0106 決定 5 |
| measurements | 実測 | 許容差判定が出した差の記録（`results.json` の `cases[].measurements`） | 計測値・メトリクス | ADR 0106 追記決定 2 |
| four-point kernel check | 4 点型 | R / Q の変種のカーネルのチェック（f64 との差・参照経路との A/B・構造的保証・故障注入の記録） | — | ADR 0147 決定 2 |
| full-eligibility check | 完全適格の検査 | 融合 attention の全 dispatch が宣言した変種を通ったかを比で見る検査 | — | ADR 0147 決定 2 |
| reference-path rows / practical-preset rows | 参照経路の行 / 実用プリセットの行 | sha の参照値の行の 2 クラス（`session` が空なら参照経路の行） | 参照行・実用行 | ADR 0147 決定 11 |
| acceptance table (`FamilySessionPolicy`) | 受理表 | ファミリーごとに manifest の宣言と明示指定のどのキーを受けるかの網羅表。ADR 0147 決定 7 で適用可否の判定に置き換え、2026-11-28 に削除した（ファミリーが持つのはルーティングだけ） | — | ADR 0147 決定 7 |
| reference partner | 参照側のプリセット | 実用プリセットと同じ重みで `session` が空のプリセット（自機 A/B の相手） | 参照席 | `packages/e2e/tests/helpers/ab-gate.ts` の `referencePartnerOf` |
| relative RMS error (relRms) | 相対 RMS 誤差 | 出力ごとの ‖x − 参照‖₂ / ‖参照‖₂ | — | ADR 0147 決定 2 |
| different sample | 別標本 | 正しい実装どうしでも深い層の出力が同じ分布の別の標本になること、またその標本 | — | ADR 0025 決定 6 |
| perturbation ensemble | 摂動アンサンブル | 埋め込みの出口に微小な乱数を入れて回した別標本の束 | — | ADR 0026 追記 2026-10-07 |
| census table (per bundle) | census 表 | 束ごとに変種の期待本数（ちょうど）を持つ表 | — | `packages/models/tests/helpers/census-table.ts` |
| timing mode (`gpuTiming`) | 計測モード | timestamp-query を要求した device での実行 | — | ADR 0021 決定 1・2 |
| split-pass timing △ | dispatch ごとの計測 | dispatch を 1 つずつ計時つきの pass に分けて測る。kernel ごとの時間が出るが、pass ごとの固定費（約 4 µs）が乗る | — | research 2026-10-27 §3 |
| grouped-pass timing △ | まとめた pass での計測 | 製品の pass を、ある種類の kernel の前後でだけ分けて測る。その種類の時間を直接測れる | — | research 2026-10-27 §3 |
| burst-free composite △ | 遅い区間を除いた合成値 | prefill の chunk の位置ごとに最速のサンプルを足したもの | — | research 2026-10-27 §3 |
| poison values (fault injection) | 毒値 | 書かれずに残った要素を見つけるため、実行前に NaN などで埋める故障注入の手法 | — | ADR 0004・0014 |
| upstream-error band △ | 上流誤差の許容帯 | f64 のオラクルに対し、同じ入力での上流自身の f32 誤差の倍数で決める許容帯（gated_delta_scan では上流 2 関数の大きい方の 2 倍） | — | ADR 0135 決定 6 |
| IR CPU reference execution △ | IR の CPU 参照実行 | 容器のグラフを、runtime の op ごとの TS 参照実装（`applyReferenceOp`）で CPU 上に 1 op ずつ回すこと（重みは容器自身の i8 などを復号して使う）。Qwen3.5 のテキストエンコーダの GPU チェックのオラクル（torch の golden ではないので既定のレーンで回す） | — | ADR 0137 決定 6 |
| band case / acceptance case △ | 帯のケース / 受け入れのケース | 実測から帯を決めるときの 2 つの入力の組。帯のケースの最悪値の定数倍が帯になり（ADR 0118 決定 8 では × 5）、受け入れのケース（別の seed・条件・境目）がその内に入ることを確かめる。帯のケースは自分の帯では赤にならないので、検査を赤にできるのは受け入れのケースと故障注入だけ | — | ADR 0118 決定 8・追記 2026-10-02 |
| export fidelity check (A) △ | エクスポートの一致チェック | 公開 krm と fake-quant の eager の比較 | — | ADR 0147 決定 4 |
| patch fidelity check (P) △ | パッチの一致チェック | パッチあり / なしの上流 eager の比較 | — | ADR 0147 決定 4 |
| host-glue check (F) △ | ホスト側処理の一致チェック | スケジューラ・トークナイザ・前後処理を上流と bit 一致で比べる | — | ADR 0147 決定 4 |
| runtime fidelity check (B) △ | runtime の一致チェック | GPU と IR の CPU 参照実行の比較（参照経路・小さな入力） | — | ADR 0147 決定 4 |
| op-level check (C) △ | op 単位のチェック | 各 op の kernel を TS オラクルと許容帯（√K 則）で比べ、中核の op には故障注入を足す。決定 4 の「チェック C」は契約クラス C とは別物 | クラス C | ADR 0147 決定 4 |
| plan-transformation identity (D) △ | 計画変換のビット同一性 | 融合・row block・geometry が融合前の計画とビット同一 | — | ADR 0147 決定 4 |
| loop and state equivalence (G) △ | ループと状態の等価性 | チャンク prefill・decode・drafter を 1 パス実行と比べる | — | ADR 0147 決定 4 |
| cross-implementation audit △ | 他実装との突き合わせ | 取り込み時に他実装とモデルコードを比べて記録する | — | ADR 0147 決定 4 |
| deviation record △ | 上流との相違の記録 | 上流のバグを写さなかった箇所と、それぞれのチェック | — | ADR 0147 決定 4 |
| workbench | workbench（訳さない） | チェックと計測を GPU 上で実行し、1 回の実行につき JSON の記録を 1 つ残す private のブラウザアプリ（`apps/workbench`）。ADR 0152 が harness と呼ぶもの | ハーネス | spec/workbench.md |
| batch (workbench) | バッチ | workbench のエントリの実行（エントリの id とパラメータの値）を順に並べた JSON ファイル。シェルと Node のコマンドが 1 回の操作で順に実行し、ステップごとに `batch` 欄つきの通常の記録を 1 つ残す。追跡するものは `apps/workbench/batches/`・追跡しないものは `inputs/workbench/batches/`。条件・繰り返し・期待値は持たない | — | spec/workbench.md#batches |
| per-GPU evidence record △ | GPU ごとの証拠の記録 | workbench の kernel-check エントリの記録を vendor / architecture / backend / browser ごとに残す | — | ADR 0147 決定 9 |
| kernel identity check (`kernel-check`) △ | カーネルの同一性チェック | バックエンドのコンパイラが同じ式を同じに扱う前提のカーネル変種や書き換えが、元のカーネルと同じ出力の語（u32）を書くかをバックエンドごとに確かめる 13 項目。runtime の Node の GPU テストと workbench の `kernel-check` エントリが同じ実装（`@karume/kernel-checks`）を回す | — | packages/kernel-checks/README.md・spec/workbench.md |
| reorder strategies key (`REORDER_STRATEGIES`) △ | reorder 戦略の非公開キー | adapter に依存する reorder の戦略（subgroup32 の GEMV と RMS・バイトプレーン GEMV・fold なしの並列 attention）を選ぶ private な Session キー。Session が自分で選ぶことはない | — | session-types.ts |
| disabled fusion rules key (`DISABLED_FUSION_RULES`) △ | 融合を外すテスト用キー | 組み込みの融合ルールを名前で外すテスト専用の Session キー（融合なしの側を作る） | — | session-types.ts |
| Session A/B △ | Session A/B | 速さのための融合を、run 全体の wall clock で採るか決めるチェック（A B B A の順・出力は u32 で比較）。判定は adopt / reject / inconclusive | — | ADR 0117 追記 2026-11-11 |
| arm (session A/B) △ | アーム | Session A/B の片側（`open` / `run` / `report` / `close` を持つ値） | — | session-ab.ts |
| noise floor (session A/B) △ | ノイズの下限 | 1 ラウンドの中でアームが自分自身に対して動く幅。差がこの中なら inconclusive | — | session-ab-judge.ts |
| twin-graph test (fusion) △ | 融合の双子グラフのテスト | 融合した Session と、同じ値で融合しない Session を GPU で比べ、出力を u32 で比べるテスト | — | ADR 0040 追記 2026-09-12 |
| contract set △ | 契約一式 | op を足すときに一緒に入れるもの（`OP_CONTRACTS`・exporter の `ops.py` / `shapes.py`・`op-contracts.json`・CPU 参照・golden の `COVERAGE`） | — | ADR 0059 決定 7 |

## op の語彙

| 英語（コード・docs） | 日本語（対話） | 意味 | やめる言い方 | 正本 |
| --- | --- | --- | --- | --- |
| entry door △ | 語彙への入口 | op を IR 語彙へ足すときに ADR が要るかを決める 1 判定（Core ATen 帰属の実測） | 入場門 | ADR 0059 決定 2・0064 |
| export-eliminated layer △ | export で消える op | export 時の畳み込み・分解で消え、ランタイムに届かない op（旧第 0 層） | export 消滅層 | ADR 0059 決定 1 |
| extended atomic layer △ | 分解できない追加 op | 語彙内の合成で厳密同値に書けない非 core の op（旧第 1' 層） | 拡張原子層 | ADR 0059 決定 1・3 |
| extended composite layer △ | 分解できるが残す追加 op | 書けるが性能・意味のために残す非 core の op（旧第 2 層の残り） | 拡張分子層 | ADR 0059 決定 1・3・5 |
| `group_norm` △ | group_norm（GroupNorm の op） | GroupNorm の Core ATen 層の op。群ごとに平均 → 偏差の二乗和の 2 パスで統計を取り（木の形は固定）、チャネルごとの affine を掛ける | — | op-vocabulary の NOTE 2026-10-27・ADR 0138 決定 7 |
| Gated DeltaNet (GDN) △ | Gated DeltaNet（GDN） | value head ごとの dk × dv 行列を状態に持ち、token ごとに exp(g) で減衰させてから beta の強さで v へ向けて rank-1 補正する線形 attention の層。Qwen3.5 系で使う（MOSS-Image のテキストエンコーダは 32 層中 24 層） | — | ADR 0135 Context |
| `gated_delta_scan` △ | gated_delta_scan（GDN の走査 op） | GDN の再帰を担う提案中の op。`(q, k, v, g, beta) → o`・arity 5・f32・attrs 空。decode はその states 形 | — | ADR 0135 決定 1・4 |
| sequential scan (GDN) △ | 逐次スキャン | token を 1 つずつ進め、状態をレジスタに置く kernel の形。(a2) は value の列 1 本を key 方向に 8 スレッドへ分ける（この分け方は数値の一部）。全ての T でこの op の kernel | — | ADR 0135 決定 3 |
| text tower (Qwen3.5) △ | テキストタワー | Qwen3.5 のチェックポイントのうち、`lm_head` と画像側（vision tower）を除いた言語モデルの部分（埋め込み・decoder 層・最後の norm）。MOSS-Image はその最後の隠れ状態を読む | — | ADR 0137 |
| blocked scan (GDN) △ | ブロック化スキャン | (a3)。逐次スキャンの状態を 8 / 16 token ずつ UT 変換で進める形。長い T で速いが丸めが逐次スキャンと違う。性能の候補に留める | — | ADR 0135 決定 3 |
| chunked scan (WY / UT form) △ | チャンク形式（WY / UT 形式） | 上流の prefill の算法（64 token の chunk・3 dispatch）。RTX 3080 Ti ではどの T でも遅く不採用 | — | ADR 0135 決定 3 |
| accurate exp △ | 高精度 exp | 組み込みの exp の代わりに使う、範囲縮小つき多項式の exp。組み込みの偏りが減衰の積で溜まるのを防ぐ。GDN の走査では MUST | — | ADR 0135 決定 3 |
| `expert_linear` △ | expert_linear（MoE の射影の op） | routed MoE の射影をまとめた追加 op。`index` は E にわたる `topk` の出力 1 | — | ADR 0145 決定 2 |
| grouped form (`expert_linear`) △ | expert ごとのまとめ読み | 2〜768 トークンの run で、同じ expert を選んだ行が重みの行の読み出しを共有する `expert_linear` の形。各行は自分の和を k の昇順で持つので、出力は 1 行の形と語単位で同じ | — | perf-ledger K-104・expert-linear.ts |

## 生成と文脈

| 英語（コード・docs） | 日本語（対話） | 意味 | やめる言い方 | 正本 |
| --- | --- | --- | --- | --- |
| bidirectional block △ | 双方向ブロック | 1 回の run のうち、sliding 層で互いを前後両方向に見る行の範囲（Gemma 4 12B の画像の soft token）。graph ではなく run が持つ | — | ADR 0144 |
| soft tokens △ | soft token | 画像が占めるプロンプトの行（id 258880）。embedder のベクトルがその埋め込みを上書きする | — | ADR 0144 |
| f16 full-layer KV | f16 KV | 全層の KV を f16 で詰めて持つ格納（`fullStateStorage`）。丸めは追記の 1 か所だけ | — | ADR 0143 |
| capacity | capacity | 1 会話が確保する KV cache の論理位置の数（使える最大の文脈長） | — | ADR 0066 |
| MeanFlow △ | MeanFlow | Irodori の flow のパラメータ化の 1 つ。瞬間の速度ではなく区間の平均速度を学習し、少ない大きなステップで生成する。上流の v4.1 Small MF は v4.1 Small から蒸留した生徒モデルで、DiT が区間長の埋め込み（`delta_embed`）も受け取り、1 ステップ 1 回の条件つき forward を 4 ステップ回す。実行時の CFG は無い | — | ADR 0150 |
| interval embedding △ | 区間の埋め込み | MeanFlow の 1 ステップの区間長 `t − t_next` を t と同じ関数で埋め込んだもの（`dit` の入力 `delta_embed`） | — | ADR 0150 |
| rare-token split △ | 稀なトークンの分割 | Irodori のテキストを、v4 Small のトークナイザが持つ稀な長いトークンを使わずに符号化すること（スコアを -1e9 にした別の Unigram と強制分割）。キャプションには掛けない。トークナイザ資産の `rareTokenSplit` に上流の結果を持つ | — | ADR 0149 |
| bidirectional sliding window △ | 双方向の sliding window | Irodori v4-Large の T5Gemma 2 テキストエンコーダの sliding 層 22 層が使うマスク。各クエリは左 256・右 257 の位置を見るので、T = 257 から切れる（テキストは最大 256 トークンなので切れるのはキャプションだけ）。1 つの `[1,1,512,512]` 定数に畳み込み、各層が切り出す | — | ADR 0151 決定 1 |
| attention band (`attrs.band`) △ | attention の band | states 欄のない attention の任意 attrs。クエリ行 m はキー列 n を `\|m − n\| ≤ band` のときだけ見る（両端を含む・対称）。①QK の中で位置から判定し、範囲外のスコアを −inf にする。有限のスコアでは 0 / −inf の加算マスク `[1,1,M,N]` と同じ意味で、マスク tensor は作らない。states 形式とマスクとの併用は拒否 | — | ADR 0155 |
| device token limit △ | デバイスのトークン上限 | 埋め込みパイプラインがそのデバイスで走らせられる最長の入力。`maxStorageBufferBindingSize` と `maxBufferSize` の小さい方を、グラフの最大の中間値の 1 トークンあたりのバイト数で割った値（EmbeddingGemma 2 は 49,152 B で、WebGPU 既定の 128 MiB では 2,730 トークン、256 MiB のデバイスでは 5,461 トークン）。超える入力は実行前に `ModelInputError` で断る | — | `packages/models/src/embeddinggemma/pipeline.ts` |
| vision tower (EmbeddingGemma 2) △ | ビジョンタワー | EmbeddingGemma 2 のチェックポイントの画像エンコーダと、テキストタワーの幅への射影。配布形の weights の役割 `vision`（グラフ 1 つ・どのプリセットでもチェックポイントの bf16 のまま）。ブロック順のパッチ行から soft token `[1, n, 512]` を出し、それがテキストのグラフの soft 行になる。`embeddinggemma.Pipeline` は `vision: true` で作ったときだけ取得して走らせる | — | `packages/models/src/embeddinggemma/vision.ts` |
| soft rows (EmbeddingGemma 2) △ | soft 行 | テキストのグラフで、トークンの埋め込み（scale 済み）の代わりにタワーの出力を読む行。`soft_mask` が立つ行で `soft_embeds` を使う。テキストだけの入力は 0 と全 false を渡し、テキストの forward とビット一致する | — | `tools/export-recipes/embeddinggemma2/export.py` |
| block order △ | ブロック順 | ビジョンタワーがパッチ行を受け取る順。パッチの格子を 3 × 3 のブロックに分けてブロックを左上から順に、各ブロックの 9 パッチもその中で左上から順に並べる。soft token j がブロック j になり、pooling が reshape と平均で済む | — | `tools/export-recipes/embeddinggemma2/export_vision.py` |
| audio tower (EmbeddingGemma 2) △ | オーディオタワー | EmbeddingGemma 2 のチェックポイントの音声エンコーダ（Gemma 4 E2B / E4B のもの）と、テキストタワーの幅への射影。配布形の weights の役割 `audio`（グラフ 1 つ・どのプリセットでも bf16）。`4n` まで埋めた log-mel フレームとフレームマスクから soft token `[1, n, 512]` を出し、それがテキストのグラフの soft 行になる。`embeddinggemma.Pipeline` は `audio: true` で作ったときだけ取得して走らせる | — | `packages/models/src/embeddinggemma/audio.ts` |
| audio front end (EmbeddingGemma 2) △ | 音声のフロントエンド | 音声から log-mel フレームを作るホスト側の計算。上流の `Gemma4AudioFeatureExtractor` をチェックポイントの設定のまま（先頭に 160 個の 0、320 サンプルのフレームを 160 ずつずらす、周期 Hann 窓、長さ 512 の rfft、振幅、0〜8,000 Hz の HTK mel フィルタ 128 本、`ln(mel + 0.001)`）、全段 f64 で計算し最後に一度だけ f32 に丸める（上流は FFT を f32 で計算する） | — | `packages/models/src/embeddinggemma/audio.ts` |
| frame mask (audio tower) △ | フレームマスク | オーディオタワーのグラフの f32 入力 `frame_mask` `[1, 4n]`。有効フレームで 1、ホストが `4n` まで足した 0 のフレームで 0（上流の `input_features_mask`）。有効フレーム数が 4 で割って 2 余るときだけ出力を変える | — | `tools/export-recipes/embeddinggemma2/export_audio.py` |
| valid frame (audio front end) △ | 有効フレーム | 窓の 321 サンプルがすべて実際の音声である log-mel フレーム。s サンプルの音声は `max(0, ceil(s / 160) − 1)` 個を持ち、有効フレーム L 個の音声の soft token は `ceil(L / 4)` 個 | — | `packages/models/src/embeddinggemma/audio.ts` |
| audio block (embedding input) △ | 音声ブロック | 埋め込みの入力の中で 1 つの音声が占める並び。`<\|audio>`、n 個の soft token（どれも音声のプレースホルダーの id）、`<audio\|>` で、前後のテキストとの間には何も挟まない。n は音声の長さだけから決まり（40 ms に 1 個・30 s で 750）、2 つの印と合わせてトークン上限に数える | — | `packages/models/src/embeddinggemma/input.ts` |
| image block (embedding input) △ | 画像ブロック | 埋め込みの入力の中で 1 枚の画像が占める並び。`<\|image>`、n 個の soft token（どれも画像のプレースホルダーの id）、`<image\|>` で、前後のテキストとの間には何も挟まない。n は画像の大きさだけから決まり（縦横比を保つリサイズの規則・予算 280 で 139〜280）、2 つの印と合わせてトークン上限に数える | — | `packages/models/src/embeddinggemma/input.ts` |
| non-persistent buffer △ | non-persistent buffer | `state_dict` に入らない（チェックポイントに無い）module の buffer。transformers が初期化時に計算する（`embed_scale`・RoPE の `inv_freq` など）。Irodori v4-Large の f16 は T5Gemma 2 の分を f32 のまま保つ | — | ADR 0151 決定 6 |
| chunkLength | chunkLength | prefill 1 回に流す行数 | — | ADR 0066 決定 4 |
| maxChunkLength | maxChunkLength | `chunkLength` の上限（配布形の宣言） | trace 上限 | ADR 0066 |
| chunkBuckets (prefill buckets) | prefill バケット | chunk を走らせる物理行数の宣言集合 | — | limitations |
| KV cache | KV cache | 過去 token の key / value を持つ領域 | — | ADR 0066 |
| fork | 分岐（API 名は fork） | 会話の途中の状態を丸ごと複製し、独立の続きを持たせる操作 | — | ADR 0066 / 0083 追記 2026-10-11 |
| sliding layer / full layer | sliding 層 / full 層 | 直近の `window` 位置だけを見る attention の層 / 全部を見る層 | — | ADR 0066 / 0067 |
| ring | ring | sliding 層の KV を物理行へ巡回配置する環状バッファ | — | ADR 0067 |
| slack | slack | ring の行数が窓より多い余り | — | ADR 0096 |
| MTP (Multi-Token Prediction) | MTP | drafter が複数 token をまとめて提案する仕組み | — | ADR 0096 |
| speculative decoding | 投機デコード | drafter の k token を本体が 1 run で検証して一致した分を確定する実行形 | speculative（「投機デコード」と混ぜない） | ADR 0096 |
| fusion | 融合 | 隣接する複数 op を 1 回の GPU 起動へまとめる変換 | — | ADR 0040 |
| linear prologue △ | linear のプロローグ融合 | a8 の linear が入力を作る elementwise op を自分の量子化（手順 ①）に取り込み、その op の出力を格納しない融合 | — | ADR 0040 追記 2026-10-25 |
| token-major / head-major △ | トークン順 / ヘッド順（の配置） | attention の被演算子の 2 つの並び。トークン順 `[B, S, H, D]`（射影の出力をそのまま reshape した形）とヘッド順 `[B, H, S, D]`（融合 attention op の宣言形） | — | ADR 0040 追記 2026-10-25 |
| attention permute absorption △ | attention の permute 吸収 | `attentionCompute: "a8"` のとき、融合 attention が直前の q / k / v の `[0, 2, 1, 3]` permute を取り込み、トークン順のまま読む融合（直後の出力の permute はノードのまま。経路は見ずにこのオプションだけで決め、`attentionPermute` で数える） | — | ADR 0040 追記 2026-10-25 |
| key valid length / padded key axis (online attention) △ | キーの有効長 / 詰めたキー軸 | online の kernel が 4 の倍数でないキー長 N を回す形。int8 の Vᵀ の行を `ceil(N/4)` 語まで 0 で詰め、N 以降のキーは −3.0e38 で消すので詰め物は出力に入らない（③PV の i8a8 は今も N % 4 == 0 が要る） | — | ADR 0132 追記 2026-10-27 |
| tiled key axis (online attention) △ | タイル順のキー軸 | online の kernel の int8 の Vᵀ を、kernel のキー tile の並び（64 キーずつ、4 列を交互に詰める）で書く形。kernel の Vᵀ の読み込みが 1 回の vec4 で済む。他の形とビット一致（検査で確認）。デバイスの geometry profile が `attentionOnline` を持つときだけ経路が選ぶ（組み込みの表は持たない） | — | ADR 0132 追記 2026-11-12・perf-ledger K-106 |
| online-route device facts (`attentionDeviceFacts`) △ | online の経路の device の事実 | Session が online の kernel を選ぶかとその形を決める device の事実。見積もりが Session と同じ経路を数えるために公開した | — | ADR 0132 追記 2026-10-28 |
| online attention (`attentionScoreStorage: "none"`) △ | online attention | S を保存せず、softmax と PV を 1 つのカーネルで進める int8 の attention。近似クラスの唯一の例 | — | ADR 0132 |
| three-dispatch route (fused attention) △ | 3 dispatch の経路 | スコアを格納する融合 attention の形。①QK がスコア S を書き、② が行の統計（softmax）を取り、③PV が P × V を計算する — attention 1 つに kernel 3 本。online の kernel は同じ attention を 1 dispatch で回し、online が動かないところでは Session がこの経路に落ちる | — | ADR 0132・ADR 0138 Context |
| P̃ / Vᵀ (int8 attention operands) △ | P̃ / Vᵀ | P̃ = softmax の重みを 1/127 の格子で int8 にしたもの。Vᵀ = V の転置（キーの方向 N が行の中に並ぶ）。どちらも N の方向に 4 キーずつ u32 の 1 語に詰めるので、③PV の i8a8 は N % 4 == 0 が要り、online の kernel はキー軸を詰める（キーの有効長） | — | ADR 0132・ADR 0138 Context |
| rmsNormRope（rms_norm → pair RoPE fusion）△ | rms_norm と RoPE の融合 | Wan DiT の self-attention の q / k の前処理（トークン行の `rms_norm` → reshape 2 本 → ペア形の RoPE）を、正規化した行を格納しない f32 カーネル 1 本へ畳む融合（素の経路が 256 幅の workgroup の `rms_norm` を使うときだけ。`rmsNormRope` で数える） | — | ADR 0040 追記 2026-10-25 |
| external fusion rule △ | 外から渡す融合ルール | runtime の外（models やアプリ）で `defineRule` を使って書き、`SessionOptions.fusionRules` で Session に渡す融合ルール。名前は `<名前空間>/<ルール名>` | カスタムカーネル（op を足す意味では使わない） | ADR 0148 |
| staged loop（rounding barrier）△ | 丸めバリアつきのループ | 融合前に格納されていた値のビット列を workgroup メモリに書き、barrier の後で読み直すループ。積と和が fma にまとまるのを防ぐ | — | `stagedLoopWgsl`・kernel-rules |
| deferred node △ | 後ろへ回すノード | 融合の窓の中で畳まないノードのうち、融合ステップの**後ろ**へ置いて走査し直すもの（窓内 passthrough は前に置き、走査し直さない）。q と k の鎖が入り組むときに使う | — | ADR 0040 追記 2026-10-25 |
| split-tree axis reduce △ | 部分木分割の軸 reduce | 末尾以外の軸の reduce で 1 出力を 16 スレッドが分け持ち、同じ加算木の揃った部分木を各自が畳んでから根を順に合わせる形（加算の順序が同じなのでビット同一・分割数はパイプラインキーに入る） | — | ADR 0035 追記 2026-10-26 |
| geometry profile | 幾何プロファイル（会話では「プロファイル」でもよい） | adapter ごとに選ぶ静的な表。GEMM の幾何（op × 行数バケット）と linear の GEMV の選択（`linearGemv`: 逐次 GEMV の変種と形状ごとの例外・行ブロックのスレッド数の目標・並列 GEMV の行）を持つ。どの表にも合わない adapter は既定プロファイル | — | ADR 0115・spec/geometry-profiles.md |
| grid-fill rule (`gemmGrid`) △ | グリッド充填の規則 | linear・matmul・bmm の GEMM のタイルを、行数だけでなくディスパッチのグリッドの workgroup 数から選ぶ、プロファイルの任意の欄。大きい順のタイルのラダーを上から見て、グリッドが十分に埋まる最初のタイルを取る。この欄を持つ表では行数バケットの代わりになり、持たない表（既定プロファイルと今の組み込みの表すべて）は従来どおり | — | ADR 0157・spec/geometry-profiles.md |
| grid set (geometry sweep) △ | grid の候補集合（幾何の掃引） | グリッド充填の規則のラダーの 5 タイルだけを、専用の 33 ケース（各モデルの linear・bmm）で交互の往復ラウンドで測る集合。予備計測も既定の測り直しもしない。記録はタイルの幾何の導出には入らない | — | spec/workbench.md |
| grid-fill derivation (`deriveGemmGrid`) △ | グリッド充填の規則の導出 | その機の grid 記録から、表のグリッド充填の規則の 2 つの整数を決めること。固定の候補の組のうち、どのケースでも出力が既定と同じで、今の表のタイルより（2 行の gap と margin を見込んで）遅くなく、全体の重み付きの GEMM 時間が ×1.05 以上速いものから、いちばん速い組を採る。無ければ欄を持たない | — | spec/geometry-profiles.md |
| ladder (grid-fill rule) △ | ラダー | グリッド充填の規則が上から順に見るタイルの並び（大きい順）。今は 128×128・64×64・64×32・32×32・16×16 の 5 つ | — | ADR 0157 |
| measured / predicted / default (geometry profile levels) △ | 実測 / 予測 / 既定（プロファイルの段階） | adapter が走らせる表の 3 段階。実測 = adapter の description で合う、その機の記録から導いた表。予測 = vendor と architecture だけで合う表（同じ architecture のほかの機で測った幾何を走らせる）。既定 = どの表にも合わず既定プロファイル。Chrome はフラグなしでは description を返さないので、ブラウザの利用者は予測か既定になる | — | spec/geometry-profiles.md・ADR 0156 |
| shared table (shared derivation) △ | 共有の表（共有の導出） | 同じ vendor と architecture の 2 台以上の掃引記録から導く予測の表。機ごとに 1 つの adapter として読み、どの機でもその機の既定に対して採用の規則を満たす幾何だけを採る。機をまたいで時間を比べたりまとめたりしない。タイルの幾何だけを持つ（`apple-metal-3-shared`） | — | spec/geometry-profiles.md・ADR 0156 |
| `./tune` (runtime subpath) | tune のサブパス / 掃引の面 | 掃引・生成器・表の直列化と照合を出す `@karume/runtime/tune` | — | ADR 0117 決定 1 / 2 |
| kernel fingerprint (`provenance.families[family].kernels`) | カーネルの指紋 | 保存した表がどのカーネルで測った物かを見分けるハッシュ（op ファミリーごとに 1 つ） | — | ADR 0117 決定 4・追記 2026-11-12 |
| case-set version (`provenance.families[family].caseSet`) | ケース集合の版 | 掃引ケース（gemm は行数バケットの境界も）から op ファミリーごとに導くハッシュ | — | ADR 0117 決定 4 / 8・追記 2026-11-12 |
| op family (geometry sweep) △ | op ファミリー（掃引の） | 幾何プロファイルの根拠と照合のキーを分ける単位（gemm / attention / conv2d / i8a8-linear / i8a8-attention / i8a8-conv3d）。モデルの「ファミリー」とは別の語 | — | ADR 0117 追記 2026-11-12 |
| GEMV sweep (`runGemvSweep`) △ | GEMV の掃引 | linear の GEMV の選択（逐次 GEMV の変種・行ブロック・並列 GEMV の行）を専用の GPU で測る掃引。workbench の `gemv-sweep` エントリ | — | spec/geometry-profiles.md・spec/workbench.md |
| baseline (GEMV sweep) △ | ベースライン（掃引の） | `exact` の Session が既定プロファイルでその形状・行数に走らせるもの。候補はこれと比べる | 基準カーネル（op ごとに凍結したカーネルとは別） | spec/geometry-profiles.md |
| warm start (sweeps) △ | ウォームアップ（掃引の） | ケースや行数の計測を始める前に、既定の幾何やベースラインを走らせて GPU を温めること | — | spec/workbench.md |
| quick look (sweeps) △ | 予備計測 | ウォームアップの後にグループの全カーネルを短く 1 回測り、参照（既定の幾何・GEMV のベースラインと既定の選択）と、クラスの目安から既定 ×1.25 以内のカーネルだけを本計測に回す工程 | — | spec/workbench.md |
| screened (sweep row) △ | 予備計測で外れた行 | 予備計測で本計測に進まなかった行。ラウンドの時間も出力のチェックも持たないので、採用の根拠にならない | — | spec/workbench.md |
| skipped (GEMV sweep row) △ | 測らなかった行 | 同じ run の M = 1 の結果から採用できないと決まった reorder の候補を、M = 4 / 8 で測らずに残した行 | — | spec/geometry-profiles.md |
| sentinel (GEMV sweep's `explore` set) △ | 代表ケース | `explore` の掃引が最初に全候補で測る、ケース表全体から選んだ 12 ケース。ほかのケースは M = 1 で、同じ格納型のいちばん近い代表ケースの最速の候補とその格子上の隣だけを測る | — | spec/workbench.md |
| explore set (geometry sweep) △ | 探索用の候補集合（幾何の掃引） | `full` の候補を、導出が読む区分（プロファイルの欄）ごとにまとめて測る集合。区分の前のケースで外れた・失敗した・出力が既定と違った・既定より遅かった候補は、同じ区分の後のケースでは測らない。記録は候補の一部を測った `full` の記録として導出に入る | — | spec/workbench.md |
| skipped (geometry sweep row) △ | 測らなかった行（幾何の掃引） | 探索用の候補集合が、同じ区分の前のケースで外れた候補をそのケースで測らずに残した行。幾何の名前だけを持ち、採用の根拠にならない | — | spec/workbench.md |
| benchmark app △ | ベンチマークのページ | 外部の協力者が自分の GPU で 2 つの掃引の探索用の集合を走らせ、進み具合・残り時間・見つかった改善の候補を見て、結果を 1 つのファイルで送り返すための private のブラウザアプリ（`apps/benchmark`） | — | spec/benchmark.md |
| benchmark file (`karume-benchmark/1`) △ | ベンチマークの結果ファイル | ベンチマークの 1 回の実行が残す JSON。workbench が書くのと同じ記録に、実行の時刻・最後まで走ったか（止まった理由）・URL の試行の指定・ページが隠れていたかを添えたもの。`unpack.ts` が workbench の置き場所に記録を書き戻す | — | spec/benchmark.md |
| optimisable pattern (benchmark) △ | 改善の候補（ベンチマークの） | ベンチマークのページが数える「見つかったもの」。導出と同じ規則・判定・除外で読む: GEMV は M = 1 のグループで表が持てる候補が、同じグループの既定の選択に対して安定な記録 1 本の規則を満たし、チェックが通ったもの（余裕 ×1.065 と ×1.03 で並べて数え、実行の分類を添える）。幾何は区分のどのケースでも既定より ×1.05 以上速く、出力が既定と同じで、そのケースが比の材料から外れていないもの。実行が安定なら GEMV の分は 1 回で表に入れられ、そうでなければ 2 回目の実行が一致してから | — | spec/benchmark.md |
| GEMV derivation (`deriveLinearGemvChoices`) △ | GEMV の選択の導出 | 1 つの adapter の GEMV 掃引の記録から、表の `linearGemv` をグループごとに決めること。安定な記録が測った形状は「安定な記録 1 本の規則」、それ以外は「記録 2 本の規則」で決める（下の行） | — | spec/geometry-profiles.md |
| steady record (GEMV sweep) △ | 安定な記録 | ベースラインのばらつき（`baselineSpread`）を持つグループが 20 以上あり、そのうち ×1.05 を超えるものが 20 % 以下の掃引記録。超えるものが多ければ不安定、20 未満なら分類なし（不安定として読む） | 安定記録・定常記録 | glossary.md |
| gap (GEMV sweep row) △ | ギャップ（ラウンドの） | 行のラウンドの 2 番目に小さい値 ÷ 最小値。最小が偶然の 1 回でないかの目安。採用のバーは 余裕 × 候補のギャップ × 基準のギャップ | 隙間・差分 | glossary.md |
| margin (GEMV derivation) △ | 余裕（採用の） | 安定な記録 1 本の規則で、利得が 2 つのギャップに掛けて越えなければならない倍率。既定 ×1.065、導出の引数。出力を決め直す下限は ×1.03 | マージン・閾値 | glossary.md |
| break-even margin (GEMV derivation) △ | 採用できる最大の余裕 | 読みの 利得 ÷（ギャップ × 基準のギャップ）。その余裕までならその利得は採用のバーを越える。出力が候補ごとに持つので、別の余裕を測り直さずに当てられる | 損益分岐点 | glossary.md |
| rule of one steady record / rule of two records △ | 安定な記録 1 本の規則 / 記録 2 本の規則 | GEMV の導出の 2 つの採用規則。前者は安定な記録の同じグループの基準に対して 余裕 × ギャップ × ギャップ を越え、表の選択はそのバーで負けるまで残す（2026-11-28）。後者は 2 本以上の記録のすべてで、基準の再現された最速時間に対して ×1.10（2026-11-17） | 1 記録規則・2 記録規則 | glossary.md |
| re-timed reference (GEMV sweep) △ | 基準の測り直し | ラウンドの後に、グループの基準（ベースライン・既定の reorder の選択・機種の表の選択）をもう 1 回だけ測ること（`retimedPerDispatch`）。ラウンドの最小からバーを越えてずれたグループは、その読みの根拠にならない | 再計測・リタイム | glossary.md |
| sweep session (GEMV sweep record) △ | 掃引のセッション | ページの読み込み・プロセスの起動ごとに 1 つ作る乱数の id とその起点。記録に id と起点からの時間を書くので、同じセッションの 2 本と別のセッションの 2 本を見分けられる | — | glossary.md |
| steadiness bound (GEMV sweep) △ | ばらつきの上限 | ベースラインの最大のラウンド ÷ 最小のラウンド（`baselineSpread`）がこれ（1.25）を超えた M = 1 のグループは、掃引が M = 4 / 8 で測らない候補を決める根拠にしない。導出はこの値を読まない | — | glossary.md |
| reference (GEMV derivation) △ | 基準（のカーネル） | 候補の利得を読む相手。今の既定プロファイルがその形状・行数で走らせるカーネル（出力の語が同じ種類の候補は `exact` の選択、加算順が違う種類の候補は `reorder` の選択）。記録がどの既定の下で作られたかは問わず、その記録が計時していれば使う | 参照（sha256 の参照値と混ぜない） | spec/geometry-profiles.md |
| repeated reference time (GEMV derivation) △ | 再現された最速の時間 | 基準のカーネルの、与えた記録全体での最速の時間。別の記録が ×1.10 以内の時間を持つときだけ使う。無ければその形状・行数は根拠にならない | — | spec/geometry-profiles.md |
| group (GEMV evidence) △ | 計測のグループ | 1 つの記録の、1 ケース × 1 行数の計測（要約と行） | — | spec/geometry-profiles.md |
| current (row, case, group) △ | いまの runtime に合う（行・ケース・グループ） | 行はカーネルの指紋が、ケースはケースの指紋が手元の runtime のものと一致する状態。グループはケースが合えば合う（記録が覚えている既定の選択は見ない） | — | spec/geometry-profiles.md |
| GEMV measurement plan (`--gemv-plan`) △ | GEMV の計測の不足分（`--gemv-plan`） | 手元の記録で導出を完全にするために足りない計測を、workbench のバッチとして書き出したもの | 計画（作業の計画とは別の語） | spec/geometry-profiles.md |
| identical class / reorder class (GEMV sweep) △ | ビット同一の候補 / reorder の候補 | 掃引の候補を加算順で 2 つに分けたもの。前者はベースラインと語単位で同じ、後者は linear の帯の中で加算順が違う | — | spec/geometry-profiles.md |
| rounding-error bound (E) | 丸め誤差の上界 | 100 µs 丸めが既定比に与える相対誤差の上界 | — | ADR 0117 決定 3 |
| rounding-error bound (E of the measurement check) | 丸め誤差の上界 / 計測のチェック | E ≤ 1% の観測だけを比の材料にする計測の検査 | 計測の門 | ADR 0117 決定 3 |
| matching (`geometryProfileMismatch`) | 照合（表の） | 保存した表を今の adapter と runtime に当ててよいかを見る純関数 | — | ADR 0117 決定 5 |
| row-count bucket (gemmRows bucket) | 行数バケット（「バケット」でもよい） | GEMM の行数 M で幾何を切り替える区切り | 段 | ADR 0116 |
| decode run-ahead (`decodeAhead`) △ | 先行投入 | greedy の decode を GPU の batch 1 本に最大 d step まとめ、各 step は前の step が GPU 上で選んだ token をそのまま入力にし、d 個の選択を batch の最後のフェンス 1 回で読み戻す実行形（opt-in・Gemma で PLE を GPU に置くときだけ）。token の列は 1 step ずつの decode と同じ | — | ADR 0142・perf-ledger H-27 |
| chained deferred run (`GenerationRun.chain`) △ | 確定待ち run の連結 | 確定待ちの行が残る context に、その後ろへ続けて置く commit: "deferred" の run。位置は発行時に予約し、未決着のまま並べてよいのは同じ `BatchScope` の中だけ。範囲全体は同じ行数の deferred run 1 本と同じ上限（`slidingSlack`・`chunkLength`）に従い、`commit(rows)` 1 回でまとめて確定する | — | ADR 0142 決定 1 |
| fence floor (Deno) | Deno のフェンス床 | Deno の WebGPU 実装がフェンス 1 本ごとに 10 ms 寝る定数 | — | research 2026-09-19 §3.2 |
| in-flight submit bound | 送り込みの先行の上限 | ホストが GPU の完了より先に積んでよい `queue.submit` の本数の上限 | — | ADR 0123 |
| completion marker (in-flight) | 完了印 | 送り込みの先行の上限が置く `queue.onSubmittedWorkDone()` の 1 本（フェンスではない） | — | ADR 0123 決定 1・5 |
| residency / eviction (anima DiT) | 常駐 / 退避 / 格下げ | DiT の Session を generate を跨いで持つこと / 常駐 DiT を捨てること | — | ADR 0112 |
| headroom probe (trial allocation) | 試し確保 | 今この量が入るかを 1 度だけ確保して試す runtime の関数（`fitsHeadroom`） | 空き容量の取得 | ADR 0070 決定 5 追記 2026-09-27 |
| row-block budget | 行ブロックの予算 | attention のスコアを行ブロックに分けるときの一時 1 本ごとの上限 | — | ADR 0124 |
| non-fatal OOM | 非致命 OOM | `createBuffer` が例外を投げずに無効なバッファを返し、後の errorScope で判明する OOM | — | ADR 0095 追記 2026-10-10 |
| transient region / least-growth placement | 一時バッファの領域 / least-growth 配置 | plan が中間テンソルを offset で詰める GPU バッファ / 広がりが最も小さい領域へ置く配置（同じ大きさの並べ順 2 通りの良い方・2026-10-26 に first-fit から置き換え） | — | ADR 0093 追記 2026-10-26 |
| pre-emptive / reactive eviction | 先回りの退避 / 反応の退避 | 常駐 DiT を試し確保の結果で先に手放す線 / OOM の後に手放す線 | — | ADR 0112 追記 2026-09-27 |
| context K/V projection (`dit_context`, context K/V) | 条件側 K/V 射影（役割名は `dit_context`・観測名は `dit-context`） | irodori の DiT が条件 3 本から作る cross-attention の K / V | — | ADR 0114 |
| input error (`ModelInputError`) | 入力起因エラー | 渡した要求そのものが受理できない失敗（入力を直せば通る） | バリデーションエラー（と混ぜない） | ADR 0107 |
| folded ①′ (head fold) △ | head をまとめた ①′ | states 形の decode の ①QK で、1 workgroup が同じ kv plane を使う F = r 本の query head を受け持ち、K の各要素を 1 回だけ読む形。選んだ組では確かめた全 backend で ①′ とビット一致。計測して速く、かつビット一致を確かめた (r, D, M) の組の full attention でだけ選ぶ（E4B の F = 4 は D3D12 で不一致のため選ばない） | — | ADR 0067 追記 2026-10-27・perf-ledger K-55 / K-95 |
| unrolled KV loop △ | KV ループの展開 | ③′ PV と融合 stats + PV で、各 lane が自分の担当列 8 本分の V を先に読んでから積和する形。式と順序は v1 と同じでビット一致 | — | ADR 0067 追記 2026-10-27・perf-ledger K-91 |
| baseline WGSL (`fixtures/wgsl-baseline/`) △ | 書き換え前の WGSL の控え | ビット一致の書き換えの前の生成 WGSL を残したもの。GPU テストで新旧の kernel を同じ入力で回し、出力を 1 語ずつ比べる | — | `gpu_state_attention_fold_test.ts`・perf-ledger K-91 |
| prefetch form (rms_norm v2) △ | 先読み形（rms_norm v2） | 256 幅の rms_norm と RMS → add 融合で、weight を workgroup ごとに 1 回、行の x（と residual）を縮約の前にレジスタへ読み、出力ループの回数を定数にした形。縮約と値の式は v1 と同じ文字列でビット一致 | — | ADR 0017 追記 2・perf-ledger K-99 |
| chat dialect △ | チャットの書式 | Gemma 4 のモデルが従うチャットテンプレートの種類（`gemma4` / `gemma4-unified`） | — | glossary.md |
| suppressed tokens △ | 抑制トークン | モデルが生成しないトークン id（選択の前に logit を −∞ にする） | — | glossary.md |
| candidate selection △ | GPU 上の候補の絞り込み | top-k から引く decode の 1 ステップで、logits を GPU に置いたまま先頭の候補だけを読み戻し、ホストで合わせて引く形 | — | spec/generation.md |
| leading entries △ | 先頭の要素 | `topk` カーネルの順位（値の降順・同値なら id の小さい方が先）で並べた logits の行の先頭 n 個 | — | spec/generation.md |
| abort lap △ | 中断チェックの区切り | run のループで、各境界が次の境界の `setTimeout(0)` を仕掛けて中断を確かめる仕組み（`createAbortLap`） | — | spec/generation.md |

## 動画生成

| 英語（コード・docs） | 日本語（対話） | 意味 | やめる言い方 | 正本 |
| --- | --- | --- | --- | --- |
| `conv3d` | conv3d | 3D 畳み込みの IR op（implicit GEMM） | — | ADR 0118 決定 1 |
| causal 3D VAE | 因果 VAE | 時間方向は過去のフレームだけを見る 3D 畳み込みの VAE | — | ADR 0118 決定 2 |
| feat_cache (causal cache) | 因果キャッシュ | CausalConv3d が次の chunk へ持ち越す末尾 2 フレーム | — | ADR 0118 決定 2 |
| chunk (VAE) | chunk | 動画 VAE のデコード 1 回分の潜在 1 フレーム | — | ADR 0118 決定 2 |
| chunk graphs (first / next) | chunk グラフ | 最初の chunk 用と以降用の 2 種の VAE グラフ | — | ADR 0118 決定 2 |
| final form (VAE rewrite) | 最終形・最終形の比 | cache の正規化に加えて全ての書き直しを当てた chunk グラフ | — | ADR 0118 検収 |
| unbatched | unbatched（バッチ軸なし） | バッチ軸を持たない形 `[C,T,H,W]` | — | ADR 0118 決定 1 |
| temporal interleave | 時間インターリーブ | `time_conv` の 2 倍チャネル出力をフレーム方向へ交互に並べ直す操作 | — | ADR 0118 決定 2 |
| interleaved form / half-split form (RoPE) | interleave 形 / half-split 形 | RoPE の回転の対の取り方（隣り合う 2 要素 / head の前半と後半） | — | ADR 0118 決定 3 |
| tiled decode (video) | タイル decode | 空間の固定タイル × 時間 chunk の 2 軸に分けてデコードする方式 | — | ADR 0118 決定 2 |
| text embedding asset | テキスト埋め込み資産 | 固定プロンプトごとに事前計算した umT5 の出力 | — | ADR 0118 決定 4 |
| valid length (L_valid) | 有効長 | トークナイザのマスクが 1 の長さ | — | ADR 0118 決定 3 / 4 |
| normalized ratio (r) | 正規化比 | GPU の誤差を CPU f32 参照自身の誤差で割った、実寸の DiT 照合の指標 | — | ADR 0118 追記 |
| `submitGpuTime` (GPU time per submit) | 1 submit の GPU 時間 | 1 submit ごとの GPU 実行の幅の観測（制御には使わない） | — | ADR 0118 決定 6 |
| umT5 (umT5-XXL) | umT5 | Wan のテキストエンコーダ（多言語 T5 の encoder。Wan2.2 は Wan2.1 の重みを使う） | — | ADR 0118 / 0119 |
| `prompt_clean` | プロンプトの前処理 | 上流 Wan のプロンプト前処理 | — | ADR 0119 決定 2 |
| layer-sequential reference | 層逐次の参照 | 重みを層ごとに読んで回す CPU 参照 | — | ADR 0119 決定 8 |
| `BADNESS_RE` (mojibake detection) | mojibake 判定 | ftfy の文字化け判定の正規表現（当たる入力は拒む） | — | ADR 0119 決定 2 |
| unquantized reference | 量子化なしの参照 | pin した checkpoint の F32 の重みをそのまま使う CPU 参照 | — | ADR 0119 追記 2026-10-03 |
| text encoder path (gpu / precomputed) | テキストエンコーダの経路 | umT5 を GPU で回すか、事前計算の埋め込み資産を使うかの選択 | — | ADR 0119 追記 |
| revision source (cross-repository reference) | revision の出どころ | レシピが宣言した越境参照の commit をビルドがどこから取るか（`--resolve-refs hf` / `--ref-revision` / `--allow-placeholder-ref` のどれか 1 つ） | — | ADR 0038 §7 追記 2026-10-28 |
| placeholder SHA (cross-repository reference) | 仮の SHA | 参照先のリポが未公開の間に越境参照へ入れる 40 桁の 0 | — | ADR 0119 追記 |
| `karume-umt5-xxl` / `umt5-encoder/1` | umT5 リポ | umT5-XXL encoder とトークナイザ資産の配布リポと pipeline 名 | — | ADR 0119 追記・ADR 0122 |
| `umt5.Encoder` (standalone umT5 encoder) | 単体の umT5 encoder | `@karume/models/umt5` の公開面（テキスト → 最終隠れ状態） | — | ADR 0122 追記 2026-10-15 |
| `karume-umt5-tokenizer/1` (umT5 tokenizer asset) | umT5 のトークナイザ資産 | `karume-umt5-xxl` のトークナイザ資産の形式 | — | ADR 0122 追記 2026-10-15 |
| TI2V (text-image-to-video) | TI2V | 1 つの重みで T2V と I2V の両方を出す動画生成 | — | ADR 0121 |
| T2V / I2V (text-to-video / image-to-video) | T2V / I2V | 文章だけから動画 / 文章 + 先頭の画像 1 枚から動画 | — | ADR 0121 |
| condition frame / condition mask (`condition_mask`) | 条件フレーム / 条件マスク | I2V で画像の潜在に置き換える先頭の潜在フレームと、そのトークンを示す DiT の入力 | — | ADR 0121 決定 3 |
| fit (`"crop"` / `"stretch"`) | fit（crop / stretch） | I2V の条件画像を出力寸法へ合わせる方法 | — | ADR 0121 裁定 3 |
| condition image / condition latent | 条件画像 / 条件の潜在 | I2V の要求の画像と、それを VAE encoder に通して正規化した値 | — | ADR 0121 決定 11 |
| encoder stage (`vae_encoder`) | encoder の処理（`vae_encoder`） | I2V で最初に回る VAE encoder の処理 | encoder の段 | ADR 0121 追記 |
| symbolic-length graphs (the 3 parts of the VAE encoder) | 記号長のグラフ | 寸法を記号のまま持ち、受理寸法ごとに作り分けないグラフ | — | ADR 0121 追記 2026-10-09 |
| release wait (`settleReleasedMemory`) | 解放待ち | 処理を畳んだ直後に空の submit を出して解放を待つこと | — | ADR 0121 追記 |
| two time inputs (`timesteps_proj_condition`) | 時刻入力 2 本 | Wan2.2 の DiT で時刻の MLP を生成側と条件側の 2 回回す形 | — | ADR 0121 決定 3 |
| patchify space (VAE 2.2) | patchify 空間 | RGB 3 ch を空間 2×2 で 12 ch に畳んだ空間 | — | ADR 0121 決定 6 |
| DupUp3D / AvgDown3D | DupUp3D / AvgDown3D | VAE 2.2 の残差の外側のショートカット | — | ADR 0121 決定 6 |
| meta trace (export) | meta trace | 重みを持たない meta の上流で trace する export の形 | — | ADR 0121 決定 7 |
| `karume-wan2.2` / `ti2v-5b` / `wan-ti2v/1` | Wan2.2 の配布リポ | Wan2.2 TI2V-5B の配布リポ・モデル名・pipeline 名 | — | ADR 0121 決定 9 / 10 |
| generation descriptor (Wan) | 世代の記述子 | 世代ごとの、グラフ宣言から導けない値を集めた TS の定数の束 | — | ADR 0121 決定 10 |
| accepted without a development-machine sha row | 開発機の sha 行を持たない受理 | 受理集合に入れるが、開発機で sha 行もチェックも持てない寸法・フレーム数 | — | ADR 0121 決定 8 |
| 10 GB class / 12 GiB class (machine VRAM class) | 10 GB 級 / 12 GiB 級 | 動作を確かめた長さを機の VRAM の容量で分ける呼び名 | — | limitations |
| i8 weight count / linear dispatch count | i8 の重みの本数 / dispatch の本数 | 容器が i8 で持つ linear の重みの本数と、1 パスで走る linear の dispatch の本数 | — | ADR 0121 決定 2 |
| spatial compression (Wan VAE tiles) | 空間の圧縮 | グラフの入出力の空間比 × ホストの unpatchify の倍率 | — | ADR 0121 決定 6 |
| shared modules (Wan) | 共有モジュール | ファミリー本体 `family.ts` が動かす text / DiT / VAE の段の関数 | — | ADR 0121 決定 10 |
| `wan.series_check` (series comparison) | 中間成果物の照合 | recipe の生成物を空のディレクトリへ書き直し、既存の中間成果物と名指した項目だけ突き合わせる CLI | 系列の照合 | ADR 0121 追記 |
| original (google/umt5-xxl) | 本家 | umT5-XXL を公開した Google の HF リポ（karume-umt5-xxl の上流） | — | ADR 0122 決定 1・2 |
| compatible text encoder | 互換の text encoder | 本家と構成が同じで重みだけが違う umT5 | — | ADR 0122 決定 5・7 |
| intake / intake.json | 取り込み | 第三者の safetensors を pin した revision で取り、sha256 を照合して置く工程 | — | ADR 0122 決定 5 |
| original dtype (intake) | 元の dtype | intake.json が名乗る上流の格納（BF16 / F32） | — | ADR 0122 決定 5 |
| local experimental mirror | 実験用ミラー | 配布形と同じ形だが公開しないディレクトリ | — | ADR 0122 決定 5・6 |
| undeclared-licence marker | 未宣言の印 | 上流がライセンスを宣言しない重みの容器に書く `NOASSERTION`（SPDX） | — | ADR 0122 決定 6 |
| pre-publication licence check | 公開前のライセンスチェック | 上げる前に全容器のライセンスの印を読み、未宣言の印を拒む検査 | 公開前の門 | ADR 0122 決定 6 |
| relative-position bucket configuration (umT5) | バケットの構成 | umT5 の相対位置バイアスのバケット数・最大距離と有効長の上限 | — | ADR 0122 決定 5・7 |
| `--swap-text-encoder` (Wan example) | 差し替えのフラグ | umT5 を互換の部品へ差し替えた `examples/wan` の CLI のフラグ（0.15 で削除） | — | ADR 0122 決定 7 |
| `--generation` (Wan example) | 世代のフラグ | 世代を選んだ `examples/wan` の CLI のフラグ（0.15 で削除） | — | ADR 0121 |
| baseline (moving umT5 provenance) | 基準線 | 出所を切り替える前に今の出所のまま作る比較の起点 | — | ADR 0122 決定 9 |
| tied alias | tied な別名 | 同じ重みを 2 つの名前で指す形 | — | ADR 0122 決定 2 |
| RNE (round to nearest even) | RNE | f32 → bf16 の標準の丸め（最近接偶数丸め） | — | ADR 0122 |
| `umt5.SOURCES` (TS — table of the umT5 public distribution repositories) | umT5 の取得元の対応表 | `@karume/models/umt5` が出す公開配布リポの対応表 | — | `packages/models/src/umt5/config.ts` |
| `wan.sources.UMT5_SOURCES` (umT5 upstream table) | umT5 の上流の表 | umT5 の書き手が読む本家の上流の表（recipe 側） | — | `tools/export-recipes/wan/sources.py` |
| two axes (`--upstream` / `--model`) | 軸の 2 本 | umT5 の台本の 2 つの選択（重みの出所 / Wan の text 側の snapshot） | — | ADR 0122 決定 3 |
| `axes` in the golden metadata | golden の axes | golden の各ケースのメタに残す、2 本の軸の上流と pin の記録 | — | ADR 0122 決定 3 |
| `export_dit --check` | `export_dit --check` | Wan2.1 の DiT の中間成果物を一時ディレクトリへ書き直し、sha256 で突き合わせるだけの口（Wan2.1 とともに削除） | — | ADR 0121 追記 |
| `ti2v_export_dit eager-full` | eager-full | Wan2.2 5B の上流を f32 の全量で読み、パッチ後のグラフの eager と比べる口 | — | ADR 0121 決定 4 |
| `dit_condition_mask` (host function for the condition mask) | 条件マスクのホスト関数 | 潜在の形と patch から条件マスクを作るホストの関数 | — | ADR 0121 決定 3 |
| f32 address dependence (MKL) | f32 の番地依存 | 重みの番地の 64 バイト境界からのずれで f32 の最終ビットが変わる現象 | — | ADR 0121 追記 |
| unpatchify (VAE exit) | unpatchify | patchify 空間を RGB へ戻すホストの並べ替え | — | ADR 0121 決定 6 |
| DiT input form (`ditInputForm`) | DiT の入力の形 | 世代の記述子の欄（`t2v` = 5 入力 / `ti2v` = 7 入力） | — | ADR 0121 決定 3 |
| generation bundle (`WanFamilySpec`) | 世代の束 | class ごとに違う値をまとめた値 | — | `packages/models/src/wan/family.ts` |
| generation script (the first Wan2.2 video) | 生成スクリプト | 製品の class ができる前に Wan2.2 の動画を出した git 追跡外の台本（以後は使わない） | — | ADR 0121 追記 |
| frozen copy (GPU check) | 凍結コピー | 対象コミットを `git archive` で取り出し、資産へリンクを張ったディレクトリ | — | ADR 0121 追記 |
| relay step (test VRAM) | 中継の step | `t.step` へ中継の関数だけを渡し、GPU を掴む本体を step の終了時に手放す形 | — | ADR 0121 追記 |
| generation table (Wan distribution recipe) | 世代の表 | 世代の配布の事実を集めた frozen dataclass | — | `tools/export-recipes/wan/distribution.py` |
| seams (of the DiT pass) | 切れ目 | Wan の DiT の 1 step の中で GPU が DiT の計算をしていない部分 | — | research 2026-10-15・perf-ledger H-37 |

## 画像生成（MOSS-Image）

| 英語（コード・docs） | 日本語（対話） | 意味 | やめる言い方 | 正本 |
| --- | --- | --- | --- | --- |
| MOSS-Image (family `moss`) △ | MOSS-Image | OpenMOSS の 5B の text-to-image DiT（テキストエンコーダは Qwen3.5-9B・VAE は FLUX.2）。Karume には DiT と VAE があり、2026-10-31 からテキストエンコーダ（ADR 0137）もプロンプトの形で繋がった。2026-11-01 から `@karume/models/moss` とローカルの配布形 `karume-moss-image`（HF には未公開） | — | ADR 0138 |
| joint sequence (S = N + T) △ | 結合系列 | 画像トークン N 個とテキストトークン T 個をつないだ DiT の系列（全体で self-attention） | — | ADR 0138 決定 2 |
| text refiner (`dit_text`) △ | テキストリファイナー | テキストトークンだけに掛かる Linear + 2 block（modulation なし）。1 生成で分岐ごとに 1 回だけ回す別グラフで、どのプリセットでも f32 の計算 | — | ADR 0138 決定 3 |
| text context (`text_context`) △ | テキスト文脈 | `dit` の入力 `[1,S,3072]`。テキストの行にリファイナーの出力、画像の行に 0 を置く | — | ADR 0138 決定 2・3 |
| shared modulation △ | 共有の modulation | 時刻の埋め込みから 1 本の Linear で作り、42 block 全部が使う 6 本のベクトル | — | ADR 0138 Context |
| situ △ | situ | FFN の活性化 `(4·tanh(g/4)·sigmoid(g)) · (25·tanh(h/25))`。既存の op で書く | — | ADR 0138 決定 6・perf-ledger F-10 |
| skip 22 (`dit_skip22`) △ | skip 22（block 22 を飛ばす負側の分岐） | 上流の既定の negative の forward（block 22 を飛ばす）。Karume では `dit` の重みを全部借りる別グラフ | — | ADR 0138 決定 4 |
| DiT pair (lender / borrower) △ | DiT の組（貸し手 / 借り手） | MOSS-Image の DiT の段で同時に開く 2 つの Session。貸し手 `dit`（positive の分岐）が重みを持ち、借り手 `dit_skip22`（negative の分岐）は initializer を全て shared で宣言して重みのバイトを持たない。組の必要量は重みを 1 回だけ数える | — | ADR 0138 決定 4・5 |
| training grid (`training_grid`) △ | 学習グリッド | scheduler の 1,000 点の σ と timestep と時刻の sinusoid の表。要求の σ は必ずどれかの点に寄るので、ホストは計算せず表を引く | — | ADR 0138 決定 9・11 |
| precomputed text embeddings (MOSS-Image) △ | 事前計算の埋め込み | 上流の `encode_prompt` の出力 `[T, 4096]`（f32）を固定プロンプトについて CPU で書いたもの。リクエストの埋め込みの形（上流との一致の検証と、上流の埋め込みとの A/B の入力） | — | ADR 0138 決定 9・12 |
| prompt form / embeddings form (MOSS-Image request) △ | プロンプトの形 / 埋め込みの形 | 生成リクエストのテキストの 2 つの形。プロンプトの文字列（`prompt` / `negativePrompt` — 受理の検査でチャットテンプレートとトークナイザ、GPU でテキストエンコーダの段）か、事前計算のエンコーダ出力（`positive` / `negative`）。両方の分岐で同じ形。どちらにも negative の既定は無い（上流の既定は `""`） | — | ADR 0138 決定 9・追記 2026-10-31 |
| text-encoder stage (MOSS-Image) △ | テキストエンコーダの段 | プロンプトの形の生成の最初の段（`encodeMossPrompts`）。自分の空き容量の検査 → Qwen3.5 のテキストタワーを開く → positive、negative の順に符号化 → どの経路でも破棄して解放を待ってから `dit_text` を開く | — | ADR 0138 追記 2026-10-31・ADR 0137 決定 4 |
| latent BatchNorm restoration (`latent_batch_norm`) △ | BatchNorm の復元 | VAE の前に BatchNorm の running 統計で `z · std + mean` に戻す手順（とその資産）。その後の unpatchify（128 → 32 チャネル・2 倍）は別のホスト側の手順 | — | ADR 0138 決定 8 |
| untiled decoder (MOSS-Image VAE) △ | タイルなしの decoder | FLUX.2 の decoder を画像全体で回す形。記号長の 3 グラフに割り、resident tensor で受け渡す | — | ADR 0138 決定 8 |
| area cap (MOSS-Image) △ | 受理の面積の上限 | タイルなしの decoder の最大の中間テンソルが binding 1 本に収まる面積（2 GiB で 2,796,160 画素）。device ごとの値 | — | ADR 0138 決定 8・limitations |
| reference preset / practical preset (MOSS-Image) △ | 参照側のプリセット / 実用プリセット | `f32+dit8`（i8 の DiT の重み × f32 の計算）は `f32+dit8-a8-attn8-online`（同じ重みで `dit` / `dit_skip22` に a8 の linear と online の attention）の参照側のプリセット。既定は実用プリセット（manifest の `defaultQuant`・コードには既定なし） | — | ADR 0138 決定 13 |

## 画像の後処理

| 英語（コード・docs） | 日本語（対話） | 意味 | やめる言い方 | 正本 |
| --- | --- | --- | --- | --- |
| post-processing method (`float-bilinear` / `u8-pil-bicubic`) | 後処理の手順 | BiRefNet の logit を入力画像の寸法の 8bit α にする手順の名前 | — | ADR 0125 決定 3 |
| shared Pillow core | Pillow の共通の核 | Pillow の 8bit の分離型リサンプルの逐語の写しを 1 本に寄せたもの | — | ADR 0125 決定 7 |
| golden ε (post-processing) | golden の ε | `float-bilinear` が golden と 8bit の値で 1 ずれてよい幅 | — | ADR 0125 決定 6 |
| blind pair (three-way) | 盲検の対 | 同じ画像の 2 手順の α を、どちらがどの手順かを伏せて並べた組 | — | ADR 0125 決定 8 |
| edge band | 輪郭の帯 | どちらかの手順で α が 0 と 255 の間になる画素を 2 画素膨張した範囲 | — | ADR 0125 決定 9 |
| K columns / overall columns | K 列・総合列 | A/B の数値の列（記録だけで判定には使わない） | — | ADR 0125 決定 9 |
| pseudo ground truth (A/B) | 擬似正解 | 総合列の基準（2048² のモデルの σ） | — | ADR 0125 決定 9 |
| Gradient error | Gradient error | α の勾配の大きさの、擬似正解との差の二乗和 | — | ADR 0125 決定 9 |

## パッケージの公開面

| 英語（コード・docs） | 日本語（対話） | 意味 | やめる言い方 | 正本 |
| --- | --- | --- | --- | --- |
| bare name | 接頭辞なしの名前 | ファミリー名の接頭辞を外した公開名（`Pipeline` / `SOURCES` / `toUtterance`）。`@karume/models` の各サブパスはこれだけを出す（0.15.0 から） | — | ADR 0136 決定 1 / 2 |
| family namespace | ファミリーの名前空間 | barrel がファミリーを 1 つずつ出す `export * as <名前空間>`（サブパスのキーの camelCase）。中身はサブパスのモジュールそのもの | — | ADR 0136 決定 3 / 6 |
| shared surface (models barrel) | 共通の公開面 | どのファミリーにも属さないので barrel が平らに出す 12 個（`fromPretrained` のオプション型・`ModelInputError`・`KARUME_SOURCES`・PNG / WAV / 画像の補助） | — | ADR 0136 決定 3 |

## 進め方

| 英語（コード・docs） | 日本語（対話） | 意味 | やめる言い方 | 備考 |
| --- | --- | --- | --- | --- |
| plan ◆ | 計画 | 目標と検証可能なゴールを持つ作業全体 | — | 計画 → フェーズ → ステップ |
| phase ◆ | フェーズ | 計画の中の、区切りのある段階 | 波・イテレーション | 同上 |
| step ◆ | ステップ | フェーズの中の順番のある工程 | 段・ステージ | 同上 |
| backlog | バックログ | 作業項目と順序の正本 | — | docs/backlog.md |
| perf ledger | 性能台帳 | 性能候補の起票・採否・打ち切りの基準 | — | docs/perf-ledger.md |
| kill criterion ◆ | 打ち切りの基準 | 候補を打ち切る条件 | kill 基準 | perf-ledger |
| spike ◆ | 試作 | 事実を集めるための使い捨ての実装 | スパイク | — |
