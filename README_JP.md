# ALICE-Analytics

[English](README.md)

誤差の上限が明示された確率的データ構造とストリーミング統計の crate HyperLogLog
による異なり数推定、相対誤差を保証する DDSketch の分位点、Count-Min による頻度と
heavy hitter、ストリーミングのモーメント / 共分散 / 回帰、ウィンドウ集計、異常検知を
含む コアは `no_std` で、sketch は固定長でスタックに置かれる
`law` feature を有効にすると、点の集合が `alice_zip::law::SignalLaw` からどれだけ
ずれているかの分布も要約できる

時系列データベース、メトリクスのバックエンド、ダッシュボードではない 要約をメモリ上に
持つだけで、保存と転送は呼び出し側に任せる (各 sketch は長さ固定の bytes の形 `encode` / `decode` を持ち、保存して後で合算できる) sketch の答えは近似であり、厳密な分位点や
厳密な異なり数が必要なら生の値を保持する

License: LicenseRef-Proprietary

## 目次

- [インストール](#インストール)
- [使用例](#使用例)
- [Law の残差分布](#law-の残差分布)
- [Feature](#feature)
- [モジュール](#モジュール)
- [誤差の上限](#誤差の上限)
- [決定論](#決定論)
- [最小サポート Rust バージョン](#最小サポート-rust-バージョン)
- [ビルドとテスト](#ビルドとテスト)
- [関連 crate](#関連-crate)
- [ライセンス](#ライセンス)

## インストール

```sh
cargo add alice-analytics
# with the residual summary of alice-zip laws
cargo add alice-analytics --features law
```

## 使用例

```rust
use alice_analytics::sketch::{DDSketch, HyperLogLog};

// quantiles with a relative-error guarantee of 1 %
let mut latency = DDSketch::new(0.01);
for ms in 1..=1000 {
    latency.insert(f64::from(ms));
}
let p99 = latency.quantile(0.99);
assert!((p99 - 990.0).abs() <= 0.01 * 990.0);

// distinct count in 16 KiB of registers
let mut users = HyperLogLog::new();
for id in 0..10_000_u64 {
    users.insert(&id);
}
let n = users.cardinality();
assert!((n - 10_000.0).abs() < 0.05 * 10_000.0);
```

## Law の残差分布

`law::residual_summary(&law, &points)` (feature `law`) は、`points` の
`alice_zip::law::SignalLaw` に対する残差 `y − f(x)` を `DDSketch2048` に流し込み、
`ResidualSummary` を返す

| フィールド | 意味 |
|-----------|------|
| `count` | 要約した点の数 |
| `out_of_range` | `x` が law の成立範囲外 (または非有限) の点の数 law はそこで評価せず、外挿もしない |
| `non_finite` | 範囲内だが `y − f(x)` が NaN / 無限大の点の数 数えるだけで要約には入れない |
| `distribution` | 要約した点が無ければ `None` それ以外は `mean`、`min`、`max`、`max_abs` (厳密値) と `p50`、`p90`、`p99` (sketch による近似) |
| `relative_accuracy` | `α`: 報告される残差 `q` の分位点 `q̂` は `\|q̂ − q\| ≤ α·\|q\|` を満たす |
| `accurate_range` | この上限が成り立つ残差の大きさの範囲 0 は常に厳密 |
| `outside_accuracy` | `accurate_range` の外にある 0 でない残差の数 (0 ならすべての分位点で上限が成り立つ) |

報告する分位点は順位 `⌈q·n⌉` の順序統計量で、sketch の定義と同じ 残差は 2 の冪の
スケールで割ってから挿入する (既定は law 自身の残差 RMS 以下で最大の 2 の冪) ので、
丸めを入れずに `accurate_range` を残差の大きさに合わせられる `law::ResidualSketch`
はストリーミング版で、1 点ずつ `push` し、任意の `q` で `quantile(q)` を読み、`α` と
スケールを選べる

```rust,ignore
use alice_analytics::law::residual_summary;

let s = residual_summary(&law, &new_points);
println!("{} summarised, {} outside the valid range", s.count, s.out_of_range);
if let Some(d) = s.distribution {
    println!("p50 {:+e}  p99 {:+e}  max |r| {:e}", d.p50, d.p99, d.max_abs);
}
```

動くプログラムは `examples/residual_summary.rs` にある
(`cargo run --example residual_summary --features law`)

## Feature

| Feature | 既定 | 説明 |
|---------|------|------|
| `std` | yes | 標準ライブラリの浮動小数点関数、エントロピー由来の seed を使うプライバシー機構のコンストラクタ、JSON / Prometheus 出力 |
| `law` | no | `law` モジュール: `alice_zip::law::SignalLaw` の残差要約 (`std` feature 無しの `alice-zip` と `alloc` を使う) |
| `simd` | no | 効果なし 既存の feature 指定がそのままビルドできるよう残している |

`std` 無しではプライバシー機構は seed を明示して作り、`sqrt` / `ceil` / `floor` /
`round` / `mul_add` は `libm` を使う IEEE 754 はこの 5 つに正確丸めを要求するので、
inherent method と同じ bit を返す 超越関数は `std` の有無に関わらず
`alice-det-math` を経由するので、`no_std` ビルドと `std` ビルドは bit まで一致する
([決定論](#決定論) 参照) CI は `thumbv7em-none-eabihf` 向けに `law` 有り・無しの
両方でライブラリをビルドする

## モジュール

| モジュール | 内容 |
|-----------|------|
| `sketch` | `HyperLogLog10/12/14/16`、`DDSketch128` … `DDSketch2048`、`CountMinSketch1024x5` / `2048x7` / `4096x5`、`HeavyHitters5/10/20`、`FnvHasher`、`Mergeable` |
| `stats` | `StreamingStats` (平均 / 分散 / 歪度 / 尖度)、`CovarianceMatrix`、`quantile_sorted`、`percentile_rank`、`iqr` |
| `window` | `TumblingWindow`、`SlidingWindow`、`HierarchicalRollup` |
| `streaming_ops` | `SimpleMovingAverage`、`ExponentialMovingAverage`、`ChangeRate`、`LinearRegression`、`LinearRegressionFull` |
| `anomaly` | `StreamingMedian`、`MadDetector`、`ZScoreDetector`、`EwmaDetector`、`CompositeDetector` |
| `privacy` | **deprecated、差分プライバシーになっていない** (noise 源が予測できる、時刻で seed する constructor は 0.6.0 で削除、module は deprecated のまま) 代わりは `alice_crypto::dp` |
| `pipeline` | `MetricPipeline`、`MetricRegistry`、`MetricSnapshot`、`RingBuffer` |
| `export` | `MetricSnapshot` の JSON / Prometheus テキスト出力 (`std`) |
| `law` | `residual_summary`、`ResidualSketch`、`ResidualSummary` (feature `law`) |

## 誤差の上限

| 構造 | 上限 | 検査している test |
|------|------|------------------|
| `DDSketch` | `accurate_range()` 内の大きさで `\|q̂ − q\| ≤ α·\|q\|` (負の値を含む) | `tests/analytic_oracle.rs` |
| `HyperLogLog` | 標準誤差 `1.04/√m` (`m` はレジスタ数) | `tests/analytic_oracle.rs` |
| `CountMinSketch` | 推定値 ≥ 真の頻度、過大分 ≤ `ε·N`、`ε = e/w` | `tests/analytic_oracle.rs` |
| `law::ResidualSketch` | 残差に対する `DDSketch` の上限、`mean` / `min` / `max` は厳密 | `tests/law_residual.rs` |

これらの test の期待値は test ファイル内に書いた閉形式または 2-pass の参照計算で、
検査対象の関数の出力ではない

**非有限の sample** (`NaN` / `±inf`) は大きさではない `DDSketch::insert` はこれを
`non_finite()` に数え、`count` / `sum` / `min` / `max` と bin には触れない
したがって quantile の裏にある rank は、実際に bin に入った値の rank である
`law` モジュールが非有限の残差に対して行う分類と同じ **有限**の大きさが
`accurate_range()` の外にある場合は、数えて最も近い端の bin に入れる
rank は保たれるが `α` の上限は成り立たない

## 決定論

同じ入力は、サポートする全ターゲットで **同じ bit** を返す sketch は複数のマシンで
merge され、テレメトリは再生され、監査は生イベントから分位点を再計算する —
2 つのホストで最後の ulp が違えば、推定値が 2 つに割れる

| 層 | 対象 | bit 一致する理由 |
|----|------|-----------------|
| IEEE の基本演算 | `+ − × ÷`、`sqrt`、`mul_add`、`ceil` / `floor` / `round` | IEEE 754 が正確丸めを要求するので全ターゲットが一致する `mul_add` は単一丸めの融合積和で、FMA 命令の無いターゲットでは正確丸めの software `fma` になる |
| 超越関数 | `ln`、`exp`、`powf` | [`alice-det-math`](https://crates.io/crates/alice-det-math) 経由 上の演算だけを固定した評価順で組んだ実装 プラットフォームの `libm` は **使わない** (最後の ulp が macOS / glibc / MSVC / wasm で異なる) |
| 整数冪 | `DDSketch` の bin 配置で使う `γⁿ` | 結合順を固定した繰り返し二乗 `powi` は乗算木の結合順が未規定なので使わない |
| 擬似乱数 | `XorShift64` とそこから seed を取る全機構 | 状態は整数で、seed を与えるコンストラクタは厳密に再生する エントロピー由来のコンストラクタ (`std` のみ) は設計上再現しない |

強制は機械的に 2 層でかける:

* `clippy.toml` が `f32` / `f64` の inherent な超越関数を `disallowed-methods` に
  並べ、CI が `cargo clippy --all-targets --all-features -- -D warnings` を走らせる
  ⇒ `x.ln()` を書き戻すと silent な乖離ではなくコンパイルエラーになる **書いた
  マシン上で捕まえる**のはこの層
* `tests/determinism_golden.rs` が 7 つのシナリオ (浮動小数点演算を持つモジュール
  ごとに 1 つ) の出力を bit 単位で直列化し、SHA-256 を記録済みの定数と突き合わせる
  各シナリオは直列化した byte 数が 0 でないことも assert するので、モジュールを
  実行しなくなったシナリオは空バッファのハッシュで通るのではなく fail する CI は
  macOS `aarch64`、Linux `x86_64`、Linux `aarch64`、Windows `x86_64` で実行する

### 算術に名前を付ける

マシン間の bit 一致は、保存した推定値に必要なものの半分でしかない 残りの半分は
**どの算術で出た数かを言えること** — ある `ln` の実装で計算した分位点と、別の実装で
計算した分位点は、どれだけ近く見えても 2 つの数である

`alice_analytics::ANALYTICS_SEMANTICS_ID` がその名前で、この crate の推定器と、それが呼ぶ `alice-det-math` の関数ごとの識別子を束ねた 32 byte の値です 保存・送信・統合する推定値にはこの値を一緒に記録します この値が一致する時だけ、数値として比べられます `golden_semantics_id` が hex で固定するので、算術の変更が気付かれずに release に届くことはありません

`law` feature では `law::ResidualSummary::law_id` が両方の半分を一度に名指す
要約した法則自身の識別子を `ANALYTICS_SEMANTICS_ID` の下で取った値で、`f(x)` が変わった時も
算術が変わった時も変化する 覆うのは `f(x)` が読むもの (定義域と係数) だけで、
法則の得られ方は覆わない ⇒ 別の測定から fit した同じ `f(x)` は同じ識別子を共有する

<!-- claim-test: golden_sketch -->
<!-- claim-test: golden_stats -->
<!-- claim-test: golden_window -->
<!-- claim-test: golden_anomaly -->
<!-- claim-test: golden_privacy -->
<!-- claim-test: golden_streaming_ops -->
<!-- claim-test: golden_law -->
<!-- claim-test: golden_semantics_id -->
<!-- claim-test: golden_law_id -->

**決定論は正しさではない** golden ハッシュは今日の挙動を — 誤りを含めて — 固定する
だけで、上の誤差の上限は閉形式との突合で別に検査している 2 つは独立で、両方が必要

**保証の外**: 基本演算で IEEE 754 に従わないターゲット (SSE2 無しの x87 向け
32-bit x86)、fast-math 系のフラグを付けたビルド、エントロピー由来のプライバシー
機構のコンストラクタ 本 crate や `alice-det-math` の **バージョンを跨いだ** 一致も
保証しない (保証するのは、あるバージョンにおけるプラットフォーム間の一致)
`ANALYTICS_SEMANTICS_ID` が足すのは「算術が変わらない」という約束ではなく、**変わったことを
言える**ようにすることである

## 最小サポート Rust バージョン

`rust-version = "1.87"` (実測: 1.86 ではライブラリがビルドできない) CI は 1.87 で
既定 feature と全 feature のライブラリを検査する 開発用ツールチェーンは
`rust-toolchain.toml` で固定している

## ビルドとテスト

```sh
cargo test --all-features
cargo test --all-features --test determinism_golden  # プラットフォーム間の bit 一致
cargo test --all-features --test panic_contract      # 退化入力の契約
cargo build --lib --no-default-features --features law --target thumbv7em-none-eabihf
scripts/preflight.sh          # every CI gate that runs locally
scripts/preflight.sh --quick  # static checks, clippy, builds, docs, cargo test --lib
```

## 関連 crate

- [`alice-det-math`](https://crates.io/crates/alice-det-math) — 全ての浮動小数点
  経路が通る、プラットフォーム間で bit 一致する `ln` / `exp` / `powf`
- [`alice-zip`](https://crates.io/crates/alice-zip) — `law::SignalLaw`: 成立範囲、
  残差統計、出典、oracle ケースを伴う fit 済みの law `law` feature はその残差分布を
  要約する

<!-- law-integration:begin law=44a0dfb2cef02008b9a4064f5794150bc2ddb521 -->
## ALICE-Law との統合

ALICE-Law の `scripts/gen-law-readme-block.py` が ALICE-Law `44a0dfb2cef0` とこの repository の `alice-law-conformance.toml` から生成する 手で編集しない

| | |
|---|---|
| release train | alice-analytics 0.7.0 (main b7eaf317295e)、Law への依存: あり |
| 算術 | main branch の alice-det-math 0.6.1、算術の識別子 `6fc214e924c53557f33775df51f1f8dfe2f246d67a9e493d6fb5837d999022f2` この crate の要求は `alice-det-math = "0.6"` |
| end to end 検査 | 対象 (`alice-analytics` 0.7、main branch から)、値の digest `d1a37d5f3bf2590657f8507277f1661ea9f7ea27bb0b492e7952add280f2a414`、aarch64 と x86_64 で同じ |

### 適合 (G1-G14)

| gate | 状態 | 注記 |
|---|---|---|
| G1 no-libm-direct | 適合 | every method the G1 list marks banned is in clippy.toml for f32 and f64, the pending powi is banned, every feature and the no_std target are linted with -D … |
| G2 ieee-max-min | 適合 | the replacement moved no golden: tests/determinism_golden.rs passes unchanged in debug and release with --all-features, so ANALYTICS_SEMANTICS_ID is unchanged; … |
| G3 no-outer-fneg-of-fma | 適合 | the earlier audit (negation only on operands: `src/stats.rs#lower_fence: 1.5f64.mul_add(-iqr_val, q1),`, `src/privacy.rs#ln64(2.0f64.mul_add(-u.abs(), 1.0))`) … |
| G4 debug-release-arch-goldens | 適合 | the outer-negated fma rewrite of G3's mutant reaches these sites only through mul_add, which the release legs compile with the target's codegen; the G3 checker … |
| G5 release-profile-test-leg | 適合 | the release legs build the Law-bearing goldens with opt-level 3; an aarch64 release-only divergence (contraction into fma, reassociation) fails macos-latest. |
| G6 semantics-id | 適合 | the identifier is a constant of this crate version: a dependency bump or a toolchain change that moved any pinned bits fails a golden, and re-recording a … |
| G7 handshake-carries-id | 対象外 | The sketches' decode (2026-11-09) reads this crate's own byte form, not another crate's Law-bearing value; it is G8's reader and is listed as a handshake in … |
| G8 persisted-semantics-id | 適合 | ruling (2026-11-09): the sketches' byte form is a durable format of this crate (a store keeps it and merges parts later), so G8 applies: the format carries the … |
| G9 persisted-meaning-change-is-major | 適合 | [Unreleased] (Breaking): the DDSketch sum became exact (src/exact_sum.rs), which moved the window and law scenario goldens (both read DDSketch::mean), so … |
| G10 no-run-varying-artifacts | 適合 | the clock-seeded constructors of the deprecated privacy module (XorShift64::from_entropy, impl Default for XorShift64, LaplaceNoise::new, Rappor::new, … |
| G11 gate-self-tests | 適合 | pass: (a) and (b) hold for every pass gate and are checked by machine (conformance/g11.toml, scripts/g11_table.sh: 20 rows, 0 findings), and (c) every shared … |
| G12 public-repo-text-rules | 適合 | the CI job fetches ALICE-Law's own scripts/public_text_check.py at the revision named in .github/public-text-pin and refuses it unless its SHA-256 is the one … |
| G13 no-unspecified-order | 適合 | no parallel reduction over floats exists, so the ordered-reduction test with two thread counts has nothing to test; the lint keeps it that way. … |
| G14 float-environment-invariants | 適合 | the static scan covers the files of this repository and the dynamic check covers the builds CI runs on ubuntu and macOS; a flag passed by a build outside this … |
| G15 surface-claims | 未確認 | not adopted yet: this repository's CI does not run ALICE-Law's scripts/surface_claims_check.py, and [package.metadata.alice] surfaces is not declared. … |

### feature と保証の範囲

| feature | 保証 | 注記 |
|---|---|---|
| `law` | 未申告 |  |
| `simd` | 未申告 |  |
| `std` | 未申告 |  |
<!-- law-integration:end -->

## ライセンス

`LicenseRef-Proprietary` 条文は [LICENSE-Proprietary](LICENSE-Proprietary)

Enquiries: https://extoria.co.jp/
