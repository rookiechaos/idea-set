# Module 3 — 動画生成 理論 (3h)

## 学習目標

- 時間的一貫性の問題とその解決手法を技術的に説明できる
- LTX-2 / WAN 2.2 / Veo 3 / Kling 2 / Minimax の特徴を比較し、用途に応じて選べる
- T2V / I2V / V2V を制作フローのどの段階でどう使うか判断できる
- Motion LoRA / ControlNet / IPAdapter の違いと使い方を理解する

---

## 3-1. 時間的一貫性 (Temporal Coherence) (45min)

### 問題の本質

静止画生成は各ピクセルの値を決めるだけですが、動画は **N フレームの集合が物語として成立** しなければなりません。

**フレーム独立生成の失敗例**:
```
フレーム 1: 赤いシャツの男性
フレーム 2: 青いシャツの男性 ← 服が変わった！
フレーム 3: 顔の輪郭が微妙に違う
```
これを「ちらつき (flickering)」「アイデンティティ崩壊 (ID inconsistency)」と呼びます。

### 解決アプローチ 1: 3D U-Net (AnimateDiff 方式)

通常の 2D 畳み込みを 3D に拡張します。

```
2D Conv: カーネル (3, 3) が空間方向のみ参照
3D Conv: カーネル (3, 3, 3) が 時間 × 空間 を同時に参照

入力テンソル: (Batch, Channel, Time, Height, Width)
```

AnimateDiff はこの方式で Stable Diffusion に「動きモジュール」を追加しました。既存の画像モデルを大きく変えずに動画化できる利点があります。

**欠点**: 時間方向の受容野が限られるため、長期整合性が弱い。20フレーム以上になると後半が崩れやすい。

### 解決アプローチ 2: Temporal Self-Attention

各フレームが **全フレームを参照** できる Attention を追加します。

```
通常の Self-Attention: 同一フレーム内のピクセル間で計算
Temporal Attention:   同一空間位置のフレーム間で計算

Frame 1 の位置 (x, y) が
Frame 2, 3, ... の同じ位置を参照 → 一貫性向上
```

WAN 2.2 や HunyuanVideo がこの方式を採用しています。

### 解決アプローチ 3: Full Attention (DiT ベース / Sora 方式)

動画全体を **時空間パッチ (Spacetime Patches)** に分割し、全パッチ間で Attention を計算します。

```
動画 (T × H × W) → パッチ列 [p1, p2, ..., pN]
全パッチ間で Self-Attention → 完全な時空間一貫性

計算量: O(N²) = 非常に重い
→ Flash Attention / Ring Attention で効率化
```

これが現在の最高品質モデル (Veo 3, Sora 2) が取る方式です。

### なぜ Sora が衝撃だったか

2024年2月の Sora 公開デモが示したのは：
- 1分以上の高品質動画
- カメラが動いても背景が維持される
- 複数のオブジェクトが物理法則に従って動く
- 同じシーンに複数カメラアングルを生成できる

これは「フレームを生成するモデル」ではなく「世界をシミュレートするモデル」という発表でした。

---

## 3-2. オープンソース動画モデル (45min)

### LTX-Video 2 (Lightricks)

**特徴**:
- 業界最速クラスの生成速度 (RTX 4090 で ~5秒/5秒クリップ)
- リアルタイムプレビューに近い体験
- DiT アーキテクチャ
- Transformer ベースで VAE が軽量

**スペック比較**:
```
解像度: 512×512 〜 1216×704
フレーム: 最大 257フレーム (~10秒)
VRAM: 8GB で量子化版が動作
```

**いつ使うか**:
- プロンプトを試行錯誤したい (イテレーション優先)
- コンセプト確認用のラフ動画
- WAN 2.2 でVRAM が足りない場合

**いつ使わないか**:
- 最終品質の納品物 (WAN 2.2 や API の方が上)
- 写実系クリップ (WAN 2.2 が得意)

### WAN 2.2 (Alibaba)

**特徴**:
- 2025年5月時点で OSS 動画生成の最高水準
- T2V / I2V 両対応
- 非常に活発な LoRA エコシステム (CivitAI に多数)
- Motion LoRA / ControlNet 対応

**スペック**:
```
モデルサイズ: 14B パラメータ (フル版)
解像度: 480p 〜 720p (1280×720)
フレーム: 81フレーム (~5秒 at 16fps)
VRAM: フル版 24GB〜 / 量子化版 (fp8) 16GB〜
```

**量子化版の使い方**:
```
通常版: wan2.2-t2v-14b.safetensors (~28GB)
fp8版:  wan2.2-t2v-14b-fp8.safetensors (~14GB)
gguf版: wan2.2-t2v-14b-Q4_K_M.gguf (~8GB) ← VRAM 少ない場合
```

**I2V の強み**: 静止画 1 枚から動きを付ける。フォトリアルな映像制作の主力ワークフロー。

```
入力: 高品質静止画 (Flux 等で生成 or 実写)
  + プロンプト ("wind blowing through hair, slow motion")
出力: 5〜10秒のリアルなクリップ
```

### HunyuanVideo (Tencent) — 補足

- 13B パラメータ、720p 対応
- アーキテクチャ的に WAN 2.2 と並ぶ品質
- VRAM 要求が高い (80GB A100 推奨)
- ローカルでは量子化必須

### Mochi (Genmo) — 補足

- 10B パラメータ
- Apache 2.0 ライセンス (商用自由度高い)
- 動きの滑らかさが特徴

---

## 3-3. クローズドAPI (60min)

### Veo 3 (Google) — 音声付き動画生成の衝撃

**最大の特徴**: テキストから **映像と音声を同時生成** できる世界初のモデル (2025年5月発表)。

```python
# Veo 3 の生成例 (概念コード)
from google import genai

client = genai.Client()

operation = client.models.generate_video(
    model="veo-003",
    prompt="A street musician in Tokyo playing shamisen, 
            evening light, ambient city sounds",
    # ← 音声 (楽器音・環境音) も自動生成される
)
```

**スペック**:
```
解像度: 720p (1280×720)
フレーム: 5〜8秒
音声: 環境音・楽器音・会話を自動生成
API: Google AI Studio (Gemini API 経由)
料金: 秒課金 (最新レートは公式確認)
```

**得意領域**:
- 映像+音声を1リクエストで完結させたい
- Google の世界観 (自然・建築・日常シーン) が得意

**現状の制限**:
- 人物のセリフ生成は制限あり (2025年5月時点)
- T2V のみ (I2V は未提供)

### Kling 2 (快手 / Kuaishou)

**特徴**:
- 写実的な映像表現で定評
- 物理法則の再現性が高い (水・火・布の動き)
- 日本のプロクリエイターの利用例多数
- I2V・T2V・カメラ制御をサポート

```
モード:
  Standard:     低コスト、短時間生成
  Professional: 高品質、時間かかる
  Master:       最高品質

解像度: 720p / 1080p
フレーム: 5秒 / 10秒
```

**カメラ制御** (Camera Control):
```
利用可能な動き:
- パン左/右 (Pan Left/Right)
- チルト上/下 (Tilt Up/Down)
- ズームイン/アウト (Zoom In/Out)
- ロール (Roll)
- 組み合わせ指定可
```

**認証の特殊性**: JWT トークンを自前で生成する必要があります (Module 4b で実装)。

**日本からの利用注意**:
- 支払いは国際カード必須
- 商用利用規約は中国法準拠部分あり → 納品前に確認

### Minimax / Hailuo 02

**特徴**:
- 動画生成 API と音声 API が同じプラットフォーム
- コスパが業界トップクラス
- 日本からの利用も容易 (Stripe 決済対応)
- 中国系モデルだがプロンプトは英語が有効

```
動画: Hailuo 02 (I2V / T2V)
TTS: Minimax Speech-02
SFX: Minimax Audio Effects
価格例: $0.009/秒 (Standard)
```

**プロンプトのコツ (中国系モデル共通)**:
```
英語で書く → 内部で翻訳されるが英語の方が効きやすい
具体的な描写を優先 → "beautiful woman" より "25-year-old Japanese woman, 
                        short black hair, wearing white dress"
スタイル指定 → "cinematic, 8K, photorealistic, shallow depth of field"
```

### 補足: Sora 2 / Runway Gen-4 / Pika

| モデル | 提供会社 | 特徴 |
|--------|---------|------|
| Sora 2 | OpenAI | ChatGPT Plus/Pro サブスク向け。API 未公開 |
| Runway Gen-4 | Runway | 映像業界向け。カメラ制御が優秀 |
| Pika 2.2 | Pika | 物語的な演出が得意、低コスト |

---

## 3-4. T2V / I2V / V2V の使い分け (15min)

### 3つのモード解説

**T2V (Text-to-Video)**:
```
入力: テキストプロンプトのみ
出力: 動画

向き: コンセプト動画・広告・ランダム探索
弱点: キャラクター一貫性の維持が難しい
```

**I2V (Image-to-Video)**:
```
入力: 静止画 + テキストプロンプト (動きの指示)
出力: 動画 (静止画の内容を動かす)

向き: キャラクター固定・写真を動かす・精密なシーン制御
強点: 主力ワークフロー。品質が安定しやすい
```

**V2V (Video-to-Video)**:
```
入力: 既存動画 + スタイル指定
出力: スタイル変換された動画

向き: アニメ調変換・色調変更・スタイライズ
注意: フレーム間整合性が難しい
```

### 制作フローでの選択

```
典型的な高品質ショート動画ワークフロー:

1. GPT-4o で脚本・シーン分割
          ↓
2. Flux (ComfyUI) で各シーンの静止画生成 (I2V用ベース画像)
          ↓
3. WAN 2.2 I2V または Kling I2V で動画化
          ↓
4. 複数クリップを DaVinci / CapCut で編集
```

T2V は「とにかくラフを大量に試したい」フェーズ向け。I2V は「納品品質のクリップを作る」フェーズ向け。

---

## 3-5. モーション制御 (15min)

### Motion LoRA

LoRA (Low-Rank Adaptation) は、少ないパラメータで動きのスタイルを追加学習したものです。

```
通常生成: ランダムな自然な動き
Motion LoRA 適用後:
  - "zoom-in.safetensors" → ズームインしながら生成
  - "pan-left.safetensors" → 左パンのカメラムーブ
  - "shake.safetensors" → 手持ちカメラ風の揺れ
```

ComfyUI での適用:
```
[Load LoRA] ノードを [Load Checkpoint] と [KSampler] の間に挿入
weight: 0.8〜1.2 (強さ調整)
```

### ControlNet for Video

静止画の ControlNet と同じ発想を動画に適用します。

| ControlNet タイプ | 入力 | 制御対象 |
|-----------------|------|---------|
| Depth | 深度マップ動画 | カメラ距離・奥行き構成 |
| Pose (OpenPose) | 骨格動画 | 人物のポーズ・動き |
| Edge (Canny) | エッジ動画 | 輪郭・構造の維持 |

**実用的な使い方**:
1. 元となる動画 (自分で撮影 or フリー素材) を用意
2. MediaPipe / OpenCV で深度マップ or 骨格を抽出
3. ComfyUI ControlNet ノードに入力
4. キャラクターや背景をプロンプトで指定して生成

### IPAdapter for Video

参照画像のスタイル・外見をそのまま動画に反映します。

```
参照画像: お気に入りのキャラクター画像
+ プロンプト: "walking in the rain"
→ そのキャラクターが雨の中を歩く動画
```

キャラクター一貫性を保つ最も強力な手法の一つです。

---

## 確認クイズ

1. Temporal Attention が通常の Self-Attention と何が違うか説明してください
2. あなたがある写真を 5 秒間の動画に変換したい場合、どのモード (T2V/I2V/V2V) を使いますか？
3. WAN 2.2 と LTX-2 のどちらを「プロトタイプ用」に選びますか？理由は？
4. Veo 3 の最大の差別化ポイントは何ですか？
