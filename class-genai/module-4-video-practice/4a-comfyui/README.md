# 4a. OSS 動画生成 in ComfyUI (3h)

## 学習目標

- WAN 2.2 で I2V / T2V クリップを ComfyUI から実行できる
- LTX-2 でプロトタイプを高速に作れる
- Motion LoRA を 1 つ適用して動きをコントロールできる

---

## 事前準備: モデルの配置

ComfyUI のモデルフォルダ構成:

```
ComfyUI/
└── models/
    ├── checkpoints/     ← Flux など静止画モデル
    ├── vae/             ← VAE 単体
    ├── clip/            ← テキストエンコーダー
    ├── unet/            ← WAN / LTX の本体
    ├── loras/           ← Motion LoRA を入れる
    └── controlnet/      ← ControlNet モデル
```

---

## 4a-1. WAN 2.2 ワークフロー (90min)

### モデルのダウンロードと配置

**T2V モデル**:
```bash
# HuggingFace CLI でダウンロード
pip install huggingface_hub

python3 - << 'EOF'
from huggingface_hub import hf_hub_download

# WAN 2.2 T2V (14B fp8 量子化版 / VRAM 16GB向け)
hf_hub_download(
    repo_id="Wan-AI/Wan2.2-T2V-14B",
    filename="wan2.2-t2v-14b-fp8.safetensors",
    local_dir="ComfyUI/models/unet/"
)
EOF
```

**I2V モデル**:
```bash
# WAN 2.2 I2V (14B fp8 量子化版)
# HuggingFace の Wan-AI/Wan2.2-I2V-14B から同様にダウンロード
```

**テキストエンコーダー** (T5 / CLIP):
```
ComfyUI Manager → Install Models → "WAN 2.2 Text Encoders" で一括インストール
```

### T2V ワークフロー — `workflows/wan22_t2v.json`

**ノード構成**:
```
[WAN Text Encoder] ─→ [WAN Model Loader] ─→ [WAN Sampler]
[Empty Latent]  ──────────────────────────────────↑
                                                   ↓
                                          [VAE Decode]
                                                   ↓
                                          [Save Video]
```

**設定の勘所**:

| パラメータ | 推奨値 | 説明 |
|---------|-------|------|
| Steps | 25〜35 | 少なすぎるとノイジー、多すぎると変わらない |
| CFG Scale | 5.0〜7.0 | 高いほどプロンプトに忠実、低いほど自由 |
| Width × Height | 832×480 (16:9) | 他の解像度はアーティファクトが出やすい |
| Frames | 81 (~5秒 at 16fps) | VRAM を考慮。少なくすると速い |
| Sampler | euler ancestral | WAN 2.2 でよく使われる |
| Scheduler | beta | WAN 公式推奨 |

**プロンプトのコツ (WAN 2.2)**:
```
良い例:
"A Japanese woman in a kimono walking through a bamboo forest, 
 dappled sunlight, gentle breeze, slow motion, cinematic, 4K"

含めると良い要素:
- 主体 (誰が/何が)
- 動作 (何をしている)
- 環境 (どこで / どんな光)
- スタイル (映像的な形容詞)
- カメラ動作 (pan, zoom, tracking shot など)

避けるべき:
- 複数の主体を一度に詰め込みすぎる
- 矛盾する描写 ("bright night sky" など)
```

### I2V ワークフロー — `workflows/wan22_i2v.json`

I2V では最初のフレームとなる静止画を入力します。

**ノード構成**:
```
[Load Image (入力画像)] ──┐
[WAN Text Encoder] ────────┤→ [WAN I2V Sampler] → [VAE Decode] → [Save Video]
[WAN I2V Model Loader] ──┘
```

**ベスト画像の条件**:
- 解像度: 832×480 か 1280×720 (生成サイズと合わせる)
- 人物: 全身または上半身が収まっている
- 背景: シンプルな方が整合性が取れやすい
- Flux で生成した画像が最も相性が良い

**動きプロンプトの書き方**:
```
悪い例: "make it move"
良い例: "gentle wind blowing through her hair, 
         she slowly turns her head to the right,
         leaves falling in the background"
```

### VRAM が足りない場合

```
対策 1: 量子化版 (fp8 / gguf) を使う
対策 2: フレーム数を 49 に下げる (3秒)
対策 3: 解像度を 624×352 に下げる
対策 4: ComfyUI 設定で --lowvram フラグを追加
対策 5: Google Colab A100 / RunPod A40 を使う (有料)
```

RunPod のセットアップ:
```
1. runpod.io でアカウント作成
2. Templates → "ComfyUI" を選択
3. GPU: RTX 4090 ($0.74/hr) or A40 ($0.79/hr) を選択
4. Deploy → JupyterLab で ComfyUI が起動済みの環境
```

---

## 4a-2. LTX-2 ワークフロー (45min)

### WAN 2.2 との比較

| 項目 | LTX-2 | WAN 2.2 |
|------|-------|---------|
| 生成速度 | 非常に速い (~5秒) | 中程度 (1〜5分) |
| 品質 | 良い | 最高水準 |
| VRAM | 8GB で動作 | 16GB〜 |
| 反復試行 | 向く | 重すぎる |

### ダウンロードと設定

```bash
# LTX-Video 2 (約 10GB)
# HuggingFace: Lightricks/LTX-Video から
# ファイル: ltx-video-2b-v0.9.5.safetensors → models/unet/ に配置
```

**ワークフロー — `workflows/ltx2_basic.json`**:
```
設定例:
  Steps: 30
  CFG: 3.5 (LTX-2 は低め推奨)
  Resolution: 704×480
  Frames: 121 (~5秒)
  Sampler: LTX-specific sampler
```

**使い方の流れ**:
1. LTX-2 でプロンプトを 10〜20 回試行 (各 5〜10 秒)
2. 気に入ったプロンプト・構成を確認
3. 同じプロンプトで WAN 2.2 に切り替えて本番生成

---

## 4a-3. モーション制御 (45min)

### Motion LoRA の入れ方

```
1. CivitAI (civitai.com) で "WAN 2.2 Motion LoRA" を検索
2. .safetensors ファイルをダウンロード
3. ComfyUI/models/loras/ に配置
4. ComfyUI で [Load LoRA] ノードを追加:
   - model: WAN 2.2 モデルに接続
   - lora_name: ダウンロードしたファイルを選択
   - strength_model: 0.8〜1.2 (カメラムーブ系は 1.0 が基準)
```

**よく使う Motion LoRA**:
```
zoom_in.safetensors     → カメラがズームイン
zoom_out.safetensors    → カメラがズームアウト
pan_left.safetensors    → 左パン
pan_right.safetensors   → 右パン
orbit.safetensors       → 被写体を周回
handheld.safetensors    → 手持ちカメラ風の揺れ
```

**複数 LoRA の組み合わせ**:
```
[Load LoRA (zoom_in, 0.6)] → [Load LoRA (handheld, 0.4)] → [KSampler]
※ 合計 strength が 1.0〜1.5 を超えないように
```

### ControlNet for Video (1 例)

**深度 ControlNet でカメラ距離を制御**:

```
準備:
1. 元動画またはフレーム列を用意
2. Depth Anything v2 で深度マップを生成
   (ComfyUI Manager から "Depth Anything V2" ノードをインストール)

ワークフロー:
[Load Video] → [Depth Anything V2] → 深度マップ
                                          ↓
[WAN I2V] ─────────────────── [ControlNet Apply] → [WAN Sampler]
```

### IPAdapter で参照画像

キャラクターの外見を固定するのに有効です。

```
[Load Image (キャラ参照)] → [IPAdapter (WAN用)] → モデルに注入
                                                         ↓
[動き指定プロンプト] ─────────────────────────── [WAN Sampler]
```

**weight 設定**:
```
0.3〜0.5: キャラの雰囲気だけ参照 (自由度高い)
0.6〜0.8: キャラをかなり忠実に再現
0.9〜1.0: ほぼコピー (硬くなりがち)
```

---

## 成果物チェックリスト

- [ ] WAN 2.2 で T2V クリップを 1 本生成 (5 秒以上)
- [ ] WAN 2.2 で I2V クリップを 1 本生成 (自分で用意した静止画を使用)
- [ ] LTX-2 で同じプロンプトを試し、WAN 2.2 との品質差を確認
- [ ] Motion LoRA を 1 つ適用してカメラムーブを付けた

---

## よくあるエラーと対処

| エラー | 原因 | 対処 |
|--------|------|------|
| CUDA out of memory | VRAM 不足 | フレーム数・解像度を下げる / fp8版に変更 |
| Model not found | ファイルパス不一致 | ファイル名とフォルダを再確認 |
| Black frames | VAE 設定ミス | WAN 専用 VAE を使用しているか確認 |
| Frozen at 0% | テキストエンコーダー読み込み失敗 | T5/CLIP の配置先を確認 |
| Flicker severe | CFG が高すぎる | 5.0〜6.0 に下げてみる |
