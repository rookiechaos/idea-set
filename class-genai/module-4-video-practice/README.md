# Module 4 — 動画生成 実習 (7h)

OSS (ComfyUI) と API (Python) の両方を実装する実習モジュール。

---

## 構成

| サブモジュール | 内容 | 時間 | フォルダ |
|-------------|------|------|---------|
| 4a | OSS in ComfyUI (WAN 2.2 / LTX-2) | 3h | `4a-comfyui/` |
| 4b | API in Python (Veo 3 / Kling / Minimax) | 4h | `4b-python-api/` |

---

## 共通ゴール

- ComfyUI で **I2V クリップ 1 本** (WAN 2.2 使用、5秒以上)
- Python API で **T2V または I2V クリップ 1 本** (Kling / Minimax / Veo 3 から 1 社選択)
- 非同期ジョブのコードテンプレートを手元に持ち、次の実習でも再利用できる

---

## 受講前の準備

```bash
# フォルダ構成
module-4-video-practice/
├── 4a-comfyui/
│   └── workflows/          ← 配布ワークフロー JSON を置く
├── 4b-python-api/
│   ├── output/             ← 生成動画の保存先
│   ├── utils/
│   │   └── job_poller.py   ← 共通ポーリングユーティリティ
│   ├── veo3_example.py
│   ├── kling_example.py
│   ├── minimax_example.py
│   └── post_process.py
└── README.md
```

```bash
# Python 環境のセットアップ (Module 2 が完了していること)
cd module-4-video-practice/4b-python-api
pip install requests httpx python-dotenv tqdm pillow
```

詳細は各サブモジュールの README を参照してください。

- [4a — OSS in ComfyUI](4a-comfyui/README.md)
- [4b — API in Python](4b-python-api/README.md)
