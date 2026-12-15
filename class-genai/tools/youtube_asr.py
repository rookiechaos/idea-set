"""
YouTube ASR Tool
----------------
Downloads audio from a YouTube URL and transcribes it locally using faster-whisper.
Outputs both a plain-text transcript (.txt) and subtitle file (.srt).

Install dependencies:
    pip install yt-dlp faster-whisper

Usage:
    python youtube_asr.py <youtube_url> [options]

Examples:
    python youtube_asr.py "https://www.youtube.com/watch?v=xxxxx"
    python youtube_asr.py "https://www.youtube.com/watch?v=xxxxx" --model medium --language ja
    python youtube_asr.py "https://www.youtube.com/watch?v=xxxxx" --output-dir ./transcripts
"""

import argparse
import os
import re
import subprocess
import sys
import textwrap
from datetime import timedelta
from pathlib import Path


# ── helpers ──────────────────────────────────────────────────────────────────

def check_dependencies():
    missing = []
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        missing.append("yt-dlp")
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        missing.append("faster-whisper")
    if missing:
        print(f"[ERROR] 以下のパッケージが未インストールです:\n  pip install {' '.join(missing)}")
        sys.exit(1)


def sanitize_filename(name: str) -> str:
    """タイトルからファイル名に使えない文字を除去"""
    return re.sub(r'[\\/:*?"<>|]', "_", name).strip()[:80]


def format_timestamp(seconds: float) -> str:
    """秒数を SRT 形式のタイムスタンプに変換 (HH:MM:SS,mmm)"""
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = round((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


# ── step 1: download audio ────────────────────────────────────────────────────

def download_audio(url: str, output_dir: Path) -> tuple[Path, str]:
    """
    yt-dlp で YouTube から音声をダウンロードする。
    Returns: (audio_file_path, video_title)
    """
    import yt_dlp

    print(f"\n[1/3] 音声をダウンロード中: {url}")

    info_opts = {"quiet": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(info_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        title = info.get("title", "untitled")
        duration = info.get("duration", 0)

    safe_title = sanitize_filename(title)
    print(f"  タイトル: {title}")
    print(f"  長さ: {duration // 60}分{duration % 60}秒")

    audio_path = output_dir / f"{safe_title}.mp3"

    if audio_path.exists():
        print(f"  スキップ (既存): {audio_path.name}")
        return audio_path, title

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(output_dir / f"{safe_title}.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "quiet": False,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    print(f"  保存: {audio_path.name}")
    return audio_path, title


# ── step 2: transcribe ────────────────────────────────────────────────────────

def transcribe(
    audio_path: Path,
    model_size: str = "medium",
    language: str | None = None,
    device: str = "auto",
) -> list[dict]:
    """
    faster-whisper で文字起こしを実行する。
    Returns: list of {"start", "end", "text"} segments
    """
    from faster_whisper import WhisperModel

    print(f"\n[2/3] 文字起こし中 (モデル: {model_size}) ...")
    print(f"  初回実行時はモデルのダウンロードに数分かかります (~{_model_size_mb(model_size)} MB)")

    # デバイス自動選択
    if device == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                device, compute = "cuda", "float16"
            elif torch.backends.mps.is_available():
                # Apple Silicon: faster-whisper は CPU が安定
                device, compute = "cpu", "int8"
            else:
                device, compute = "cpu", "int8"
        except ImportError:
            device, compute = "cpu", "int8"
    else:
        compute = "float16" if device == "cuda" else "int8"

    print(f"  デバイス: {device} ({compute})")

    model = WhisperModel(model_size, device=device, compute_type=compute)

    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=5,
        vad_filter=True,           # 無音区間をスキップして高速化
        vad_parameters={"min_silence_duration_ms": 500},
    )

    detected_lang = info.language
    print(f"  検出言語: {detected_lang} (確信度: {info.language_probability:.0%})")

    result = []
    for seg in segments:
        result.append({
            "start": seg.start,
            "end": seg.end,
            "text": seg.text.strip(),
        })
        # 進捗表示
        print(f"  [{format_timestamp(seg.start)} → {format_timestamp(seg.end)}] {seg.text.strip()[:60]}")

    return result


def _model_size_mb(size: str) -> str:
    sizes = {"tiny": "39", "base": "74", "small": "244", "medium": "769", "large": "1550", "large-v2": "1550", "large-v3": "1550"}
    return sizes.get(size, "?")


# ── step 3: save outputs ──────────────────────────────────────────────────────

def save_txt(segments: list[dict], output_path: Path) -> None:
    """プレーンテキストとして保存"""
    lines = [seg["text"] for seg in segments if seg["text"]]
    content = "\n".join(lines)
    output_path.write_text(content, encoding="utf-8")
    print(f"  TXT: {output_path}")


def save_srt(segments: list[dict], output_path: Path) -> None:
    """SRT 字幕ファイルとして保存"""
    blocks = []
    for i, seg in enumerate(segments, start=1):
        start = format_timestamp(seg["start"])
        end = format_timestamp(seg["end"])
        text = seg["text"]
        blocks.append(f"{i}\n{start} --> {end}\n{text}\n")
    output_path.write_text("\n".join(blocks), encoding="utf-8")
    print(f"  SRT: {output_path}")


def save_outputs(segments: list[dict], base_path: Path) -> None:
    """TXT と SRT を両方保存する"""
    print(f"\n[3/3] ファイルを保存中 ...")
    save_txt(segments, base_path.with_suffix(".txt"))
    save_srt(segments, base_path.with_suffix(".srt"))

    total_chars = sum(len(s["text"]) for s in segments)
    total_duration = segments[-1]["end"] if segments else 0
    print(f"\n  セグメント数: {len(segments)}")
    print(f"  総文字数: {total_chars:,}")
    print(f"  動画長: {total_duration / 60:.1f} 分")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="YouTube 動画を文字起こし (faster-whisper + yt-dlp)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            モデルサイズの目安 (日本語):
              tiny   ~39MB   速い / 精度低め   (テスト用)
              base   ~74MB   速い / まあまあ
              small  ~244MB  バランス良い
              medium ~769MB  高精度 (推奨)
              large-v3 ~1.5GB 最高精度 / 遅い

            言語コード例:
              ja (日本語), en (英語), zh (中国語), ko (韓国語)
              省略すると自動検出
        """),
    )
    parser.add_argument("url", help="YouTube の URL")
    parser.add_argument(
        "--model", "-m",
        default="medium",
        choices=["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"],
        help="Whisper モデルサイズ (default: medium)",
    )
    parser.add_argument(
        "--language", "-l",
        default=None,
        help="言語コード (例: ja, en) / 省略で自動検出",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="output",
        help="出力フォルダ (default: ./output)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="実行デバイス (default: auto)",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="文字起こし後も音声ファイルを残す (default: 削除)",
    )

    args = parser.parse_args()

    check_dependencies()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. ダウンロード
    audio_path, title = download_audio(args.url, output_dir)

    # 2. 文字起こし
    segments = transcribe(
        audio_path,
        model_size=args.model,
        language=args.language,
        device=args.device,
    )

    if not segments:
        print("[WARNING] 音声が検出されませんでした。動画に音声が含まれているか確認してください。")
        sys.exit(1)

    # 3. 保存
    safe_title = sanitize_filename(title)
    base_path = output_dir / safe_title
    save_outputs(segments, base_path)

    # 音声ファイルを削除 (オプション)
    if not args.keep_audio and audio_path.exists():
        audio_path.unlink()
        print(f"  音声ファイル削除: {audio_path.name}")

    print(f"\n完了! 出力フォルダ: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
