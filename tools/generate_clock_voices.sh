#!/usr/bin/env bash
# Generate all 48 Mandarin half-hour announcements using the installed Lisa voice.
# Usage: bash generate_clock_voices.sh [OUTPUT_DIR]
# Preview the wording without generating audio: bash generate_clock_voices.sh --preview
set -euo pipefail

folivox_root="${FOLIVOX_ROOT:-/home/imccw/Documents/Non GitHub Folder/folivox}"
folivox_python="$folivox_root/experiments/.venv/bin/python"

"$folivox_python" -B - "$folivox_root" "${1:-$HOME/folivox-clock-lisa}" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
preview = sys.argv[2] == "--preview"
hours = ("十二", "一", "两", "三", "四", "五", "六", "七", "八", "九", "十", "十一")


def announcement(hour, minute):
    if hour == 0 and minute == 0:
        return "现在时间是午夜十二点钟。"
    if hour < 5:
        period = "凌晨"
    elif hour < 7:
        period = "清晨"
    elif hour < 9:
        period = "早上"
    elif hour < 12:
        period = "上午"
    elif hour == 12:
        period = "中午"
    elif hour < 18:
        period = "下午"
    elif hour == 18:
        period = "傍晚"
    else:
        period = "晚上"
    ending = "点钟" if minute == 0 else "点半"
    return f"现在时间是{period}{hours[hour % 12]}{ending}。"


items = [
    (f"{hour:02d}{minute:02d}", announcement(hour, minute))
    for hour in range(24)
    for minute in (0, 30)
]
if preview:
    for stamp, text in items:
        print(f"{stamp}  {text}")
    raise SystemExit(0)

# Use the same Python environment and Vulkan adapter as folivox-vulkan ui.
sys.path.insert(0, str(root / "experiments/scripts"))
import soundfile as sf
from folivox import voices
from folivox.tts.voice import load_voice
from folivox_vulkan import VulkanEngine

entry = voices.find("lisa-chinese-001")
if entry is None:
    raise SystemExit("Voice lisa-chinese-001 was not found in the installed catalog.")
voice = load_voice(entry.path, entry.transcript)
engine = VulkanEngine(device="vulkan", threads=8)
out = Path(sys.argv[2]).expanduser().resolve()
out.mkdir(parents=True, exist_ok=True)
(out / "announcements.tsv").write_text(
    "time\ttext\n" + "".join(f"{stamp}\t{text}\n" for stamp, text in items),
    encoding="utf-8",
)

for index, (stamp, text) in enumerate(items, 1):
    target = out / f"{stamp}.wav"
    if target.exists():
        info = sf.info(str(target))
        if info.frames > 0 and info.samplerate == engine.sample_rate:
            print(f"[{index}/48] Already exists: {target.name}", flush=True)
            continue
        raise SystemExit(f"Invalid existing WAV; move it aside before retrying: {target}")
    print(f"[{index}/48] {stamp}: {text}", flush=True)
    audio, _ = engine.synthesize_audio(text, voice, seed=42, speed=1.0)
    temporary = out / f"{stamp}.part.wav"
    sf.write(str(temporary), audio, engine.sample_rate, subtype="PCM_16")
    temporary.replace(target)

print(f"Done: {out}", flush=True)
PY
