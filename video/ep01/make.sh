#!/usr/bin/env bash
# 第 01 集一键命令。用法：./make.sh <命令>
#   tts        合成配音（需要 tools/requirements-tts.txt 环境）→ 逐句对齐 → 读音自检
#   rec        真人录音（audio/rec/01.* … 08.*）→ 对齐、剪掉重念 → 人声轨 + 逐句时间
#   check      数学断言 + 时间线 + 文本合规 + 整片画面自检
#   stills     三张关键帧与三张封面（3840×2160 PNG）
#   preview    前 60 秒样片（1080p60，带暂定字幕）
#   precut     全片（1080p60，带字幕；当前无旁白、无配乐，音轨为静音）
#   clean      全片纯画面版（1080p60，无字幕）
#   final4k    全片 3840×2160 60 fps（无字幕）
#   serve      打印本地预览页面地址（直接用浏览器打开 web/index.html 也可以）
set -euo pipefail
cd "$(dirname "$0")"
# 音轨：script/timing.json 的 narration_in_mix（旁白）和 music_in_mix（配乐）都为 false 时，成片是静音轨。
# 否则用 audio/_mix.wav（tools/bgm.py 生成）；时间线改过而混音没更新时先重混，避免音画错位。
# 也可以用 AUDIO=路径 直接指定一条音轨（例如自己选好的配乐）。
SOUND=$(python3 -c "import json;t=json.load(open('script/timing.json'));print(int(bool(t.get('narration_in_mix',True) or t.get('music_in_mix',True))))")
A="${AUDIO:-}"
if [ "$SOUND" = 1 ] && [ -z "$A" ]; then
  { [ ! -f audio/_mix.wav ] || [ docs/timeline.json -nt audio/_mix.wav ]; } && python3 tools/bgm.py
  [ -f audio/_mix.wav ] && A=audio/_mix.wav
fi
prep() {
  python3 tools/experiment.py
  python3 tools/build_timeline.py
  python3 tools/fonts.py >/dev/null
}
case "${1:-help}" in
  tts)     .cache/tts-venv/bin/python tools/tts.py ${VOICE:+--voice "$VOICE"}
           python3 tools/build_timeline.py
           .cache/tts-venv/bin/python tools/check_voice.py
           python3 tools/bgm.py ;;
  bgm)     python3 tools/bgm.py ;;
  rec)     .cache/tts-venv/bin/python tools/voice_from_recording.py ${MODEL:+--model "$MODEL"}   # 真人录音 audio/rec/01.* … 08.* → 人声轨
           python3 tools/build_timeline.py
           python3 tools/bgm.py ;;
  check)   prep; python3 tools/check_text.py; node render/check_frames.mjs --step 0.25 ;;
  stills)  prep
           node render/stills.mjs out/keyframes --scale 2 --names keyframe_1_opening_rows,keyframe_2_neuron_swap,keyframe_3_plane_solution \
             "01~这种偏移~1.5" "06~还差零点六~1.2" "07~往哪里走~1.5"
           for v in A B C D; do
             node render/stills.mjs out/covers --scale 2 --page "cover.html?v=$v" --names "cover_$v.png"
             ffmpeg -y -loglevel error -i "out/covers/cover_$v.png" -vf scale=320:180:flags=lanczos "out/covers/cover_${v}_320x180.png"   # 小图可读性核对
           done ;;
  preview) prep; node render/render.mjs --out out/ep01_preview_first60s.mp4 --from 0 --to 60 ;;
  precut)  prep; node render/render.mjs --out out/ep01_1080p60_subs.mp4 ${A:+--audio "$A"} ;;
  clean)   prep; node render/render.mjs --out out/ep01_1080p60_clean.mp4 --nosubs ${A:+--audio "$A"} ;;
  final4k) prep; node render/render.mjs --out out/ep01_final_2160p60.mp4 --scale 2 --nosubs ${A:+--audio "$A"} ;;
  serve)   echo "用浏览器打开：web/index.html（空格播放，←/→ 跳 1 秒，, . 逐帧，1–8 跳段）" ;;
  *)       sed -n '2,11p' "$0" ;;
esac
