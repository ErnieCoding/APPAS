#!/bin/bash
# Demo composites for the project page, 2x2 at 1920x1080:
#   third-person (iPad) | overhead camera
#   navigation map      | wrist camera
# The last three are cropped from the dashboard screencast. Each clip is synced to the iPad
# recording (offsets from motion cross-correlation) and sped up.
#
#   bash website/scripts/make_videos.sh            (needs ffmpeg and bc; reads APPAS/demo/)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
D="$HERE/../../demo"
O="$HERE/../static/videos"
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
mkdir -p "$O"

LAB="drawbox=x=0:y=0:w=iw:h=42:color=black@0.55:t=fill,drawtext=fontfile=$FONT:fontsize=24:fontcolor=white:x=14:y=10"

# banner T0 T1 "LINE 1" "line 2": violet two-line banner at the bottom of the third-person view
banner() {
  local en="enable='between(t,$1,$2)'"
  echo ",drawbox=x=24:y=420:w=912:h=96:color=0x57068C@0.93:t=fill:$en"\
",drawtext=fontfile=$FONT:fontsize=32:fontcolor=white:x=(960-text_w)/2:y=436:text='$3':$en"\
",drawtext=fontfile=$FONT:fontsize=23:fontcolor=white@0.92:x=(960-text_w)/2:y=480:text='$4':$en"
}

# counter T0 T1 N: "Parts added mid-run N" in the navigation-map label bar
counter() {
  local en="enable='between(t,$1,$2)'"
  echo ",drawbox=x=626:y=546:w=322:h=32:color=0x57068C@0.95:t=fill:$en"\
",drawtext=fontfile=$FONT:fontsize=21:fontcolor=white:x=640:y=551:text='Parts added mid-run   $3':$en"
}

make() {   # name screencast ipad lag_s(ipad start rel. screencast) duration speed [extra filters]
  local name="$1" scr="$2" ipad="$3" lag="$4" dur="$5" k="$6" extra="$7"
  local ss_s=0 ss_i=0
  if (( $(echo "$lag > 0" | bc -l) )); then ss_s=$lag; else ss_i=$(echo "-1 * $lag" | bc -l); fi
  ffmpeg -v error -y -ss "$ss_s" -t "$dur" -i "$D/$scr" -ss "$ss_i" -t "$dur" -i "$D/$ipad" -filter_complex "
    [1:v]fps=30,scale=960:540,setpts=(PTS-STARTPTS)/$k,$LAB:text='Third-person view',
      drawbox=x=iw-96:y=52:w=82:h=42:color=0x57068C@0.93:t=fill,
      drawtext=fontfile=$FONT:fontsize=26:fontcolor=white:x=w-55-text_w/2:y=60:text='${k}x'[ip];
    [0:v]fps=30,split=3[s1][s2][s3];
    [s1]crop=836:470:195:345,scale=960:540,setpts=(PTS-STARTPTS)/$k,$LAB:text='Overhead camera · robot tag and parts'[ov];
    [s2]crop=670:410:278:910,scale=882:540,pad=960:540:39:0:color=0xC8C8C8,setpts=(PTS-STARTPTS)/$k,$LAB:text='Navigation map · A* plan and robot pose'[mp];
    [s3]crop=628:470:1276:874,scale=722:540,pad=960:540:119:0:color=0x111111,setpts=(PTS-STARTPTS)/$k,$LAB:text='Wrist camera · SAM 3 and grasp'[wr];
    [ip][ov]hstack=inputs=2[top];
    [mp][wr]hstack=inputs=2[bot];
    [top][bot]vstack=inputs=2${extra},format=yuv420p[v]" \
    -map "[v]" -r 30 -c:v libx264 -preset slow -crf 28 -movflags +faststart -an "$O/$name.mp4"
  echo "$name: $(du -h "$O/$name.mp4" | cut -f1), $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$O/$name.mp4") s"
}

poster() { ffmpeg -v error -y -ss "$2" -i "$O/$1.mp4" -frames:v 1 -q:v 3 "$O/$1.jpg"; }

# Demo 1: three bolts, dock to dock
make demo1_main "real_demo2.mp4" "Real demo 2 ipad view.mov" 26.4 205 4
poster demo1_main 3
make teaser "real_demo2.mp4" "Real demo 2 ipad view.mov" 26.4 205 8
poster teaser 3

# Demo 2: a bolt dropped while the robot heads home (seen at 344.7 s of the screencast -> 57.5 s at 6x)
make demo2_replan "real_demo1.mp4" "Real demo 1 ipad view.MOV" -12.0 421 6 \
  "$(banner 57.4 62.5 '+1 NEW PART DROPPED ON THE WAY HOME' 'dock trip cancelled and path replanned to the new part')"
poster demo2_replan 59

# Demo 3: parts dropped mid-run, first seen by the overhead camera at 22.7, 175.8/176.5 and 270.4 s
# of the screencast -> (t - 2.2) / 6 = 3.4, 28.9 and 44.7 s of video
B="added to the plan and picked up in the same cycle"
make demo3_recovery "3 fails success demo.mp4" "3 failures success ipad view demo.MOV" 2.2 523 6 \
  "$(banner 3.4 7.4 '+1 NEW PART DROPPED MID-RUN' "$B")$(banner 28.9 32.9 '+2 NEW PARTS DROPPED MID-RUN' "$B")$(banner 44.7 48.7 '+1 NEW PART DROPPED MID-RUN' "$B")$(counter 0 3.4 0)$(counter 3.4 28.9 1)$(counter 28.9 44.7 3)$(counter 44.7 999 4)"
poster demo3_recovery 30.5
