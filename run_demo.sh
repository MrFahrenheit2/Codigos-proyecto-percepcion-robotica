#!/bin/bash
NAME="${1:?give a name, e.g. bash run_demo.sh pose_A}"

if [ -d "captures/$NAME" ] || [ -d "results/$NAME" ]; then
  echo "captures/$NAME or results/$NAME already exists. Use another name."
  exit 1
fi

MODEL=best_real.pt
CONF=0.25

# 1. ring: the arm moves through the 17 views and saves the pictures
python3 cone_routine-4.py --points 16 --mode stop --camera 2 --port /dev/ttyACM0 \
  --rotate 180 --frames 3 --yes --out captures/$NAME

# 2. YOLO on the pictures, with boxes drawn
python3 yolo_on_captures.py --images captures/$NAME --model $MODEL \
  --conf $CONF --out results/$NAME

# 3. passive vs active picture and contact sheet of all views
python3 make_montage.py --results results/$NAME

# 4. summary
cat results/$NAME/view_summary.csv
ls results/$NAME
