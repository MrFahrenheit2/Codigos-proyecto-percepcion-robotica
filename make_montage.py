NAME=pose_A
MODEL=best_real.pt
CONF=0.25

# 1. ring: the arm moves through the 17 views and saves the pictures
python3 cone_routine.py --points 16 --mode stop --camera 2 --port /dev/ttyACM0 \
  --rotate 180 --frames 3 --yes --out captures/$NAME

# 2. YOLO on the pictures, with boxes drawn
python3 yolo_on_captures.py --images captures/$NAME --model $MODEL \
  --conf $CONF --out results/$NAME

# 3. look at the results
cat results/$NAME/view_summary.csv
ls results/$NAME/annotated
