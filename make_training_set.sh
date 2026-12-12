#!/usr/bin/env bash
# One command: collect simulated frames (lying on the back, lying under rubble, standing), label them with the
# corrected body model, build the dataset and zip it for Colab. Run INSIDE the container:
#
#     bash /ros2_ws/src/limo_nbv/scripts/make_training_set.sh
#
# Roughly 150 scenarios, about 30 minutes (collection is ~10 s per scenario, plus ~10 s of start-up per batch).
# Each batch is its own launch, so one stall only costs that batch; the script goes on with the next one.
# A batch whose folder already exists is skipped, so you can run the script again after a crash (delete a
# folder under /ros2_ws/out to redo it). Face up vs face down does not matter for training: both are valid victims.
source /opt/ros/humble/setup.bash
source /ros2_ws/install/setup.bash
cd /ros2_ws || exit 1
LYING_VIEWS=/ros2_ws/src/limo_nbv/config/viewpoints_lying.yaml

batch() {   # batch <folder name> <launch arguments...>
  local name=$1; shift
  if [ -d "out/$name/collect" ]; then echo "[skip] out/$name already exists"; return; fi
  echo "=== batch $name ($(date +%H:%M:%S)) ==="
  LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a ros2 launch limo_nbv sim.launch.py mode:=collect frames_per_view:=1 \
      out_dir:=/ros2_ws/out/$name "$@" > "/tmp/$name.log" 2>&1 || echo "[warning] batch $name ended with an error (see /tmp/$name.log); continuing"
  pkill -9 -f gzserver 2>/dev/null; pkill -9 -f gzclient 2>/dev/null; sleep 3
  echo "    frames: $(ls out/$name/collect 2>/dev/null | wc -l) files"
}

# lying on the back, obstacles of 0.3 m
for s in 5000 5100 5200; do
  batch collect_back_$s victim_pose:=lying lying_style:=back cover:=0 placement:=los_cone box_height:=0.3 \
        levels:=0,1,2,3 trials:=5 seed:=$s views_file:=$LYING_VIEWS
done
# lying on the back, partly covered by rubble
for s in 6000 6100; do
  batch collect_rubble_$s victim_pose:=lying lying_style:=back cover:=2 placement:=los_cone box_height:=0.2 \
        levels:=0,1,2,3 trials:=5 seed:=$s views_file:=$LYING_VIEWS
done
# standing
for s in 7000 7100; do
  batch collect_standing_$s victim_pose:=standing placement:=los_cone box_height:=0.45 levels:=0,1,2,3 trials:=5 seed:=$s
done

RUNS=$(ls -d out/collect_* 2>/dev/null | tr '\n' ' ')
echo "=== labelling: $RUNS"
rm -rf out/sim_dataset out/sim_dataset.zip
python3 -m limo_nbv.labels $RUNS --out out/sim_dataset --preview 40 || { echo "labelling failed"; exit 1; }
(cd out && python3 -m zipfile -c sim_dataset.zip sim_dataset) && ls -lh out/sim_dataset.zip
echo
echo "DONE. Look ONCE at ~/limo_ws/out/sim_dataset/preview/ on the Mac, then upload ~/limo_ws/out/sim_dataset.zip to Colab."
