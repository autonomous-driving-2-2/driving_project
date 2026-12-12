#!/bin/bash
# One-time lab PC setup for running the two candidate controllers on the GT-free localization.
#
#   lab/setup_lab.sh
#
# 1. checks out the controller code of both branches next to each other (git worktree, no
#    branch switching):  .lab/pp      <- PP_REF      (MPPI planner + C++ MPPI controller)
#                        .lab/learned <- LEARNED_REF (MPPI planner + learned student controller)
# 2. resets the race_stack files the patches touch to race_stack commit bfba899 and applies
#    patches/pf_localization.patch (this branch) + the controller_mppi.patch of PP_REF.
#    The old state of those files is saved to .lab/race_stack_before.tar.gz first.
# 3. makes the controller read the localization odometry (/car_state/odom), not odom_GT.
# 4. copies the Berlin map, checks the dependencies and builds the changed packages.
#
# Re-running it is safe. Env: PP_REF, LEARNED_REF (git refs), NO_FETCH=1 (offline), NO_BUILD=1.
set -e
FW=$(cd "$(dirname "$0")/.." && pwd); RS="$FW/race_stack"; LAB="$FW/.lab"
PP_REF=${PP_REF:-origin/#11_pp_tracking_mppi_safety}
LEARNED_REF=${LEARNED_REF:-origin/#13_learned_controller}
BASE=bfba899
mkdir -p "$LAB"
say() { echo -e "\n== $*"; }

say "1/6 fetch and check out the controller branches"
if [ -z "$NO_FETCH" ]; then git -C "$FW" fetch origin || echo "   fetch failed: using the refs already here"; fi
for pair in "pp:$PP_REF" "learned:$LEARNED_REF"; do
  name=${pair%%:*}; ref=${pair#*:}
  git -C "$FW" rev-parse --verify -q "$ref^{commit}" >/dev/null || { echo "   missing ref $ref"; exit 1; }
  if [ -d "$LAB/$name/.git" ] || [ -f "$LAB/$name/.git" ]; then
    git -C "$LAB/$name" checkout -q --detach "$ref"
  else
    git -C "$FW" worktree prune
    git -C "$FW" worktree add -q --detach "$LAB/$name" "$ref"
  fi
  echo "   .lab/$name = $ref ($(git -C "$LAB/$name" log -1 --format='%h %s'))"
done
[ -f "$LAB/learned/share_student/planner_t227.pt" ] || { echo "   share_student/ missing in $LEARNED_REF"; exit 1; }

say "2/6 race_stack: reset the patched files to $BASE and apply the patches"
git -C "$RS" cat-file -e "$BASE^{commit}" || { echo "   race_stack has no commit $BASE"; exit 1; }
[ "$(git -C "$RS" rev-parse --short=7 HEAD)" = "$BASE" ] || echo "   note: race_stack HEAD is not $BASE; only the patched files are reset"
git -C "$LAB/pp" show HEAD:patches/controller_mppi.patch > "$LAB/controller_mppi.patch"
cp "$FW/patches/pf_localization.patch" "$LAB/pf_localization.patch"
files=$(grep -h '^diff --git' "$LAB/controller_mppi.patch" "$LAB/pf_localization.patch" | awk '{print substr($4,3)}' | sort -u)
( cd "$RS" && tar czf "$LAB/race_stack_before.tar.gz" --ignore-failed-read $files 2>/dev/null || true )
for f in $files; do
  if git -C "$RS" cat-file -e "$BASE:$f" 2>/dev/null; then git -C "$RS" checkout -q "$BASE" -- "$f"
  else rm -f "$RS/$f"; fi
done
git -C "$RS" apply --check "$LAB/controller_mppi.patch" "$LAB/pf_localization.patch"
git -C "$RS" apply "$LAB/controller_mppi.patch" "$LAB/pf_localization.patch"
echo "   applied controller_mppi.patch ($PP_REF) + pf_localization.patch"

say "3/6 controller odometry: /car_state/odom (localization), not /car_state/odom_GT"
L="$RS/controller_cpp/launch/mppi_controller_launch.xml"
sed -i 's#<param name="odom_topic" value="/car_state/odom_GT"/>#<param name="odom_topic" value="/car_state/odom"/>#' "$L"
if grep -q 'odom_GT' "$L"; then echo "   odom_GT still in $L"; exit 1; fi
grep -o '<param name="odom_topic"[^>]*>' "$L" | sed 's/^/   /'

say "4/6 Berlin map"
mkdir -p "$RS/stack_master/maps"; cp -a "$FW/maps/berlin" "$RS/stack_master/maps/"
echo "   $RS/stack_master/maps/berlin"

say "5/6 dependencies"
missing=""
for m in numpy scipy torch yaml PIL numba; do python3 -c "import $m" 2>/dev/null || missing="$missing $m"; done
dpkg -s libpng-dev >/dev/null 2>&1 || missing="$missing libpng-dev"
if [ -n "$missing" ]; then
  echo "   missing:$missing"
  echo "   pip3 install scipy pyyaml pillow numba torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple"
  echo "   sudo apt install -y libpng-dev"
  exit 1
fi
echo "   ok (numpy scipy torch yaml PIL numba libpng-dev)"

say "6/6 build"
if [ -z "$NO_BUILD" ]; then
  set +u; source /opt/ros/humble/setup.bash; [ -f "$RS/install/setup.bash" ] && source "$RS/install/setup.bash"
  ( cd "$RS" && colcon build --symlink-install --packages-select controller_cpp particle_filter \
      frenet_odom_republisher state_estimation stack_master 2>&1 | tail -5 )
fi
echo -e "\nready. next: lab/run_lab.sh   (see lab/README.md)"
