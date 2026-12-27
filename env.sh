# . ./env.sh      (from this folder, before build.py)
# The programs expect to stand in ~/engine and write there. Nothing here is secret; there are no keys.
export ENGINE_ROOT="$HOME/engine"
export PYTHONPATH="$ENGINE_ROOT/src:$ENGINE_ROOT/tools"
export BPY="${BPY:-python3}"          # a Python that has Blender's bpy module, only for pictures
export OMP_NUM_THREADS="${ENGINE_THREADS:-2}" OPENBLAS_NUM_THREADS="${ENGINE_THREADS:-2}"
if [ "$(cd "$ENGINE_ROOT" 2>/dev/null && pwd -P)" != "$(pwd -P)" ]; then echo "Put or link this folder at ~/engine first:  ln -s \"$(pwd -P)\" ~/engine"; fi
mkdir -p run out/_cache checks versions
