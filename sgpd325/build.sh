#!/usr/bin/env bash
set -euo pipefail
PYTHON=${PYTHON:-python}
cd "$(dirname "$0")/../code/cpp"
mkdir -p build
# Pin the upstream NTE template, then reproduce the exact two substitutions.
raw=build/monte_carlo_tree_search.hpp
if [[ ! -f $raw ]]; then
 curl -fsSL --retry 3 "https://raw.githubusercontent.com/bpriviere/swarm_ai/77b19ef394c1bd8bee23dfb90e801438ace53e19/code/cpp/monte_carlo_tree_search.hpp" -o "$raw.tmp"
 mv "$raw.tmp" "$raw"
fi
echo "6663c5b822c34e2f468248eb96d439592d18bc4d477e6cc05eb69ffc40ea3afb  $raw" | sha256sum -c -
sed 's/float bestValue = -1;/float bestValue = -std::numeric_limits<float>::infinity();/' "$raw" > build/swarm_tree.hpp
echo 'f5e934369f9eb6e7f264888eff6ae0c4b27221f76255131f8caddf70aea305cb  build/swarm_tree.hpp' | sha256sum -c -
if [[ ${1:-} == --headers-only ]]; then exit 0; fi
ext=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
"${CXX:-g++}" -shared -std=c++14 -fPIC -O2 -DNDEBUG -I"$("$PYTHON" -c 'import sys; print(sys.prefix)')/include" $("$PYTHON" -m pybind11 --includes) -Ibuild -I"${EIGEN_INCLUDE:-/usr/include/eigen3}" bindings.cpp -o build/bindings.tmp
mv build/bindings.tmp "build/bindings$ext"
