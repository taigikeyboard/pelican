#!/bin/sh
# fetch-dictionary.sh <out-dir>
#
# Downloads taigikeyboard's merged dictionary and its licence file from one
# commit of main, so the deployed index and the licence it ships with always
# describe the same snapshot. Writes <out-dir>/dictionary.csv,
# <out-dir>/LICENSE.md and <out-dir>/REF (the commit SHA).
set -eu

out=${1:?usage: fetch-dictionary.sh <out-dir>}
repo=https://github.com/taigikeyboard/taigikeyboard
raw=https://raw.githubusercontent.com/taigikeyboard/taigikeyboard

ref=$(git ls-remote "$repo" refs/heads/main | cut -f1)
[ -n "$ref" ] || { echo "fetch-dictionary: could not resolve $repo main" >&2; exit 1; }

mkdir -p "$out"
curl -fsSL --retry 3 -o "$out/dictionary.csv" "$raw/$ref/dictionary/output/dictionary.csv"
curl -fsSL --retry 3 -o "$out/LICENSE.md" "$raw/$ref/dictionary/LICENSE"
echo "$ref" > "$out/REF"
echo "fetch-dictionary: taigikeyboard@$ref"
