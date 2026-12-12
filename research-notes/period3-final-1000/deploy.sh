#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=results/period3-final-1000
remote=/root/period3-final-project
socket=${1:-/tmp/period3-matpool-29282.sock}
scratch=$(mktemp -d /tmp/period3-deploy.XXXXXX)
trap 'rm -rf "$scratch"' EXIT
git rev-parse HEAD > "$d/code_snapshot/git-commit"
{
  find src configs research-notes/{covariance-separability,difficulty-calibration,easy-mle-pilot,dense-covariance-pilot,toeplitz-covariance-pilot,toeplitz-pattern-comparison,period3-final-1000} -type f \( -name '*.py' -o -name '*.sh' -o -name '*.json' \)
  printf '%s\n' results/difficulty-calibration/{design,selection}.json results/period3-toeplitz-pilot/design.json results/fixed-endpoint/frozen-source.sha256
  find results/period3-toeplitz-pilot/rep-02 -maxdepth 1 -type f \( -name fit.json -o -name oracle.json -o -name checkpoint-initial.json -o -name mle-posterior.npz \)
} | LC_ALL=C sort -u > "$scratch/list"
while IFS= read -r f; do shasum -a 256 "$f"; done < "$scratch/list" > "$d/code_snapshot/sources.sha256"
shasum -a 256 "$d/manifest/seeds.json" > "$d/manifest/seeds.sha256"
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$d/code_snapshot/snapshot.tar.gz" -T "$scratch/list"
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$scratch/deploy.tar.gz" "$d"/{code_snapshot,config,manifest,truth,README.md}
ssh -p 29282 -S "$socket" -o BatchMode=yes root@px2-jcy.matpool.com "
  set -e
  cd '$remote'
  if tmux has-session -t period3-final-1000 2>/dev/null; then exit 2; fi
  tar xzf -
  tar xzf '$d/code_snapshot/snapshot.tar.gz'
  sha256sum -c '$d/code_snapshot/sources.sha256' >/dev/null
  sha256sum -c '$d/manifest/seeds.sha256'
" < "$scratch/deploy.tar.gz"
