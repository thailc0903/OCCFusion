#!/usr/bin/env bash
# Run from the project root. Only temporary archives created here are removed.
set -euo pipefail
[[ $# -gt 0 ]] || { echo "Specify meta or parts 01 through 10"; exit 1; }
py="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
root=data/trainval-eval
mkdir -p "$root"
for part in "$@"; do
  case "$part" in
    meta) name=v1.0-trainval_meta.tgz; action=meta ;;
    0[1-9]|10) name="v1.0-trainval${part}_blobs.tgz"; action=sensor
      test -s "$root/index.json" || { echo "Run meta and index first"; exit 1; } ;;
    *) echo "Use meta or 01 through 10"; exit 1 ;;
  esac
  archive="$root/$name"
  if [[ -s "$archive" ]]; then
    "$py" -m tools.urban_lab.trainval "$action" < "$archive"
    continue
  fi
  read -rsp "Paste the signed HTTPS download URL for $name: " url
  printf '\n'
  [[ "$url" == https://* && "$url" != *'"'* && "$url" != *'\'* && "$url" != *$'\r'* ]] || exit 1
  tmp="$archive.part"
  # Keep signed query strings out of the command line and shell history.
  printf 'url = "%s"\n' "$url" | curl -q --config - --proto '=https' --proto-redir '=https' \
    --fail --location --retry 4 --continue-at - --output "$tmp"
  unset url
  gzip -t "$tmp"
  "$py" -m tools.urban_lab.trainval "$action" < "$tmp"
  rm -- "$tmp"
done
