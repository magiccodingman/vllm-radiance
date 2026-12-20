#!/usr/bin/env bash
# Run under the existing isolated ai-deploy lease. Never stage or modify models.
set -euo pipefail
cd /nvme/lexar-2/ai/models/qwen4-qualification
findmnt -M /nvme/lexar-2 >/dev/null
list=${1:?expected absolute checkpoints.sha256 path}
[[ $(sha256sum "$list" | cut -d' ' -f1) == 59c524d272cedaeab60199efec809df5144c52c1a6260c7b7dec4b67647300dd ]]
count=0
bytes=0
while read -r expected file; do
  [[ -f "$file" && ! -L "$file" ]]
  size=$(stat -c %s "$file")
  if ((size >= 16777216)); then
    digest=$(ionice -c 3 nice -n 15 dd if="$file" iflag=direct bs=4M status=none | nice -n 15 sha256sum)
  else
    digest=$(sha256sum "$file")
  fi
  if [[ ${digest%% *} != "$expected" ]]; then
    echo "Digest mismatch for $file" >&2
    exit 1
  fi
  count=$((count+1))
  bytes=$((bytes+size))
done < "$list"
[[ $count == 53 ]]
printf 'Verified %d files, %d bytes\n' "$count" "$bytes"
