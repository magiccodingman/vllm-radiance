#!/usr/bin/env bash
# Run only in an isolated, disposable 0.35 image build.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
sha256sum --quiet -c "$here/helper.sha256"
# Reuse the sealed RC1 additions verbatim. Reject collisions before patching.
awk '/^diff --git / {add=0; header=$0}
     /^new file mode / {add=1; print header}
     add {print}' "$here/../release/runtime.patch" > /tmp/rc1-additions.patch
test "$(grep -c '^--- /dev/null' /tmp/rc1-additions.patch)" -eq 29
while read -r file; do test ! -e "${file#*/}"; done < <(awk '/^\+\+\+ /{print $2}' /tmp/rc1-additions.patch)
for patchfile in /tmp/rc1-additions.patch "$here/changed.patch"; do
    patch --batch --forward --fuzz=0 -s -p1 < "$patchfile"
done
sha256sum --quiet -c "$here/merged.sha256"
awk '{print $2}' "$here/merged.sha256" | xargs python3 -m py_compile
rm /tmp/rc1-additions.patch
