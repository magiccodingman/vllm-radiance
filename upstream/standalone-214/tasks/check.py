"""Offline only. python3 check.py results.jsonl > judgments.jsonl"""

import hashlib
import json
import operator
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

IMAGE = "sha256:200dfed94a2ec45f81f46ab04153710458f37c764038b2d19c8c0ccd32195ba1"
BUILD = """
set -eu
cd /tmp
cat > Test.cs
echo '{"runtimeOptions":{"tfm":"net10.0","framework":{"name":"Microsoft.NETCore.App","version":"10.0.0"}}}' > Test.runtimeconfig.json
for file in /usr/share/dotnet/packs/Microsoft.NETCore.App.Ref/10.*/ref/net10.0/*.dll; do echo "-r:$file"; done > refs
dotnet /usr/share/dotnet/sdk/10.*/Roslyn/bincore/csc.dll -nologo -out:Test.dll @refs Test.cs >compile || exit 21
dotnet Test.dll >actual || exit 22
head -c 1024 actual
"""
RUNNER = """using System;
using System.Linq;
public class Candidate {
    public static void Main() {
        foreach (int[] a in new int[][] {
            new int[0], new[]{0}, new[]{2,2,2}, new[]{-3,4,-3,4,0,1,2},
            new[]{int.MaxValue, int.MinValue,0,-1,0,1}
        }) foreach(int t in new[]{int.MinValue,-3,-1,0,1,2,4,int.MaxValue}) {
            int[] b=(int[])a.Clone();
            Console.WriteLine(Count(b,t));
            if (!a.SequenceEqual(b)) Environment.Exit(23);
        }
    }
"""


def expected(index):
    op = (operator.gt, operator.le, operator.eq, operator.ne)[index % 4]
    lo, hi = -(2**31), 2**31 - 1
    return "".join(
        f"{sum(op(x, t) for x in a)}\n"
        for a in [[], [0], [2, 2, 2], [-3, 4, -3, 4, 0, 1, 2], [hi, lo, 0, -1, 0, 1]]
        for t in [lo, -3, -1, 0, 1, 2, 4, hi]
    ).encode()


@lru_cache(None)
def evaluate(code):
    # Only the fixed shell program enters argv. Code enters the disposable container over stdin.
    return subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "-i",
            "--network=none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=96m,mode=1777",
            "--user",
            "65534:65534",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--memory=768m",
            "--memory-swap=768m",
            "--cpus=1",
            "--pids-limit=64",
            "-e",
            "HOME=/tmp",
            "-e",
            "DOTNET_CLI_TELEMETRY_OPTOUT=1",
            IMAGE,
            "timeout",
            "-k",
            "2",
            "15",
            "sh",
            "-c",
            BUILD,
        ],
        input=(RUNNER + code + "\n}\n").encode(),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=35,
        check=False,
    )


def main(path):
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r["kind"] != "code":
            continue
        status = "invalid_response"
        if r["valid"]:
            code = r["turns"][0]["choice"]["message"]["content"].strip()
            if match := re.fullmatch(
                r"```(?:cs|csharp|c#)?\s*\n(.*)\n```", code, re.IGNORECASE | re.DOTALL
            ):
                code = match[1]
            result = evaluate(code)
            if result.returncode in (125, 126, 127):
                raise RuntimeError("container or SDK failed")
            if result.returncode:
                status = f"exit_{result.returncode}"
            else:
                status = "pass" if result.stdout == expected(r["i"]) else "wrong"
        print(
            json.dumps(
                {
                    "i": r["i"],
                    "c": r["c"],
                    "status": status,
                    "row_sha256": hashlib.sha256(line.encode()).hexdigest(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1])
