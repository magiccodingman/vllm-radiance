"""Compile answers only inside ephemeral, networkless .NET containers with no mounts or devices."""

from pathlib import Path
import json
import re
import subprocess
import hashlib
import sys

root = Path(__file__).resolve().parent
cases = {
    "merge": """var a=new[]{new[]{5,8},new[]{2,5},new[]{10,11},new[]{3,4},new[]{-2,0}};
var z=Merge(a); Check(z.Length==3 && z[0].SequenceEqual(new[]{-2,0}) && z[1].SequenceEqual(new[]{2,8}) && z[2].SequenceEqual(new[]{10,11}));
Check(a[0][0]==5 && a[1][1]==5 && Merge(Array.Empty<int[]>()).Length==0);
Check(Merge(new[]{new[]{0,1},new[]{2,3}}).Length==2);""",
    "version": """Check(Compare("1.0003","01.3.0")==0);
Check(Compare("0."+new string('9',100),"0.1"+new string('0',100))==-1);
Check(Compare("00.10.0","0.2")==1);Check(Compare("0.0.0.0","0")==0);
Check(Compare("1.0.00000000000000000001","1")==1);""",
    "limit": """Check(MaxSum(new[]{int.MaxValue,int.MaxValue,-7},2)==4294967294L);
Check(MaxSum(new[]{-7,-2,-3},3)==-2);
var r=new Random(182);
for(int n=1;n<=30;n++){var a=Enumerable.Range(0,n).Select(_=>r.Next(-20,20)).ToArray();
for(int k=1;k<=n;k++){long best=long.MinValue;
for(int i=0;i<n;i++){long s=0;for(int j=i;j<Math.Min(n,i+k);j++){s+=a[j];best=Math.Max(best,s);}}
Check(MaxSum(a,k)==best);}}""",
    "csv": r"""Check(Parse("").SequenceEqual(new[]{""})); Check(Parse(",,").SequenceEqual(new[]{"","",""}));
Check(Parse("a,\"b,c\",\"d\"\"e\",").SequenceEqual(new[]{"a","b,c","d\"e",""}));
Check(Parse("\"\", bare ,\"x\"").SequenceEqual(new[]{""," bare ","x"}));""",
    "stable": """Check(Recent(new[]{"A","B","a"," ", " b ","C"},3).SequenceEqual(new[]{"C","b","a"}));
Check(Recent(new[]{"X"},0).Length==0); Check(Recent(new[]{" x ","Y","z"},2).SequenceEqual(new[]{"z","Y"}));
Check(Recent(Array.Empty<string>(),4).Length==0);""",
    "path": """Check(Distance(new[]{"SE"})==1);Check(Distance(new[]{"S#","#E"})==-1);
Check(Distance(new[]{"S#E","...","..."})==4); Check(Distance(new[]{"..E",".##","S.."})==4);""",
}
command = """set -eu
cd /tmp
printf '%s' '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><TargetFramework>net10.0</TargetFramework><OutputType>Exe</OutputType><NuGetAudit>false</NuGetAudit><UseSharedCompilation>false</UseSharedCompilation></PropertyGroup></Project>' > app.csproj
cat > Program.cs
dotnet build app.csproj --nologo -v:q
dotnet bin/Debug/net10.0/app.dll
"""


def grade_code(key, text):
    code = re.findall(r"```(?:cs|csharp|c#)?[ \t]*\n(.*?)```", text, re.S | re.I)
    if len(code) != 1:
        return "format"
    src = (
        "using System;using System.Text;using System.Linq;using System.Collections.Generic;\nclass Answer {\n"
        + code[0]
        + "\nstatic void Check(bool b){if(!b)throw new Exception();}\nstatic void Main(){\n"
        + cases[key]
        + '\nConsole.WriteLine("PASS-2231");}}'
    )
    image = "sha256:548d93f8a18a1acbe6cc127bc4f47281430d34a9e35c18afa80a8d6741c2adc3"
    args = [
        "sudo",
        "-n",
        "docker",
        "run",
        "--rm",
        "-i",
        "--network",
        "none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=128",
        "--user",
        "65534:65534",
        "--memory=1g",
        "--memory-swap=1g",
        "--cpus=2",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=256m,mode=1777",
        "-e",
        "HOME=/tmp",
        "-e",
        "DOTNET_CLI_TELEMETRY_OPTOUT=1",
        "-e",
        "DOTNET_NOLOGO=1",
        "--entrypoint",
        "/usr/bin/timeout",
        image,
        "25",
        "sh",
        "-ec",
        command,
    ]
    r = subprocess.run(
        args, input=src.encode(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    code = re.search(rb"error (CS[0-9]+)", r.stdout)
    if code:
        return code[1].decode()
    if r.returncode == 124:
        return "timeout"
    if r.returncode and b"Build succeeded" not in r.stdout:
        raise RuntimeError(r.stdout[:300])
    return (
        "pass"
        if r.returncode == 0 and r.stdout.strip().endswith(b"PASS-2231")
        else "test"
    )


def evaluate(tag):
    path = Path(tag)
    panel = (root / "benchmarks/behavior-panel.json").read_bytes()
    report = {}
    for task in json.loads(panel):
        key = task["key"]
        row = json.loads((path / f"{key}.json").read_text())
        assert row["panel_sha"] == hashlib.sha256(panel).hexdigest()
        result = row["result"]
        choice = result["choices"][0]
        text = choice["text"]
        answer = (
            text.split("assistant to=user")[-1].strip()
            if "assistant to=user" in text
            else ""
        )
        state = "fail"
        if choice["finish_reason"] != "stop":
            state = "unfinished"
        elif key in cases:
            state = grade_code(key, answer)
        elif key == "reason":
            state = "pass" if answer == "29" else "wrong"
        elif key == "retrieve":
            target = ",".join(
                f"{(i * 57841 + 33733) % 999983:06d}" for i in (21, 1403, 3047)
            )
            state = "pass" if answer == target else "wrong"
        elif key == "json":
            try:
                j = json.loads(answer)
                if (
                    j == {"project": "Delta", "failures": 2, "passing": False}
                    and type(j["failures"]) is int
                    and j["passing"] is False
                ):
                    state = "pass"
            except ValueError:
                state = "format"
        else:
            proj, num = {"lookup": ("Quartz", 314), "retry": ("Nova", 48)}[key]
            vals = re.findall(
                r'<atem:parameter name="([^"]+)">([^<]+)</atem:parameter>', text
            )
            if (
                len(vals) == 2
                and dict(vals) == {"project": proj, "run": str(num)}
                and text.count("<atem:invoke") == 1
                and '<atem:invoke name="lookup_run">' in text
                and "to=lookup_run<atem:function_calls>" in text
                and text.strip().endswith("</atem:function_calls>")
            ):
                state = "pass"
        t = row["counters"]
        report[key] = dict(
            result=state,
            usage=result["usage"],
            seconds=row["seconds"],
            accepted=t["draft_accepted"],
            proposed=t["draft_tokens"],
            raw_sha=hashlib.sha256(text.encode()).hexdigest(),
            answer_sha=hashlib.sha256(answer.encode()).hexdigest(),
        )
        print(tag, key, state, flush=True)
    (path / "tasks.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    evaluate(sys.argv[1])
