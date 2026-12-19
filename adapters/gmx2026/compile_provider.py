"""Compile an out-of-tree adapter with the configured upstream include paths."""
import json
import shlex
import subprocess
import sys
from pathlib import Path

build = Path(sys.argv[1]).resolve()
rows = json.loads((build / "compile_commands.json").read_text())
row = next(r for r in rows if r["file"].endswith("/nnpot/nnpotforceprovider.cpp"))
# Only reuse include roots and definitions. Never run the compilation database as a shell script.
args = iter(shlex.split(row["command"])[1:])
flags = []
for arg in args:
    if arg in ("-I", "-isystem"):
        flags.extend([arg, next(args)])
    elif arg.startswith(("-D", "-I", "-isystem")):
        flags.append(arg)
src = Path(__file__).resolve().with_name("reference_provider.cpp")
out = build/"gmxjax-reference-provider.o"
subprocess.run(["g++", "-std=c++20", "-Wall", "-Wextra", "-O0", "-fPIC", *flags,
                "-I", str(src.parents[2]/"runtime/include"), "-c", str(src), "-o", str(out)],check=True,cwd=build)
print("Compiled",out)
