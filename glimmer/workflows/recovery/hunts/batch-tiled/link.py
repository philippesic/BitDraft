import shlex, subprocess, shutil
from pathlib import Path

base = Path(__file__).resolve().parent
batch = base.parent / "batch"
verify = base.parent / "verify"
runtime = Path("artifacts/qwen4/runtime-dc").resolve()
build = runtime / "build"
lib = "bin/libggml-cuda.so.1.3.0"
obj = Path("ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir")
patch = base / "batch-tiled.patch"
patch.write_bytes(
    (batch / "glimmer-batch.patch").read_bytes() + (verify / "dc-tile.patch").read_bytes()
)
subprocess.run(["git", "apply", "--check", str(patch)], cwd=runtime / "src", check=True)
cmd = subprocess.check_output(["ninja", "-t", "commands", lib], cwd=build, text=True).splitlines()[
    -1
]
link = [a for a in shlex.split(cmd)[2:-2] if not a.startswith("-Wl,--dependency-file")]
link[link.index(lib)] = str(base / "libggml-cuda.so.1")
objects = [batch / "nonunified.so"]
for name in ["fattn.cu.o", "template-instances/fattn-vec-instance-f16-f16.cu.o", "mm.cu.o"]:
    path = obj / name
    source = verify / "stock" / path if name == "mm.cu.o" else batch / path.name
    link[link.index(str(path))] = str(source)
    objects.append(source)
shutil.copyfile(batch / "nonunified.so", base / "nonunified.so")
subprocess.run(link, cwd=build, check=True)
with (base / "hashes").open("w") as out:
    subprocess.run(
        [
            "sha256sum",
            *objects,
            base / "libggml-cuda.so.1",
            base / "nonunified.so",
            patch,
            build / "bin/llama-server",
        ],
        stdout=out,
        check=True,
    )
