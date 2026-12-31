import subprocess as sp, shlex, difflib, shutil
from pathlib import Path

base = Path(__file__).resolve().parent
runtime = Path("artifacts/qwen4/runtime-dc").resolve()
build = runtime / "build"
lib = "bin/libggml-cuda.so.1.3.0"
commands = sp.check_output(["ninja", "-t", "commands", lib], cwd=build, text=True).splitlines()
link = shlex.split(commands[-1])[2:-2]
link[link.index(lib)] = str(base / "libggml-cuda.so.1")
link = [a for a in link if not a.startswith("-Wl,--dependency-file")]
src = runtime / "src/ggml/src/ggml-cuda"
dest = base / "ggml-cuda"
shutil.copytree(src, dest, dirs_exist_ok=True)
patch = ""
for name, anchor, op in [
    ("fattn.cu", "        dc.fattn_vec_total", "vec"),
    ("fattn-common.cuh", "            dc.fattn_split_total", "split"),
]:
    raw = (src / name).read_text()
    idx = raw.rindex("Q->ne[3] == 1", 0, raw.index(anchor))
    text = raw[:idx] + raw[idx:].replace(
        "Q->ne[3] == 1", '(Q->ne[3] == 1 || std::getenv("GLIMMER_MULTI"))', 1
    )
    text = text.replace(
        anchor,
        """            if (Q->ne[3] > 1) {
                static const bool seen = (std::fprintf(stderr, "GLIMMER_MULTI OP nseq=%d\\n", int(Q->ne[3])), true);
                (void) seen;
            }
""".replace("OP", op)
        + anchor,
    )
    patch += "".join(
        difflib.unified_diff(
            raw.splitlines(True),
            text.splitlines(True),
            "a/ggml/src/ggml-cuda/" + name,
            "b/ggml/src/ggml-cuda/" + name,
        )
    )
    (dest / name).write_text(text)
(base / "multi.patch").write_text(patch)
for name in ["fattn.cu", "template-instances/fattn-vec-instance-f16-f16.cu"]:
    cmd = shlex.split(next(x for x in commands if " -c " + str(src / name) + " " in x))
    obj = cmd[cmd.index("-o") + 1]
    new = str(base / (Path(name).name + ".o"))
    sp.run(
        cmd[: cmd.index("-MD")] + ["-I" + str(src), "-x", "cu", "-c", str(dest / name), "-o", new],
        cwd=build,
        check=True,
    )
    link[link.index(obj)] = new
sp.run(link, cwd=build, check=True)
