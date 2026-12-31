import subprocess as sp, shlex, difflib
from pathlib import Path

base = Path(__file__).resolve().parent
runtime = Path("artifacts/qwen4/runtime-dc").resolve()
build = runtime / "build"
lib = "bin/libllama.so.1.2.0"
commands = sp.check_output(["ninja", "-t", "commands", lib], cwd=build, text=True).splitlines()
link = shlex.split(commands[-1])[2:-2]
link[link.index(lib)] = str(base / "nonunified.so")
link = [a for a in link if not a.startswith("-Wl,--dependency-file")]
patch = ""
for stem in ["llama-batch"]:
    name = stem + ".cpp"
    src = runtime / "src/src" / name
    raw = src.read_text()
    idx = raw.index("{", raw.index("llama_ubatch llama_batch_allocr::split_equal(")) + 1
    text = (
        raw[:idx]
        + """
    if (n_keep_tail == 0 && get_n_tokens() > 32 && std::getenv("GLIMMER_ISOLATE")) {
        if (get_n_used() == 0) {
            std::fprintf(stderr, "GLIMMER_ISOLATE rows=%u\\n", get_n_tokens());
        }
        return split_seq(n_ubatch);
    }
"""
        + raw[idx:]
    )
    patch += "".join(
        difflib.unified_diff(
            raw.splitlines(True), text.splitlines(True), "a/src/" + name, "b/src/" + name
        )
    )
    (base / name).write_text(text)
    cmd = shlex.split(next(x for x in commands if x.endswith("/" + name)))
    obj = cmd[cmd.index("-o") + 1]
    new = str(base / (stem + ".o"))
    sp.run(cmd[: cmd.index("-MD")] + ["-c", str(base / name), "-o", new], cwd=build, check=True)
    link[link.index(obj)] = new
sp.run(link, cwd=build, check=True)
(base / "nonunified.patch").write_text(patch)
