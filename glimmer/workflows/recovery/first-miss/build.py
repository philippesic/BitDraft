import os, shlex, subprocess
from pathlib import Path

D = Path(__file__).resolve().parent
B = D.parent / "integrated/build"
os.environ["TMPDIR"] = str(D)


def commands(target):
    return [
        shlex.split(line)
        for line in subprocess.check_output(
            ["ninja", "-C", B, "-t", "commands", "bin/" + target], text=True
        ).splitlines()
    ]


def run(cmd):
    print(shlex.join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, cwd=D)


def trace():
    source = (B.parent / "src/common/speculative.cpp").read_text()
    idx = source.index(
        "            if (result.size() < (size_t) params.n_min)",
        source.index("struct common_speculative_impl_draft_dflash2 final"),
    )
    (D / "speculative.cpp").write_text(source[:idx] + (D / "trace.inc").read_text() + source[idx:])
    lines = commands("libllama-common.so")
    compile, link = [
        v for v in lines if "common/CMakeFiles/llama-common.dir/speculative.cpp.o" in v
    ]
    run(compile[: compile.index("-MD")] + ["-o", "speculative.o", "-c", "speculative.cpp"])
    args = link[2:-2]
    args = [a for a in args if not a.startswith("-Wl,--dependency-file=")]
    args[args.index("-o") + 1] = "libllama-common.so.1"
    run(
        [
            ("speculative.o" if a.endswith("/speculative.cpp.o") else B / a)
            if a.startswith(("common/", "vendor/", "bin/"))
            else a
            for a in args
        ]
    )


def activation():
    (cmd,) = [
        v
        for v in commands("libggml-cuda.so")
        if "-c" in v and any(a.endswith("/w1a1.cu") for a in v)
    ]
    run(
        cmd[: cmd.index("-MD")]
        + [
            "-I" + str(B.parent / "src/ggml/src/ggml-cuda"),
            "-shared",
            "-cudart=shared",
            "act.cu",
            "-L" + str(B / "bin"),
            "-lggml-base",
            "-Xlinker",
            "-rpath",
            "-Xlinker",
            "/usr/local/cuda-13.1/targets/x86_64-linux/lib",
            "-o",
            "act.so",
        ]
    )


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        {"trace": trace, "activation": activation}[arg]()
