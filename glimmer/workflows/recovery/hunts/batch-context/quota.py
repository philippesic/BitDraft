import ast, sys, subprocess


def check():
    quota = ast.literal_eval(
        subprocess.check_output(
            ["python3", "artifacts/recovery/astra_remaining.py"], text=True, timeout=20
        )
    )
    print("Astra", quota, flush=True)
    if quota["primary"] < 10:
        sys.exit("Quota handoff")


if __name__ == "__main__":
    check()
