import os
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    build = root / "build-gui"
    compiler = root / "build" / "qt" / "Tools" / "mingw1310_64" / "bin"
    env = os.environ.copy()
    if compiler.is_dir():
        env["PATH"] = os.pathsep.join((str(compiler), env.get("PATH", os.defpath)))

    try:
        compilation = subprocess.run(
            ["cmake", "--build", str(build), "--config", "Release", "--target", "reactor_benchmark"],
            cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
    except FileNotFoundError:
        print("Ошибка сборки — CMake не найден в PATH.", file=sys.stderr)
        return 1
    if compilation.returncode:
        print("Ошибка сборки тестов.", file=sys.stderr, flush=True)
        sys.stderr.buffer.write(compilation.stdout)
        return compilation.returncode

    executable = "reactor_benchmark.exe" if os.name == "nt" else "reactor_benchmark"
    benchmark = build / "Release" / executable
    if not benchmark.is_file():
        benchmark = build / executable

    tests = subprocess.run(
        [
            str(benchmark),
            str(root / "data" / "reactor.sqlite"),
            str(root / "runs" / "models.txt"),
        ],
        cwd=root, env=env, capture_output=True, encoding="utf-8",
    )
    print(tests.stdout, end="")
    print(tests.stderr, end="", file=sys.stderr)
    return tests.returncode


if __name__ == "__main__":
    raise SystemExit(main())
