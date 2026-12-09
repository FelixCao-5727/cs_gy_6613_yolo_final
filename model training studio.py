"""Start the local Training Studio and open it in the default browser."""

from pathlib import Path
import subprocess


if __name__ == "__main__":
    try:
        studio = subprocess.run(
            ["uv", "run", "--locked", "python", "-m", "traffic_signs", "studio", "--open-browser"],
            cwd=Path(__file__).resolve().parent,
        )
    except FileNotFoundError:
        raise SystemExit("Training Studio requires uv on your PATH. See the setup steps in README.md.") from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    raise SystemExit(studio.returncode)
