"""允许 `python -m vocalsep ...`（不装包也能用）。"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
