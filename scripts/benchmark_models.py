"""Wrapper CLI em scripts/ para o benchmark unificado de modelos."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trabalho import main  # noqa: E402

if __name__ == "__main__":
    main()
