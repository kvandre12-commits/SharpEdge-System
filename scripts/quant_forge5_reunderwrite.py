#!/usr/bin/env python3
"""QUANT FORGE V driver — re-underwrite a research package as of a date.

Thin CLI over cockpit.qf5.run_reunderwrite (the engine). All logic,
phases and doctrine live in the engine; this file only pins sys.path
the QF-IV way and forwards argv. See cockpit/qf5/README.md.

  python3 scripts/quant_forge5_reunderwrite.py --package <pack_root> \
      --as-of 2026-12-27 --out outputs/quant-forge5 [--allow-live-lake]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cockpit.qf5.run_reunderwrite import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
