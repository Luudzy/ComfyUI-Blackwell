"""Set ComfyUI command line flags for scripts that import comfy directly.

comfy.cli_args ignores sys.argv until comfy.options.enable_args_parsing() is called (main.py does this), so
assigning sys.argv alone silently keeps every default. Call init_flags() before the first comfy import.
"""
import importlib
import sys

import comfy.options


def init_flags(*flags):
    comfy.options.enable_args_parsing()
    saved, sys.argv = sys.argv, [sys.argv[0], *flags]
    try:
        cli_args = importlib.import_module("comfy.cli_args")
    finally:
        sys.argv = saved
    return cli_args.args
