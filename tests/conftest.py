"""Load the extension with the same package semantics as ComfyUI, on CPU."""
import importlib.util
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
if "COMFY_ROOT" in os.environ:
    sys.path.insert(0, os.environ["COMFY_ROOT"])
elif (ROOT.parents[1] / "comfy").is_dir():
    sys.path.insert(0, str(ROOT.parents[1]))

try:
    from comfy.cli_args import args
except ImportError:
    pass
else:
    args.cpu = True

spec = importlib.util.spec_from_file_location("longcat_plugin", ROOT / "__init__.py")
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
