"""Run only in the isolated interpreter. Never add the inspected directory to sys.path."""
import json
import platform
import sys
import sysconfig
from importlib.util import find_spec
from pathlib import Path


def probe():
    prefix = Path(sys.executable).parent.parent
    overrides = {"base": str(prefix), "platbase": str(prefix)} if (prefix / "pyvenv.cfg").is_file() else {}
    paths = sysconfig.get_paths(vars=overrides)
    # -S disables sitecustomize, user sites and executable .pth files.
    libraries = sorted({paths["purelib"], paths["platlib"]})
    sys.path.extend(libraries)
    data = {"python": platform.python_version(), "interpreter": sys.executable,
            "libraries": libraries, "pytorch": None, "cuda": None, "mps": None, "errors": {}}
    # Restrict lookups to top-level identifiers to avoid importing a parent package.
    data["modules"] = {name: find_spec(name) is not None for name in sys.argv[1:] if name.isidentifier()}
    try:
        if find_spec("torch") is None:
            data["pytorch"] = False
            data["errors"]["backends"] = "torch not found in isolated interpreter"
            return data
        import torch
        data["pytorch"] = True
        data["version"] = str(torch.__version__)
    except Exception as exc:
        data["errors"]["pytorch"] = type(exc).__name__
        return data
    for key, test in (("cuda", lambda: torch.cuda.is_available()),
                      ("mps", lambda: torch.backends.mps.is_available())):
        try:
            data[key] = bool(test())
        except Exception as exc:
            data["errors"][key] = type(exc).__name__
    return data


if __name__ == "__main__":
    print(json.dumps(probe()))
