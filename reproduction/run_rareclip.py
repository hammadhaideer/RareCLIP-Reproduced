"""Thin launcher around the authors' unmodified test.py.

One compatibility shim, outside the authors' files, that does not touch the method or the metrics:
rareclip.py / rareclip_d.py load the checkpoint with `map_location=lambda storage, loc: storage.cuda(<torch.device>)`,
which raises a TypeError on torch >= 2.x (it worked on the authors' torch 1.13). Here a callable map_location is
replaced by 'cpu'; load_state_dict then copies the values into the (already CUDA) parameters, which is equivalent.

usage: python reproduction/run_rareclip.py --code <authors code dir> -- <arguments passed to test.py>
"""
import argparse, os, runpy, sys

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("rest", nargs=argparse.REMAINDER)
a = ap.parse_args()
rest = [x for x in a.rest if x != "--"]
code = os.path.abspath(a.code)
os.chdir(code)
sys.path.insert(0, code)

import torch
_orig_load = torch.load
def _load(*args, **kwargs):
    if callable(kwargs.get("map_location")):
        kwargs["map_location"] = "cpu"
    return _orig_load(*args, **kwargs)
torch.load = _load

sys.argv = ["test.py"] + rest
runpy.run_path(os.path.join(code, "test.py"), run_name="__main__")
