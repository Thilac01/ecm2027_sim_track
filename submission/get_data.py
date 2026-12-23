"""Optional reproducibility helper. Fetch only the listed public HDF5 sources."""

import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

root = "https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data/resolve/main/"
for key, item in json.loads(
    Path(__file__).with_name("episodes.json").read_text()
).items():
    out = Path("ep" + key + ".h5")
    if out.exists():
        print("Already present", out)
        continue
    print("Downloading", item["path"], flush=True)
    with tempfile.TemporaryFile() as tmp:
        with urllib.request.urlopen(root + item["path"], timeout=180) as response:
            shutil.copyfileobj(response, tmp)
        tmp.seek(0)
        if hashlib.file_digest(tmp, "sha256").hexdigest() != item["sha256"]:
            raise ValueError("Archive failed SHA-256 verification")
        tmp.seek(0)
        with tarfile.open(fileobj=tmp, mode="r:gz") as tf:
            m = next(
                m for m in tf if m.isfile() and m.name.endswith("/galbot_success.hdf5")
            )
            with tf.extractfile(m) as file, out.with_suffix(".part").open("wb") as dest:
                shutil.copyfileobj(file, dest)
            out.with_suffix(".part").replace(out)
