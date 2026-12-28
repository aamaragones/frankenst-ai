"""Verify the exact distribution pair before uploading to PyPI."""

import re
import sys
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path


def verify(version: str) -> None:
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Expected a numeric release tag")
    root = Path("dist")
    wheel = root / f"frankstate-{version}-py3-none-any.whl"
    sdist = root / f"frankstate-{version}.tar.gz"
    if set(root.glob("[!.]*")) != {wheel, sdist}:
        raise ValueError("Unexpected release artifacts")
    with zipfile.ZipFile(wheel) as binary, tarfile.open(sdist) as source:
        info = source.extractfile(f"frankstate-{version}/PKG-INFO")
        if info is None:
            raise ValueError("Missing PKG-INFO")
        for raw in (
            info.read(),
            binary.read(f"frankstate-{version}.dist-info/METADATA"),
        ):
            meta = BytesParser().parsebytes(raw)
            if meta["Name"] != "frankstate" or meta["Version"] != version:
                raise ValueError("Distribution metadata does not match release")


if __name__ == "__main__":
    verify(sys.argv[1])
