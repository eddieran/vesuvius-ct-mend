"""Build from an isolated context with only the runner and four verified upstream files."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

from . import IMAGE, binary_sha256, local_docker

SRC = {
    "upstream": ("ScrollPrize", "9adb258d71716921549a73e20a0c6a15cc195cf9",
                 "098cc3f740eb9da327713fb226d2ed8e5c61ebf0100f875e3db165b587b7e376",
                 "cd3e9812d0858eb04b46f1b2bbcb4a02f0a917bad30994c12c24695253dcc008"),
    "koiter": ("kingsgold", "2182494f6ac5222f10158f51f6797e8ea2388b5a",
               "edbd9fdba1acb6b39a5f3a7f17ba62fe0214b9992b16819f3db9b1c5237f02e3",
               "28b5d7af92556fc7b9194eba08fcfe6bf59ce4efad150ee93f6edbc72dbd987c"),
}


def build():
    docker = local_docker()
    with tempfile.TemporaryDirectory(prefix="vc-native-") as tmp:
        root = Path(tmp)
        for filename in ("runner.cpp", "Dockerfile"):
            shutil.copyfile(Path(__file__).with_name(filename), root / filename)
        for name, (user, commit, cpp, hpp) in SRC.items():
            for file, expected in [("src/InpaintSurface.cpp", cpp), ("include/vc/core/util/InpaintSurface.hpp", hpp)]:
                dst = root / name / file.split("/", 1)[1]
                dst.parent.mkdir(parents=True, exist_ok=True)
                url = f"https://raw.githubusercontent.com/{user}/villa/{commit}/volume-cartographer/core/{file}"
                subprocess.run(["curl", "-qfsSL", "--proto", "=https", "--proto-redir", "=https",
                                "--retry", "2", "--max-time", "60", "--max-filesize", "200000",
                                "-o", str(dst), url], check=True)
                if hashlib.sha256(dst.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Source checksum mismatch: {url}")
        subprocess.run([*docker, "build", "--tag", IMAGE, "."], cwd=tmp, check=True)
    print(f"{binary_sha256()}  {IMAGE}:/usr/local/bin/inpaint")


if __name__ == "__main__":
    build()
