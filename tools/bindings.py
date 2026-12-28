# /// script
# requires-python = "==3.12.*"
# dependencies = ["build>=1.2,<2", "hatchling>=1.27,<2", "cargo-zigbuild==0.25.1", "ziglang==0.14.1"]
# ///
"""Build native bindings on macOS and add them to a fresh CLI package directory.

    uv run tools/bindings.py target/public

Requires the Rust standard libraries for both Darwin and both GNU/Linux targets.
"""

import argparse
import hashlib
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import tomllib
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ('aarch64-apple-darwin', 'x86_64-apple-darwin', 'aarch64-unknown-linux-gnu', 'x86_64-unknown-linux-gnu')


def bundle(wheel, target, out):
    """Export the actual wheel library and header, without a second compilation."""
    library = 'libeqfind_c.dylib' if target.endswith('darwin') else 'libeqfind_c.so'
    required = {'eqfind/' + name for name in (library, 'include/eqfind.h', 'NOTICES.txt')}
    with ZipFile(wheel) as package, tarfile.open(out, 'w:gz', compresslevel=6) as archive:
        if not required.issubset(package.namelist()):
            raise ValueError(f'Incomplete native package: {wheel.name}')
        for entry in package.namelist():
            data = package.read(entry)
            if any(path in data for path in (os.fsencode(Path.home()), os.fsencode(ROOT), b'/Users/', b'/.cargo/')):
                raise ValueError(f'Local path in {entry}')
            if entry not in required:
                continue
            info = tarfile.TarInfo(entry)
            info.size = len(data)
            info.mode = 0o755 if entry == 'eqfind/' + library else 0o644
            archive.addfile(info, BytesIO(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--wheels', type=Path, help='assemble wheels already built on the target systems')
    args = parser.parse_args()
    root = args.out.resolve()
    version = tomllib.loads((ROOT/'pyproject.toml').read_text())['project']['version']
    folder = root / ('v' + version)
    notices = folder / 'NOTICES.txt'
    manifest = folder / 'SHA256SUMS'
    if not notices.is_file() or not manifest.is_file():
        parser.error('Package the CLI first for the license notices and checksums.')
    wheel_dir = root / 'simple' / 'eqfind'
    wheel_dir.mkdir(parents=True, exist_ok=True)
    platforms = ('macosx_11_0_arm64', 'macosx_11_0_x86_64', 'manylinux_2_17_aarch64', 'manylinux_2_17_x86_64')
    sums = []
    for target, platform in zip(TARGETS, platforms, strict=True):
        with TemporaryDirectory(dir=wheel_dir) as tmp:
            wheel = Path(tmp) / f'eqfind-{version}-py3-none-{platform}.whl'
            if args.wheels:
                shutil.copyfile(args.wheels / wheel.name, wheel)
            else:
                subprocess.run([sys.executable, '-m', 'build', '--no-isolation', '--wheel', '--outdir', tmp],
                               cwd=ROOT, check=True, env=os.environ | {'EQFIND_WHEEL_TARGET': target, 'EQFIND_NOTICES': str(notices)})
            with ZipFile(wheel) as package:
                for entry, source in [('eqfind/NOTICES.txt', notices), ('eqfind/include/eqfind.h', ROOT/'include/eqfind.h'),
                                      ('eqfind/__init__.py', ROOT/'python/eqfind/__init__.py')]:
                    if package.read(entry) != source.read_bytes():
                        raise ValueError(f'{wheel.name}: mismatched {entry}')
            c_package = folder / f'eqfind-c-{target}.tar.gz'
            bundle(wheel, target, c_package)
            if max(wheel.stat().st_size, c_package.stat().st_size) >= 25*1024**2:
                raise ValueError(f'{target} exceeds static host limit')
            with c_package.open('rb') as f:
                sums.append(f'{hashlib.file_digest(f, "sha256").hexdigest()}  {c_package.name}\n')
            wheel.replace(wheel_dir / wheel.name)
    (root/'simple/index.html').write_text('<!doctype html><title>EqFind</title><a href="eqfind/">eqfind</a>\n')
    links = []
    for wheel in sorted(wheel_dir.glob('eqfind-*.whl')):
        with wheel.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        links.append(f'<a href="{wheel.name}#sha256={digest}" data-requires-python="&gt;=3.10">{wheel.name}</a><br>')
    (wheel_dir/'index.html').write_text('<!doctype html><title>EqFind wheels</title>\n' + '\n'.join(links) + '\n')
    existing = [line for line in manifest.read_text().splitlines(True) if '  eqfind-c-' not in line]
    manifest.write_text(''.join(existing + sums))


if __name__ == '__main__':
    main()
