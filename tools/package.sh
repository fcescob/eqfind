#!/bin/sh
# From the workspace root: sh tools/package.sh build [TARGET ...]
# EQFIND_BASE_URL=https://eqfind.pages.dev sh tools/package.sh package NEW_DIRECTORY
set -eu
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"

build() {
    # Cargo's encoded form also preserves spaces in checkout and registry paths.
    sep=$(printf '\037')
    flags="--remap-path-prefix=$HOME=/build"
    flags="$flags$sep--remap-path-prefix=${RUSTUP_HOME:-$HOME/.rustup}=/rust"
    flags="$flags$sep--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"
    flags="$flags$sep--remap-path-prefix=$(pwd -P)=/eqfind"
    flags="$flags$sep--remap-path-prefix=$CARGO_TARGET_DIR=/eqfind/target"
    case $1 in
        aarch64-apple-darwin|x86_64-apple-darwin) set -- "$1" --features accelerate ;;
        aarch64-unknown-linux-musl|x86_64-unknown-linux-musl)
            flags="$flags$sep-Clinker=rust-lld$sep-Clink-self-contained=yes$sep-Ctarget-feature=+crt-static" ;;
        *) printf 'Unsupported target: %s\n' "$1" >&2; exit 1 ;;
    esac
    CARGO_PROFILE_RELEASE_STRIP=symbols CARGO_ENCODED_RUSTFLAGS="$flags" \
        cargo build --locked --release --package eqfind-cli --bin eqfind --target "$@"
}

case ${1-}:$# in
    build:1|package:2)
        set -- "$@" aarch64-apple-darwin x86_64-apple-darwin aarch64-unknown-linux-musl x86_64-unknown-linux-musl ;;
    build:*) ;;
    *) echo 'Usage: sh tools/package.sh build [TARGET ...] | package NEW_DIRECTORY' >&2; exit 1 ;;
esac

action=$1
shift
if [ "$action" = build ]; then
    for target do build "$target"; done
    exit 0
fi

exec python3 - "$@" <<'PY'
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

out = Path(sys.argv[1])
targets = sys.argv[2:]
base = os.environ.get('EQFIND_BASE_URL', 'https://eqfind.pages.dev').rstrip('/')
if not re.fullmatch(r'https://[A-Za-z0-9.-]+(?::[0-9]+)?(?:/[A-Za-z0-9._~-]+)*', base):
    sys.exit('EQFIND_BASE_URL must be an HTTPS origin with an optional path prefix.')
metadata = json.loads(subprocess.check_output([
    'cargo', 'metadata', '--offline', '--locked', '--format-version', '1', '--features', 'eqfind-cli/accelerate',
    *[arg for target in targets for arg in ('--filter-platform', target)],
]))
packages = metadata['packages']
version = 'v' + next(p['version'] for p in packages if p['name'] == 'eqfind-cli')
release = f'{base}/{version}'

# Ship one verified notice file, including the project's bundled attributions.
notices = [f'EqFind {version}', Path('LICENSE').read_text(), Path('THIRD_PARTY_NOTICES.md').read_text()]
for path in sorted(Path('licenses').glob('*.txt')):
    text = path.read_text()
    if path.name == 'numpy-random.txt':  # Select the BSD alternative, not the NCSA contact block.
        text = text[text.index('# 3-Clause BSD License'):]
    notices.extend([str(path), text])

# Use Apache-2.0 where offered, otherwise MIT. Group identical crate notices.
crates = [p for p in packages if p['source']]
roots = {p['name']: Path(p['manifest_path']).parent for p in crates}
apache = roots['serde'] / 'LICENSE-APACHE'
licenses = {apache.read_text(): ['Rust standard library']}
for p in crates:
    root = Path(p['manifest_path']).parent
    name = p['name']
    if 'Apache-2.0' in p['license']:
        license_file = apache
    elif 'MIT' in p['license']:
        # Some archives declare MIT but ship no copyright block. Use the plain
        # MIT grant for those, without assigning another project's copyright.
        license_file = next((root / f for f in ('LICENSE-MIT', 'LICENSE', 'LICENSE.txt', 'LICENSE.md')
                             if (root / f).is_file()), roots['zmij'] / 'LICENSE-MIT')
    else:
        sys.exit(f'License review required: {name}')
    files = [license_file, *sorted(root.glob('COPYING.*')), *sorted(root.glob('NOTICE*'))]
    if 'Unicode-3.0' in p['license']:
        files.append(root / 'LICENSE-UNICODE')
    for path in files:
        licenses.setdefault(path.read_text(), []).append(f"{name} {p['version']}")
licenses[(roots['libm'] / 'LICENSE.txt').read_text()].append('musl libc')
for text, names in licenses.items():
    notices.extend([', '.join(names), text])

private = [os.fsencode(p) for p in (Path.home(), Path.cwd(), Path(os.environ['CARGO_TARGET_DIR']).resolve(),
                                   Path(os.environ.get('CARGO_HOME', Path.home() / '.cargo')).resolve())]
private.extend([b'/Users/', b'/.cargo/', b'/.worktrees/'])
# Require a mailbox name. Isolated @ bytes also occur in executable instructions.
contact = re.compile(rb'[\w.+-]@[a-zA-Z0-9.-]{1,63}\.[a-zA-Z]{2,}|(?<![a-zA-Z0-9.-])/home/')

def check(name, data):
    if any(fragment in data for fragment in private) or contact.search(data):
        sys.exit(f'Refusing to publish {name}: local path or contact information detected.')

if out.exists():
    sys.exit('Specify a new output directory.')
out.parent.mkdir(parents=True, exist_ok=True)
staging = TemporaryDirectory(dir=out.parent)
site = Path(staging.name) / 'site'
folder = site / version
folder.mkdir(parents=True)
sums = {}

def emit(name, data, compress=False):
    check(name, data)
    if compress:
        name += '.gz'
        data = gzip.compress(data, compresslevel=6, mtime=0)
    if base.endswith('.pages.dev') and len(data) > 25 * 1024**2:
        sys.exit(f'{name} exceeds the Pages file size limit.')
    (folder / name).write_bytes(data)
    sums[name] = hashlib.sha256(data).hexdigest()

emit('NOTICES.txt', '\n\n'.join(notices).encode())
for target in targets:
    name = f'eqfind-{target}'
    binary = (Path(os.environ['CARGO_TARGET_DIR']) / target / 'release/eqfind').read_bytes()
    arm = target.startswith('aarch64-')
    if target.endswith('-darwin'):
        valid = binary.startswith(b'\xcf\xfa\xed\xfe') and int.from_bytes(binary[4:8], 'little') == (0x100000c if arm else 0x1000007)
    else:
        valid = binary.startswith(b'\x7fELF\x02\x01') and int.from_bytes(binary[18:20], 'little') == (183 if arm else 62)
    if not valid:
        sys.exit(f'Wrong executable format for {target}.')
    emit(name, binary, compress=True)
(folder / 'SHA256SUMS').write_text(''.join(f'{digest}  {name}\n' for name, digest in sums.items()))
installer = re.sub(r'@([\w.-]+)@', lambda m: sums[m[1]], Path('tools/install.sh.in').read_text().replace('@release@', release))
check('install.sh', installer.encode())
(site / 'install.sh').write_text(installer)
site.rename(out)
print(f'Prepared {version} for {base} in {out}')
PY
