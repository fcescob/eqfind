"""Build the same shared library for Python and C. No Python ABI dependency."""

import os
from pathlib import Path
import subprocess
import sysconfig

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class EqFindWheel(BuildHookInterface):
    def initialize(self, version, build_data):
        root = Path(self.root)
        env = os.environ.copy()
        target = env.get('EQFIND_WHEEL_TARGET')
        if target is None:
            info = subprocess.check_output(['rustc', '-vV'], text=True)
            target = next(line.split()[1] for line in info.splitlines() if line.startswith('host:'))
        arch = target.split('-')[0]
        if arch not in ('aarch64', 'x86_64'):
            raise ValueError(f'Unsupported architecture: {arch}')

        cargo = ['cargo', 'build', '--target', target]
        if target.endswith('-apple-darwin'):
            name = 'libeqfind_c.dylib'
            platform = 'macosx_11_0_' + ('arm64' if arch == 'aarch64' else arch)
            env['MACOSX_DEPLOYMENT_TARGET'] = '11.0'
            cargo.extend(['--features', 'accelerate'])
        elif '-linux-' in target:
            name = 'libeqfind_c.so'
            platform = sysconfig.get_platform().replace('-', '_')
            if 'EQFIND_WHEEL_TARGET' in env:
                if target != f'{arch}-unknown-linux-gnu':
                    raise ValueError(f'Unsupported cross target: {target}')
                cargo = ['cargo', 'zigbuild', '--target', target + '.2.17']
                platform = 'manylinux_2_17_' + arch
        else:
            raise ValueError(f'Unsupported target: {target}')

        output = Path(env.get('CARGO_TARGET_DIR', root / 'target')).resolve()
        env['CARGO_ENCODED_RUSTFLAGS'] = '\x1f'.join(f'--remap-path-prefix={path}={prefix}' for path, prefix in (
            (Path.home(), '/build'), (env.get('CARGO_HOME', Path.home() / '.cargo'), '/cargo'),
            (root, '/eqfind'), (output, '/eqfind/target')))
        subprocess.run([*cargo, '--locked', '--profile', 'ffi', '-p', 'eqfind-capi'], cwd=root, env=env, check=True)
        native = output / target / 'ffi' / name
        build_data['pure_python'] = False
        build_data['tag'] = 'py3-none-' + platform
        build_data['force_include'][str(native)] = 'eqfind/' + name
        if 'EQFIND_NOTICES' in env:
            build_data['force_include'][env['EQFIND_NOTICES']] = 'eqfind/NOTICES.txt'
