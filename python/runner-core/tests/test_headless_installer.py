"""Exercise installer control flow with local downloads and deterministic runtimes."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import io
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]


@unittest.skipUnless(os.name == 'posix', 'Unix installer')
class HeadlessInstallerTests(unittest.TestCase):
    PACKED = 'runner/native-ifeval/python-runtime/'

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.commands = self.root / 'commands'
        self.downloads = self.root / 'downloads'
        self.commands.mkdir()
        self.downloads.mkdir()
        self.env = dict(os.environ, PATH=str(self.commands) + os.pathsep + '/usr/bin:/bin',
                        INFERGRADE_VERSION='0.3.64', INFERGRADE_INSTALL_DIR=str(self.root / 'install'),
                        INFERGRADE_BIN_DIR=str(self.root / 'bin'),
                        INFERGRADE_RUNTIME_CACHE_DIR=str(self.root / 'runtime-cache'))
        (self.commands / 'python3').symlink_to(shutil.which('python3'))
        (self.commands / 'sha256sum').symlink_to(shutil.which('sha256sum'))
        for key in ('INFERGRADE_LLAMA_CPP_CLI', 'INFERGRADE_LLAMA_CPP_SERVER'):
            self.env.pop(key, None)
        self.write_executable(self.commands / 'uname', '#!/bin/sh\nif [ "$1" = -s ]; then echo Linux; else echo x86_64; fi\n')
        self.write_executable(self.commands / 'getconf', '#!/bin/sh\necho "glibc 2.35"\n')
        self.write_executable(self.commands / 'apt-get', '#!/bin/sh\nexit 99\n')
        self.write_executable(self.commands / 'dpkg-query', '#!/bin/sh\nprintf "install ok installed"\n')
        self.write_executable(self.commands / 'sudo', '#!/bin/sh\necho "asked for administrator rights: $*" >&2\nexit 1\n')  # never the real one
        self.write_executable(self.commands / 'curl', '#!/usr/bin/env python3\n'
            'import pathlib,shutil,sys\nargs=sys.argv[1:]\n'
            f'source=pathlib.Path({str(self.downloads)!r}) / args[args.index("-o")-1].split("/")[-1]\n'
            'shutil.copyfile(source,args[args.index("-o")+1])\n')
        files = {'runner/python/runner-core/src/infergrade/__init__.py': b'',
                 'runner/python/runner-core/src/infergrade/runtimes.py': (ROOT / 'python/runner-core/src/infergrade/runtimes.py').read_bytes()}
        files['bin/infergrade-runner'] = b'''#!/usr/bin/env python3
import json,os,pathlib
root=pathlib.Path(os.environ['INFERGRADE_RUNTIME_CACHE_DIR'])/'llama.cpp'
root.mkdir(parents=True,exist_ok=True)
binaries={}
for kind in ('cli','server'):
    path=root/('llama-'+kind)
    failure=kind=='server' and os.environ.get('INFERGRADE_TEST_SERVER_FAIL')=='1'
    path.write_text('#!/bin/sh\\necho "runtime test"\\nexit '+('1' if failure else '0')+'\\n')
    path.chmod(0o755)
    binaries[kind]=str(path)
selection={'runtime_id':'test', 'binaries':binaries}
(root/'selected_runtime.json').write_text(json.dumps(selection))
print(json.dumps({'selection':selection}))
'''
        # Stands in for the pinned Python in the package. It notes what it is started with, and leaves a file beside itself as Python does.
        files[self.PACKED + 'bin/python3'] = ('#!/bin/sh\necho "$0 $*" >> "$INFERGRADE_TEST_PYTHON_LOG"\n'
            'touch "$(dirname "$0")/../written-by-python"\nexec %s "$@"\n' % shlex.quote(sys.executable)).encode()
        files[self.PACKED + 'lib/standard-library.py'] = b''
        self.python_log = self.root / 'packed-python.txt'
        self.env['INFERGRADE_TEST_PYTHON_LOG'] = str(self.python_log)
        self.files = files
        self.write_archive()

    def write_archive(self):
        archive = self.downloads / 'infergrade-runner-0.3.64-linux-x86_64.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            for name, contents in self.files.items():
                info = tarfile.TarInfo(name)
                info.size = len(contents)
                info.mode = 0o755 if '/bin/' in '/' + name else 0o644
                tar.addfile(info, io.BytesIO(contents))
        self.archive = archive
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        (self.downloads / 'SHA256SUMS').write_text(f'{digest}  {archive.name}\n')

    @staticmethod
    def write_executable(path, body):
        path.write_text(body)
        path.chmod(0o755)

    def install(self):
        return subprocess.run(['bash', str(ROOT / 'scripts/install.sh')], env=self.env,
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)

    def built(self, archive=None):
        """A folder as scripts/package_headless_runner.py writes it, and a curl that only says what it was asked for."""
        bundle = self.root / 'built'
        bundle.mkdir()
        shutil.copyfile(archive or self.archive, bundle / self.archive.name)
        shutil.copyfile(ROOT / 'scripts/install.sh', bundle / 'install.sh')
        (bundle / 'SHA256SUMS.headless').write_text(''.join(
            '%s  %s\n' % (hashlib.sha256((bundle / name).read_bytes()).hexdigest(), name) for name in (self.archive.name, 'install.sh')))
        shutil.rmtree(self.downloads)  # nothing but the folder can answer for the package
        self.asked = self.root / 'asked-of-the-real-curl.txt'
        self.write_executable(self.commands / 'curl', '#!/bin/sh\necho "$@" >> %s\nexit 22\n' % self.asked)
        self.env.pop('INFERGRADE_VERSION')  # the folder says which version it holds
        return bundle

    def install_built(self, bundle):
        return subprocess.run(['bash', str(ROOT / 'scripts/install_built_headless.sh'), str(bundle)], env=self.env,
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)

    def test_a_package_built_here_is_installed_by_the_same_installer_with_its_checks(self):
        # This package's native CLI also fetches something of its own while it prepares the runtime, as the real one does.
        fetching = self.root / 'fetching.tar.gz'
        with tarfile.open(self.archive) as source, tarfile.open(fetching, 'w:gz') as tar:
            for member in source.getmembers():
                data = source.extractfile(member).read()
                if member.name == 'bin/infergrade-runner':
                    data = data.replace(b'import json,os,pathlib\n', b"import json,os,pathlib,subprocess\nsubprocess.run(['curl','--fail','https://example.invalid/runtime.tar','-o',os.devnull])\n")
                    member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
        bundle = self.built(fetching)
        result = self.install_built(bundle)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Installing InferGrade 0.3.64 from %s with its own install.sh. Not a release.' % bundle, result.stdout)
        command = self.root / 'bin/infergrade'
        self.assertTrue(command.is_symlink())
        digest = hashlib.sha256((bundle / self.archive.name).read_bytes()).hexdigest()
        self.assertEqual(command.resolve(), (self.root / 'install/releases' / ('0.3.64-' + digest) / 'bin/infergrade').resolve())
        # The package's two files came from the folder. Every other request went to the real curl, here one that only notes it.
        asked = self.asked.read_text().splitlines()
        self.assertTrue(asked and all('https://example.invalid/runtime.tar' in line for line in asked), asked)
        self.assertEqual(self.install_built(bundle).returncode, 0)
        self.assertNotIn('releases/download', self.asked.read_text())

    def test_a_built_package_that_was_changed_after_packing_is_not_installed(self):
        bundle = self.built()
        for name in (self.archive.name, 'install.sh'):
            with self.subTest(name=name):
                packed = (bundle / name).read_bytes()
                (bundle / name).write_bytes(packed + b'\n# changed\n')
                result = self.install_built(bundle)
                self.assertEqual(result.returncode, 1)
                self.assertIn(name + ' is not the file whose SHA-256 the packer recorded in SHA256SUMS.headless. Nothing was installed.', result.stderr)
                self.assertFalse((self.root / 'install').exists() or (self.root / 'bin').exists())
                (bundle / name).write_bytes(packed)
        (self.root / 'empty').mkdir()
        for folder, why in ((self.root / 'empty', 'Expected exactly one'), (self.root / 'no-such-folder', 'usage:')):
            result = self.install_built(folder)
            self.assertEqual(result.returncode, 2)
            self.assertIn(why, result.stderr)
        self.assertFalse(self.asked.exists())  # nothing was fetched for a package that is refused

    def test_an_installed_package_of_these_files_runs_the_capability_index_command_without_a_checkout(self):
        if not (ROOT / '.git').exists() or shutil.which('git') is None:
            self.skipTest('not a checkout with git')
        # As the packer does, the committed files, here the three folders an installed Runner reads. The native CLI and the packed Python are the stand-ins of setUp.
        tracked = subprocess.run(['git', '-C', str(ROOT), 'archive', 'HEAD', 'python/runner-core/src', 'schemas', 'runtime'], stdout=subprocess.PIPE, check=True).stdout
        archive = self.root / 'whole.tar.gz'
        with tarfile.open(self.archive) as stand_in, tarfile.open(fileobj=io.BytesIO(tracked)) as source, tarfile.open(archive, 'w:gz') as tar:
            for name in ('bin/infergrade-runner', self.PACKED + 'bin/python3'):
                member = stand_in.getmember(name)
                tar.addfile(member, stand_in.extractfile(member))
            for member in source.getmembers():
                if member.isfile():
                    data = source.extractfile(member).read()
                    member.name = 'runner/' + member.name
                    tar.addfile(member, io.BytesIO(data))
        result = self.install_built(self.built(archive))
        self.assertEqual(result.returncode, 0, result.stderr)
        release, = (self.root / 'install/releases').iterdir()
        launcher = (release / 'bin/infergrade').read_text()
        for line in ('export INFERGRADE_RUNNER_ROOT=' + str(release / 'runner'), 'export PYTHONPATH=' + str(release / 'runner/python/runner-core/src')):
            self.assertIn(line + '\n', launcher)
        elsewhere = self.root / 'no checkout here'
        elsewhere.mkdir()
        clean = {'PATH': '/usr/bin:/bin', 'HOME': str(elsewhere), 'INFERGRADE_HARNESS_CACHE_DIR': str(self.root / 'harness')}  # no PYTHONPATH, no Runner root

        def run(*words):
            return subprocess.run([str(self.root / 'bin/infergrade'), *words], env=clean, cwd=elsewhere, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)

        described = run('capability-index', 'describe')
        self.assertEqual(described.returncode, 0, described.stderr)
        self.assertRegex(described.stdout.splitlines()[0], r'^Capability index v[0-9.]+, capability-index-v[0-9.]+ \(released\)$')
        self.assertIn('usage: infergrade capability-index run', run('capability-index', 'run', '--help').stdout)
        # What a report of this install would say of itself, asked of the install's own Python as its launcher starts it.
        probe = ('import sys, infergrade\nfrom infergrade import capability_index as index, capability_index_files as files\n'
                 'print(index.__file__); print(index.ROOT); print(index.commit()); print(files.missing()); print(infergrade.__version__)')
        said = subprocess.run([str(release / 'python-env/bin/python'), '-c', probe], cwd=elsewhere, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120,
                              env=dict(clean, INFERGRADE_RUNNER_ROOT=str(release / 'runner'), PYTHONPATH=str(release / 'runner/python/runner-core/src')))
        self.assertEqual(said.returncode, 0, said.stderr)
        module, root, commit, missing, version = said.stdout.splitlines()
        self.assertEqual((Path(module).resolve(), Path(root).resolve()), ((release / 'runner/python/runner-core/src/infergrade/capability_index.py').resolve(), (release / 'runner').resolve()))
        self.assertEqual((commit, missing), ('v' + version, '[]'))  # its version, where a checkout says its commit, and every file the run reads
        self.assertNotIn(str(ROOT), said.stdout)

    def test_install_and_repeat_prepare_runtime_and_expose_exact_pair_command(self):
        first = self.install()
        self.assertEqual(first.returncode, 0, first.stderr)
        command = self.root / 'bin/infergrade'
        self.assertTrue(command.is_symlink())
        target = command.resolve()
        self.assertIn(str(command) + ' pair --start', first.stdout)
        second = self.install()
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(command.resolve(), target)
        self.assertNotIn('First-start setup may download', second.stdout)

    def test_the_runner_gets_the_python_of_the_package_and_not_the_distributions(self):
        # Ubuntu 22.04: python3 is 3.10 and cannot make environments, because python3-venv is not there. Nothing asks for that package.
        (self.commands / 'python3').unlink()
        self.write_executable(self.commands / 'python3', '#!/bin/sh\n'
            'if [ "$1" = -m ] && [ "$2" = venv ]; then echo "ensurepip is not available" >&2; exit 1; fi\nexec %s "$@"\n' % shlex.quote(sys.executable))
        self.write_executable(self.commands / 'dpkg-query', '#!/bin/sh\nif [ "$3" = python3-venv ]; then exit 1; fi\nprintf "install ok installed"\n')
        for attempt in ('install', 'repeat'):
            with self.subTest(attempt=attempt):
                result = self.install()
                self.assertEqual(result.returncode, 0, result.stderr)
                release, = (self.root / 'install/releases').iterdir()
                started = self.python_log.read_text().splitlines()
                self.assertEqual(started[-1], '%s -m venv --without-pip %s' % (release / 'python-runtime/bin/python3', release / 'python-env'))
                self.assertIn('exec %s -m infergrade.cli' % (release / 'python-env/bin/python'), (release / 'bin/infergrade').read_text())
                # The copy may change. The sealed bundle that it came from refuses to grade with one file more.
                self.assertTrue((release / 'python-runtime/written-by-python').is_file())
                packed = release / self.PACKED
                self.assertEqual(sorted(path.relative_to(packed).as_posix() for path in packed.rglob('*') if path.is_file()),
                                 ['bin/python3', 'lib/standard-library.py'])
                self.assertEqual(list((self.root / 'install').glob('.install-*')), [])

    def test_on_ubuntu_22_the_benchmark_tools_accept_the_python_that_runs_runner(self):
        from infergrade import capability_index as index, public_harness as lane

        def python(version):
            # Says that it is this version, and so does the environment that it makes. It runs everything else with the Python of this test.
            return ('#!/bin/sh\nif [ "$1 $2" = "-m venv" ]; then for folder; do :; done; mkdir -p "$folder/bin"; exec cp "$0" "$folder/bin/python"; fi\n'
                    'case "$*" in *"print(*sys.version_info[:2])"*) echo "%s"; exit 0;; esac\nexec %s "$@"\n' % (version, shlex.quote(sys.executable)))

        (self.commands / 'python3').unlink()
        self.write_executable(self.commands / 'python3', python('3 10'))
        self.files[self.PACKED + 'bin/python3'] = python('3 12').encode()
        self.write_archive()
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        started = [line for line in (self.root / 'bin/infergrade').read_text().splitlines() if line.startswith('exec ')]
        own = shlex.split(started[0])[1]
        with mock.patch.dict(os.environ, {'PATH': str(self.commands)}), mock.patch.object(lane.sys, 'executable', own):
            os.environ.pop('APPIMAGE', None)
            self.assertIsNone(index.harness_python_problem({'evalscope', 'inspect'}, None, self.root / 'harness'))
            self.assertEqual(lane._python_for({'python_min': [3, 11], 'python_max': [3, 13]}, None), own)

    def test_an_install_that_used_the_distributions_python_gets_the_packed_one(self):
        self.assertEqual(self.install().returncode, 0)
        release, = (self.root / 'install/releases').iterdir()
        # As the installer left it before: an environment called venv, from the distribution's Python.
        for name in ('python-runtime', 'python-env'):
            shutil.rmtree(release / name, ignore_errors=True)
        subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(release / 'venv')], check=True)
        (release / 'bin/infergrade').write_text('#!/bin/sh\nexec %s "$@"\n' % (release / 'venv/bin/python'))
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(release / 'python-env/bin/python'), (release / 'bin/infergrade').read_text())
        self.assertTrue((release / 'venv/bin/python').exists())  # a listener that is still running keeps its Python

    def test_a_package_without_a_python_is_refused_and_keeps_the_previous_command(self):
        command = self.root / 'bin/infergrade'
        command.parent.mkdir()
        self.write_executable(command, '#!/bin/sh\necho old-working-runner\n')
        self.files = {name: data for name, data in self.files.items() if not name.startswith(self.PACKED)}
        self.write_archive()
        result = self.install()
        self.assertEqual(result.returncode, 1)
        self.assertIn('Release 0.3.64 has no Python of its own. Install it with its own installer: '
                      'https://github.com/bfogels/infergrade-runner/releases/download/v0.3.64/install.sh', result.stderr)
        self.assertIn('old-working-runner', command.read_text())
        self.assertFalse((self.root / 'runtime-cache').exists())

    def test_checksum_failure_preserves_existing_command(self):
        command = self.root / 'bin/infergrade'
        command.parent.mkdir()
        self.write_executable(command, '#!/bin/sh\necho old-working-runner\n')
        self.archive.write_bytes(self.archive.read_bytes() + b'tampered')
        result = self.install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('checksum', result.stderr)
        self.assertIn('old-working-runner', command.read_text())

    def test_runtime_failure_does_not_expose_new_command(self):
        self.env['INFERGRADE_TEST_SERVER_FAIL'] = '1'
        result = self.install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('could not start', result.stderr)
        self.assertFalse((self.root / 'bin/infergrade').exists())

    def test_command_directory_failure_preserves_previous_command(self):
        command = self.root / 'bin/infergrade'
        command.parent.mkdir()
        self.write_executable(command, '#!/bin/sh\necho old-working-runner\n')
        (command.parent / 'infergrade-runner').mkdir()
        result = self.install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('command directory', result.stderr)
        self.assertIn('old-working-runner', command.read_text())
        self.assertFalse((self.root / 'runtime-cache').exists())

    def test_install_supplies_missing_distribution_dependency(self):
        self.write_executable(self.commands / 'dpkg-query', '#!/bin/sh\n'
            'if [ "$3" = libgomp1 ]; then exit 1; fi\nprintf "install ok installed"\n')
        self.write_executable(self.commands / 'sudo', '#!/bin/sh\nexec "$@"\n')
        log = self.root / 'apt-arguments.txt'
        self.write_executable(self.commands / 'apt-get', '#!/usr/bin/env python3\n'
            'import pathlib,sys\n'
            f'with pathlib.Path({str(log)!r}).open("a") as handle: handle.write(" ".join(sys.argv[1:])+"\\n")\n')
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = log.read_text().splitlines()
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0].endswith('update'))
        self.assertTrue(calls[1].endswith('install -y --no-install-recommends libgomp1'))

    def test_old_glibc_rejected_before_application_or_runtime_download(self):
        self.write_executable(self.commands / 'getconf', '#!/bin/sh\necho "glibc 2.31"\n')
        self.archive.unlink()
        result = self.install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('requires glibc 2.35', result.stderr)
        self.assertFalse((self.root / 'runtime-cache').exists())
