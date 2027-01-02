# Copyright 2026 Aurora Silicon
# SPDX-License-Identifier: MIT

"""Check dirty builds, Ninja dependencies and the runtime exclusions."""

import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

VULKAN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VULKAN))
import hk_compiler_id


class CompilerIdTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for tree in hk_compiler_id.TREES:
            (self.root / tree).mkdir(parents=True, exist_ok=True)
        self.output = self.root / 'id.h'
        self.depfile = self.root / 'id.d'
        self.generated = self.root / 'builtin_types.h'
        self.generated.write_bytes(b'one')

    def generate(self, target='aarch64'):
        hk_compiler_id.generate(self.root, str(self.output), self.depfile,
                                target, '--', self.generated)
        return self.output.read_bytes()

    def test_dirty_builds(self):
        base = self.generate()
        for name in ('queue', 'cmd_buffer', 'wsi', 'device_memory'):
            (self.root / f'src/aurora/vulkan/hk_{name}.c').write_bytes(b'runtime')
        self.assertEqual(self.generate(), base)
        self.assertNotEqual(self.generate('arm'), base)
        self.generated.write_bytes(b'two')
        self.assertNotEqual(self.generate(), base)
        self.generated.write_bytes(b'one')

        for name in ('aurora/compiler/agx_compile.c', 'compiler/nir/nir_serialize.c',
                     'compiler/spirv/spirv_to_nir.c', 'aurora/vulkan/hk_shader.h',
                     'aurora/vulkan/hk_nir_lower_descriptors.c',
                     'aurora/vulkan/hk_descriptor_set_layout.c',
                     'aurora/vulkan/hk_cmd_draw.c', 'aurora/vulkan/hk_cmd_buffer.h',
                     'aurora/vulkan/hk_physical_device.c',
                     'aurora/vulkan/hk_ray_tracing_pipeline.c', 'util/blob.c',
                     'vulkan/runtime/vk_pipeline_cache.c', 'vulkan/runtime/vk_shader.c'):
            path = self.root / 'src' / name
            path.write_bytes(b'one')
            first = self.generate()
            self.assertNotEqual(first, base, name)
            self.assertIn(str(path), self.depfile.read_text(), name)
            path.write_bytes(b'two')
            self.assertNotEqual(self.generate(), first, name)
            path.unlink()
        self.assertEqual(self.generate(), base)

    def test_reference_header(self):
        # Exact bytes from the original generator, including source ordering,
        # the target, generated input basename and length prefixes.
        (self.root / 'src/aurora/vulkan/meson.build').write_bytes(b'build')
        (self.root / 'src/aurora/compiler/agx_compile.c').write_bytes(b'compiler')
        self.assertEqual(self.generate(), (
            b'static const uint8_t hk_compiler_id[32] = { '
            b'0xed, 0x6e, 0x37, 0x79, 0xdb, 0x2a, 0xe6, 0xf4, '
            b'0x49, 0x81, 0x51, 0x9b, 0x18, 0x8e, 0x9a, 0xaf, '
            b'0xf5, 0x0a, 0xd6, 0x02, 0x3b, 0x35, 0xaa, 0x3f, '
            b'0xe3, 0xb0, 0xce, 0xaa, 0xbf, 0xef, 0x97, 0xd0 };\n'))

    def test_unchanged_outputs(self):
        expected = self.generate()
        for path in (self.output, self.depfile):
            os.utime(path, (100, 100))
        self.assertEqual(self.generate(), expected)
        for path in (self.output, self.depfile):
            self.assertEqual(path.stat().st_mtime, 100)

    def test_atomic_update(self):
        old = self.generate()
        self.generated.write_bytes(b'two')
        # Even a failed publication must leave the previous header usable.
        before = set(self.root.iterdir())
        with mock.patch('os.replace', side_effect=OSError), self.assertRaises(OSError):
            self.generate()
        self.assertEqual(set(self.root.iterdir()), before)
        self.assertEqual(self.output.read_bytes(), old)
        with self.output.open('rb') as reader:
            self.assertNotEqual(self.generate(), old)
            self.assertEqual(reader.read(), old)

    def test_compiler_id_consumer(self):
        # Also catch indirect users via shared headers or .c inclusion.
        root = VULKAN.parents[2]
        users = {b'hk_compiler_id.h': set(), b'hk_physical_device.c': set()}
        includes = re.compile(
            rb'^[ \t]*#[ \t]*include[ \t]*[<"](?:[^>"\n]*/)?'
            rb'(hk_compiler_id\.h|hk_physical_device\.c)[>"]', re.MULTILINE)
        # Skip comments, preserving quoted literals with comment markers.
        comments = re.compile(
            rb"""("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|//[^\n]*|/\*.*?\*/""",
            re.DOTALL)
        suffixes = {'.c', '.h', '.cc', '.cpp', '.cxx', '.hpp', '.inl', '.inc', '.cl'}
        for tree in (root / 'src', root / 'include'):
            for path in tree.rglob('*'):
                if path.suffix in suffixes and path.is_file():
                    data = path.read_bytes()
                    if not any(name in data for name in users):
                        continue
                    data = comments.sub(lambda match: match[1] or b' ', data)
                    for name in includes.findall(data):
                        users[name].add(path)
        self.assertEqual(users[b'hk_compiler_id.h'], {VULKAN / 'hk_physical_device.c'})
        self.assertEqual(users[b'hk_physical_device.c'],
                         {VULKAN / 'tests/test-hk-hints-cache.c'})

        build = (VULKAN / 'meson.build').read_text()
        # Count references regardless of indexing or a trailing comma. Ignore
        # strings (including target names), comments and the declaration.
        code = re.sub(r"'(?:\\.|[^'\\])*'|#[^\n]*", ' ', build)
        declaration = r'\bhk_compiler_id\s*=\s*custom_target\s*\('
        self.assertRegex(code, declaration)
        code = re.sub(declaration, 'custom_target(', code, count=1)
        helper = code.split('hk_physical_device = static_library(')[1].split('\n)')[0]
        dependency = re.compile(r'\bhk_compiler_id\b')
        self.assertRegex(helper, dependency)
        self.assertEqual(len(dependency.findall(code)), 1)

        library = build.split('libhk = static_library(')[1].split('\n)')[0]
        sources = build.split('hk_files = files(')[1].split(')')[0]
        self.assertNotIn("'hk_physical_device.c'", sources)
        self.assertIn("hk_physical_device.extract_objects('hk_physical_device.c')", library)
        self.assertIn('agx_opcodes_h', library)


if __name__ == '__main__':
    unittest.main()
