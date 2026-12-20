# SPDX-License-Identifier: MIT
"""Run with python3 .github/aurora/test_architecture.py."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import architecture as arch


class ArchitectureTest(unittest.TestCase):
    def check(self, code, baseline=None, path="compiler/test.c"):
        gates = list(arch.gates(path, code))
        counts = Counter(key for key, line in gates)
        with redirect_stdout(StringIO()) as log:
            status = arch.check(counts, Counter(baseline), dict(gates))
        return status, log.getvalue()

    def test_environment(self):
        for call in (
            'getenv("BRL_PERF_FAST")',
            'debug_get_bool_option("HK_FEATURE", false)',
            'debug_get_num_option(\n /* budget */ "AURORA_LIMIT", 0)',
            'debug_get_option("AGX_PERF_MODE", NULL)',
            'os_get_option("BOREALIS_ENABLE_NEW")',
            'DEBUG_GET_ONCE_BOOL_OPTION(fast, "BRL_FAST", false)',
            'std::getenv("BRL_" "PERF_FAST")',
        ):
            with self.subTest(call=call):
                self.assertEqual(self.check(call)[0], 1)

    def test_environment_budget_is_per_name_and_file(self):
        legacy = {"env compiler/test.c HK_FAST": 1}
        read = 'getenv("HK_FAST");'
        self.assertEqual(self.check(read, legacy)[0], 0)
        self.assertEqual(self.check(read * 2, legacy)[0], 1)
        self.assertEqual(self.check('getenv("HK_NEW")', legacy)[0], 1)
        self.assertEqual(self.check(read, legacy, "other.c")[0], 1)
        status, log = self.check("", legacy)
        self.assertEqual(status, 0)
        self.assertIn("Removed 1 legacy gates", log)

    def test_chip_gates(self):
        for expr in ("chip == AGX_CHIP_G17S", "AGX_CHIP_G17S != chip",
                     "chip >=\n /* note */ AGX_CHIP_G16G", "case AGX_CHIP_G17S:"):
            with self.subTest(expr=expr):
                self.assertEqual(self.check(expr)[0], 1)

    def test_chip_budget_is_per_file(self):
        legacy = {"chip compiler/test.c": 1}
        gate = "if (chip == AGX_CHIP_G17S) return;"
        self.assertEqual(self.check(gate, legacy)[0], 0)
        self.assertEqual(self.check(gate * 2, legacy)[0], 1)
        self.assertEqual(self.check(gate, legacy, "other.c")[0], 1)

    def test_hardware_definitions(self):
        case = "case AGX_CHIP_G17S: return AGX_ISA_AGX3;"
        self.assertEqual(self.check(case, path="lib/agx_chip.c")[0], 0)
        self.assertEqual(self.check(case, path="other/agx_chip.c")[0], 1)
        table = "{ .chip = AGX_CHIP_G17S, .feature = true },"
        self.assertEqual(self.check(table, path="vulkan/hk_physical_device.c")[0], 0)
        self.assertEqual(self.check('getenv("HK_NEW")', path="lib/agx_chip.c")[0], 1)

    def test_non_gates(self):
        code = """
        // getenv("HK_NO")
        /* case AGX_CHIP_G17S:
           debug_get_option("BRL_PERF_NO", NULL); */
        puts("chip == AGX_CHIP_G17S");
        const char *home = getenv("HOME");
        build_case(AGX_CHIP_G17S);
        check(feature(AGX_CHIP_G17S) == expected);
        mask = 1 << AGX_CHIP_G17S;
        """
        self.assertEqual(self.check(code)[0], 0)

    def test_dead_block_boundaries(self):
        body = "x();\n" * 100
        self.assertEqual(self.check("#if 0\n" + body + "#endif")[0], 0)
        self.assertEqual(self.check("#if 0\n" + body + "x();\n#endif")[0], 1)
        self.assertEqual(self.check("# if 0\n#ifdef X\n#endif\n" + body + "#endif")[0], 1)
        self.assertEqual(self.check("#if 0\n#else\n" + body * 2 + "#endif")[0], 0)
        self.assertEqual(self.check("/*\n#if 0\n" + body * 2 + "#endif\n*/")[0], 0)

    def test_summary(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as log:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                arch.scan(root)
            (root / "a.c").write_text("void\nwork(void)\n{\n   return;\n}\n")
            (root / "b.h").write_text("/* header */")
            (root / "data.bin").write_bytes(b"ignored")
            arch.scan(root)
        self.assertIn("2 source files, 6 physical lines", log.getvalue())
        self.assertIn("work", log.getvalue())

    def test_baseline_can_only_shrink(self):
        old = Counter({"chip a.c": 2, "env b.c HK_FAST": 1})
        with redirect_stdout(StringIO()):
            self.assertEqual(arch.check(Counter({"chip a.c": 1}), old), 0)
            self.assertEqual(arch.check(Counter({"chip a.c": 3}), old), 1)
            self.assertEqual(arch.check(Counter({"env b.c HK_NEW": 1}), old), 1)

    def test_baseline(self):
        baseline = json.loads(arch.BASELINE.read_text())
        self.assertEqual(list(baseline), sorted(baseline))
        for key, count in baseline.items():
            self.assertTrue(key.startswith(("env ", "chip ")))
            self.assertIs(type(count), int)
            self.assertGreater(count, 0)


if __name__ == "__main__":
    unittest.main()
