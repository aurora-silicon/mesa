# SPDX-License-Identifier: MIT
"""Check the batch kernels produced by a system asahi_clc before linking."""

from pathlib import Path
import re
import subprocess
import sys
import tempfile


# The batch draw path needs these kernels on every target. AGX3 prewarms them
# at device creation. Older compilers emit the enums from the input SPIR-V
# but leave holes in some target tables.
BATCH_KERNELS = {
    'LIBAGX_GS_SETUP_INDIRECT_BATCH',
    'LIBAGX_PREFIX_SUM_TESS_BATCH',
    'LIBAGX_TESS_SETUP_INDIRECT_BATCH',
}


def check_tables(header, source):
    table = r'\*(libagx_\w+)\[LIBAGX_NUM_PROGRAMS\]'
    targets = re.findall(table, header.read_text(encoding='utf-8'))
    tables = dict(re.findall(table + r'\s*=\s*\{([^}]*)\}',
                             source.read_text(encoding='utf-8')))
    if not targets:
        sys.exit('asahi_clc generated no libagx program tables')

    errors = []
    for target in targets:
        entries = re.findall(r'\[(LIBAGX_\w+)\]\s*=\s*libagx_\w+',
                             tables.get(target, ''))
        missing = BATCH_KERNELS.difference(entries)
        if missing:
            errors.append(f"{target} missing {', '.join(sorted(missing))}")
    if errors:
        sys.exit('\n'.join(errors) + '\nRebuild asahi_clc from this Mesa tree '
                 'and check --native-file.')


if __name__ == '__main__':
    # Only publish the outputs to Ninja after validating the generated pair.
    *compiler, spv, out_h, out_c = sys.argv[1:]
    with tempfile.TemporaryDirectory(dir=Path(out_h).parent) as tmp:
        header = Path(tmp) / Path(out_h).name
        source = Path(tmp) / Path(out_c).name
        result = subprocess.run([*compiler, spv, header, source])
        if result.returncode:
            sys.exit(result.returncode)
        check_tables(header, source)
        header.replace(out_h)
        source.replace(out_c)
