#!/usr/bin/env python3
"""Check all frozen archive files against manifest_sha256.json (no divERGe required)."""
from pathlib import Path
import hashlib,json,sys
root=Path(__file__).resolve().parent
manifest=json.loads((root/'manifest_sha256.json').read_text())
fail=[]
for name,expected in sorted(manifest['files'].items()):
    p=root/name
    actual=hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else 'MISSING'
    if actual!=expected:fail.append(name)
    print(('FAIL' if actual!=expected else 'PASS'),name)
if fail:sys.exit('Archive manifest mismatch: '+', '.join(fail))
print('PACKAGE_SOURCE_AND_REFERENCE_HASHES_PASSED',len(manifest['files']))
