#!/usr/bin/env python3
"""Buat hash password untuk secrets.toml.

Pemakaian:
  python scripts/buat_hash.py            (password diminta secara tersembunyi)
  python scripts/buat_hash.py "rahasia"  (langsung, hindari jika terekam di riwayat shell)
"""
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from security import make_password_hash  # noqa: E402

if len(sys.argv) > 1:
    pwd = sys.argv[1]
else:
    pwd = getpass.getpass("Password baru: ")
    if pwd != getpass.getpass("Ulangi password: "):
        sys.exit("Password tidak sama.")
if len(pwd) < 10:
    sys.exit("Gunakan minimal 10 karakter.")
print(make_password_hash(pwd))
