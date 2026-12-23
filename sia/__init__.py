import sys

# Windows writes redirected output (> file.log) as cp1252, which crashes on the
# model's Unicode punctuation. UTF-8 everywhere.
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
