#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$(uname -s)" = Darwin ]; then
  libdir=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
  export DYLD_FALLBACK_LIBRARY_PATH="$libdir:${DYLD_FALLBACK_LIBRARY_PATH:-/usr/local/lib:/usr/lib}"
  exec .venv/bin/mjpython viewer.py "$@"
fi
exec .venv/bin/python viewer.py "$@"
