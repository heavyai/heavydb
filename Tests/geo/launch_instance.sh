#!/usr/bin/env bash
# launch_instance.sh — canonical smoke-instance launcher.
#
# DOCTRINE (AGENTS.md): GEOS and CUDA are REQUIRED components, not options.
# The only approved way to stand up an instance is this script — ad-hoc
# nohup launches have repeatedly produced half-configured servers (missing
# libgeos -> ST_Buffer/ST_Equals error; missing jar swap -> "No match
# found"; stale lock files; wrong data dir). All required env/flags are
# baked in here; deviate only for explicit debugging asks.
#
# Usage:
#   launch_instance.sh <pkg.tar.gz> <install_dir> <data_dir> \
#                      <port> <http_port> <calcite_port>
#
# e.g.: launch_instance.sh \
#     /home/ubuntu/heavydb/build-render/heavyai-...-render.tar.gz \
#     /home/ubuntu/install-p32-boundary /tmp/p32-data 26274 26278 26279

set -u   # NOT -e: pkill/pgrep legitimately return nonzero; check explicitly.

PKG="$1"; INSTALL="$2"; DATA="$3"; PORT="$4"; HTTP_PORT="$5"; CALCITE_PORT="$6"
[ -n "$CALCITE_PORT" ] || { echo "usage: launch_instance.sh <pkg> <install> <data> <port> <http_port> <calcite_port>"; exit 2; }

GEOSLIB=/home/ubuntu/geoslibs
STUBLIB=/home/ubuntu/cuda-stubs

echo "===STAGE kill-old==="
# Kill everything running out of the target install dir (server + its JVM).
pkill -f "$INSTALL/bin" 2>/dev/null || true
sleep 2
if pgrep -f "$INSTALL/bin" >/dev/null; then
  echo "still alive after pkill — refusing to swap a live install dir" >&2
  pgrep -af "$INSTALL/bin" >&2
  exit 1
fi

if [ -n "$PKG" ]; then
  echo "===STAGE install==="
  NEW="${INSTALL}.new.$$"
  rm -rf "$NEW"; mkdir "$NEW"
  tar -xzf "$PKG" -C "$NEW" --strip-components=1 || { echo "tar failed" >&2; exit 1; }
  if [ -d "$INSTALL" ]; then
    mv "$INSTALL" "${INSTALL}.old.$$"
  fi
  mv "$NEW" "$INSTALL"
else
  echo "===STAGE install-skip==="
  [ -x "$INSTALL/bin/heavydb" ] || { echo "no install at $INSTALL and no pkg given" >&2; exit 1; }
fi
# A crashed server leaves heavydb_pid.lck behind; the liveness check above
# already proved nothing from this install is running.
rm -f "$DATA/heavydb_pid.lck"

if [ ! -d "$DATA" ]; then
  echo "===STAGE initheavy==="
  "$INSTALL/bin/initheavy" -f --data "$DATA" >/dev/null || { echo "initheavy failed" >&2; exit 1; }
fi

echo "===STAGE launch==="
LD_LIBRARY_PATH="$STUBLIB:$GEOSLIB" setsid \
  "$INSTALL/bin/heavydb" \
    --data "$DATA" \
    --port "$PORT" --http-port "$HTTP_PORT" --calcite-port "$CALCITE_PORT" \
    --enable-runtime-udfs \
    --libgeos-so-filename "$GEOSLIB/libgeos_c.so" \
    </dev/null >"/tmp/$(basename "$INSTALL").log" 2>&1 &
sleep 15

echo "===STAGE preflight==="
python3 "$(dirname "$0")/preflight_instance.py" \
    --heavysql "$INSTALL/bin/heavysql" --port "$PORT" \
    --log "/tmp/$(basename "$INSTALL").log"
