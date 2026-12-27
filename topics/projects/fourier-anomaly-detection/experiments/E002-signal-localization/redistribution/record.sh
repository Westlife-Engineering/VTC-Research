#!/usr/bin/env bash
set -eu
umask 077
name="$1"; shift
base="$E002_RUN/logs/$name"
if [[ -e "$base.command" ]]; then echo "duplicate attempt $name" >&2; exit 5; fi
{ printf 'cd %q\n' "$PWD"; printf 'export E002_RUN=%q E002_ENV=%q\n' "$E002_RUN" "$E002_ENV"; printf '%q ' "$@"; printf '\n'; } >"$base.command"
date -u --iso-8601=seconds > "$base.start"
set +e
"$@" > "$base.log" 2>&1
a=$?; echo "$a" > "$base.exit"
date -u --iso-8601=seconds > "$base.end"
tail -25 "$base.log"; exit "$a"
