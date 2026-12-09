#!/bin/sh
# Edit-time feedback for coding agents: after an edit, check the repo's
# promises (.sem/promises/*.json, "this shape must not appear here" rules for
# facts with one authority) against just the edited file.
#
#   promises-hook.sh <file>...     # any harness: pass the edited paths
#   promises-hook.sh < hook.json   # Claude Code PostToolUse: tool_input.file_path
#
# Exit 0: kept, or `sem` is not installed (the hook is an aid: clippy and the
# structural tests are the gate). Exit 2: a promise is broken; the violations
# go to stderr, which the harness hands back to the agent.
command -v sem >/dev/null 2>&1 || exit 0
if [ "$#" -eq 0 ] && [ ! -t 0 ]; then
  f=$(sed -n 's/.*"file_path"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)
  [ -n "$f" ] && set -- "$f"
fi
[ "$#" -eq 0 ] && exit 0
cd "$(dirname "$0")/.." || exit 0
out=$(sem promises check --changed "$@" 2>&1)
case $? in
  0) exit 0 ;;
  1) printf 'A single-authority rule is broken after editing %s.\n' "$*" >&2
     printf 'Use the authority the rule names instead of a second implementation:\n' >&2
     printf '%s\n' "$out" | grep -v '^KEPT' >&2
     exit 2 ;;
  *) printf '%s\n' "$out" >&2; exit 0 ;;
esac
