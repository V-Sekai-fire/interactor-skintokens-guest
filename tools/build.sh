#!/bin/sh
# Build this repository's guest: tools/build.sh [--precision single|double] [--out DIR]
# RISCV64_SYSROOT and GUEST_RUNTIME_ROOT name those checkouts. Without them they are looked for under WEFT_ROOT, which
# is the goal manifest's workspace around this repository.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
precision=double
out=$root/build
while [ $# -gt 0 ]; do
	case "$1" in
	--precision) precision=$2; shift 2 ;;
	--out) out=$2; shift 2 ;;
	*) echo "usage: tools/build.sh [--precision single|double] [--out DIR]" >&2; exit 2 ;;
	esac
done
case "$precision" in
single) double=OFF variant=18000000 ;;
double) double=ON variant=28000000 ;;
*) echo "the precision is single or double, not $precision" >&2; exit 2 ;;
esac
mkdir -p "$out"
out=$(cd "$out" && pwd)
weft=${WEFT_ROOT:-$root/../..}
sysroot=${RISCV64_SYSROOT:-$weft/5-repository/riscv64-sysroot}
runtime=${GUEST_RUNTIME_ROOT:-$weft/2-contract/guest-runtime}
[ ! -d "$sysroot/.pixi/envs/default/bin" ] || PATH=$sysroot/.pixi/envs/default/bin:$PATH
work=$out/work.$precision
configure() { # source-dir [cmake arguments]
	from=$1; shift
	cmake -S "$from" -B "$work" -G Ninja -DCMAKE_BUILD_TYPE=Release -DDOUBLE_PRECISION="$double" \
		-DCMAKE_TOOLCHAIN_FILE="$sysroot/toolchain.cmake" "$@"
}
only() { [ "$precision" = "$1" ] || { echo "this guest is built at $1 precision only" >&2; exit 2; }; }

# This repository's part: it sets elves as "name:file ..." and siblings as "name:checkout ...".
only double
WEFT_ROOT=$weft elixir "$root/tools/build.exs" --sysroot="$sysroot" --build="$work"
elves="skintokens:$work/skintokens.elf"
siblings="contract-runtime-guest:$weft/2-contract/guest-runtime contract-ggml-rd-guest:$weft/2-contract/ggml-rd ggml:$weft/2-contract/ggml repository-riscv64-sysroot:$sysroot"

# Shared by every guest repository: look at each ELF, name it, and write down what it was built against.
for e in $elves; do
	name=${e%%:*} elf=${e#*:}
	[ "$(od -An -tx1 -N4 "$elf" | tr -d ' \n')" = 7f454c46 ] || { echo "$elf is not an ELF" >&2; exit 1; }
	[ "$(od -An -tx1 -j18 -N2 "$elf" | tr -d ' \n')" = f300 ] || { echo "$elf is not a RISC-V ELF" >&2; exit 1; }
	if [ "$variant" != none ] && ! od -An -v -tx1 "$elf" | tr -d ' \n' | grep -q "53425856$variant"; then
		echo "$elf does not say that its Variant is the $precision one" >&2
		exit 1
	fi
	[ "$elf" -ef "$out/$name.elf" ] || cp "$elf" "$out/$name.elf"
	for s in $siblings; do
		echo "${s%%:*} $(git -C "${s#*:}" rev-parse HEAD)"
	done > "$out/$name.elf.siblings.txt"
	for p in ${pins:-}; do echo "${p%%:*} ${p#*:}"; done >> "$out/$name.elf.siblings.txt"
	# The notices of all that is linked into the ELF travel with it.
	for d in "$root" $(for s in $siblings; do echo "${s#*:}"; done) ${notices:-}; do
		for f in "$d"/LICEN[SC]E* "$d"/COPYING* "$d"/NOTICE*; do
			[ ! -f "$f" ] || { echo "== $(basename "$d")/$(basename "$f")"; cat "$f"; echo; }
		done
	done > "$out/$name.elf.licences.txt"
	(cd "$out" && sha256sum "$name.elf")
done
