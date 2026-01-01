#!/usr/bin/env bash
# womm installer: downloads larp's own Linux package, checks it, puts womm on top,
# runs larp's setup and adds a menu entry. Run it as your normal user.
#   ./install-womm.sh [--dir DIR] [--game PATH] [--no-desktop] [--skip-setup] [--yes]
#   ./install-womm.sh --uninstall [--dir DIR] [--yes]
set -euo pipefail

# The larp package womm is built on (larp's GitHub release; hash from its SHA256SUMS.txt).
BASE_TAG=v1.3.1-linux-rc.3
BASE_NAME=larp-v1.3.1-linux-rc.3-linux-FULL.zip
BASE_URL="https://github.com/larpcity/larp/releases/download/$BASE_TAG/$BASE_NAME"
BASE_SHA256=708469254aa466d49b430da19adcc6dede839c57970750e6b39f2d655288c999

PKG=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
CONF_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/womm"
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESKTOP="$APPS_DIR/womm.desktop"
MARKER=.womm-install

DIR="" GAME="" DESKTOP_ON=1 SETUP_ON=1 YES=0 UNINSTALL=0

say()  { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
ask()  { # ask "question" -> 0 for yes; --yes answers yes
  local a=""
  [[ $YES -eq 1 ]] && return 0
  read -r -p "$1 [y/N] " a || true
  [[ $a == [yY] || $a == [yY][eE][sS] ]]
}
usage() { sed -n '2,5p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) [[ $# -ge 2 ]] || die "--dir needs a folder"; DIR=$2; shift 2 ;;
    --game) [[ $# -ge 2 ]] || die "--game needs a path"; GAME=$2; shift 2 ;;
    --no-desktop) DESKTOP_ON=0; shift ;;
    --skip-setup) SETUP_ON=0; shift ;;
    --yes|-y) YES=1; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    --base-zip) # for testing: use a local copy of the larp zip instead of downloading it
      [[ $# -ge 2 && -f $2 ]] || die "--base-zip needs an existing file"
      BASE_URL="file://$(cd -- "$(dirname -- "$2")" && pwd -P)/$(basename -- "$2")"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac
done

[[ $EUID -ne 0 ]] || die "do not run this as root (or with sudo). Run it as the user who plays."

# Install folder: --dir, else the one used last time, else ~/Games/womm.
if [[ -z $DIR && -f $CONF_DIR/dir ]]; then DIR=$(<"$CONF_DIR/dir"); fi
DIR=${DIR:-$HOME/Games/womm}
DIR=$(realpath -m -- "$DIR")
case "$DIR" in
  "$HOME"|/|"$HOME/.local/share/larp"*|"$HOME/.cache/larp"*|"$HOME/.config"*)
    die "$DIR is not a good place for womm. Pick an empty or new folder with --dir." ;;
esac

if [[ $UNINSTALL -eq 1 ]]; then
  [[ -f $DIR/$MARKER ]] || die "no womm install found in $DIR (pass --dir if it is elsewhere)."
  say "This removes $DIR, $DESKTOP and $CONF_DIR."
  say "Your saves, settings and caches (~/.local/share/larp, ~/.cache/larp) stay."
  ask "Remove womm?" || { say "Nothing removed."; exit 0; }
  rm -rf -- "$DIR"
  rm -f -- "$DESKTOP"
  rm -rf -- "$CONF_DIR"
  say "womm removed."
  exit 0
fi

# 1. Prerequisites.
[[ -f $PKG/Larp/bin/larp.exe && -f $PKG/Larp/womm-play.sh && -d $PKG/Larp/bin/shader-replace ]] \
  || die "this script must sit in the unpacked womm package, next to its Larp folder."
missing=()
for tool in bash curl unzip sha256sum python3; do
  command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
done
if [[ $SETUP_ON -eq 1 ]]; then
  for tool in umu-run winetricks; do # larp's setup.sh needs these
    command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
  done
fi
[[ ${#missing[@]} -eq 0 ]] || die "missing: ${missing[*]}. Install them with your package manager, then run this again."

gpu_names=""
for f in /proc/driver/nvidia/gpus/*/information; do
  if [[ -r $f ]]; then gpu_names+="$(sed -n 's/^Model:[[:space:]]*//p' "$f")"$'\n'; fi
done
if [[ -z $gpu_names ]] && command -v lspci >/dev/null 2>&1; then
  gpu_names=$(lspci -d 10de: 2>/dev/null | grep -iE 'vga|3d' || true)
fi
if [[ -z $gpu_names ]]; then
  warn "no NVIDIA GPU (or NVIDIA driver) found. womm was only ever run on NVIDIA."
  ask "womm is tuned for one machine; continue?" || exit 1
elif ! grep -q 'RTX 5080' <<<"$gpu_names"; then
  say "GPU: $(head -n 1 <<<"$gpu_names") (womm was tuned on an RTX 5080)."
  ask "womm is tuned for one machine; continue?" || exit 1
fi

# 2. larp's package, then womm on top.
if [[ -e $DIR && ! -f $DIR/$MARKER && -n $(find "$DIR" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
  die "$DIR exists and is not a womm install. Pick an empty or new folder with --dir."
fi
mkdir -p -- "$DIR"

if [[ -f $DIR/$MARKER && $(<"$DIR/$MARKER") == "base=$BASE_SHA256" && -f $DIR/Larp/linux/run.sh ]]; then
  say "larp $BASE_TAG is already in $DIR."
else
  say "Downloading larp $BASE_TAG ($BASE_NAME, about 130 MB)..."
  zip="$DIR/.$BASE_NAME.part"
  got=$(curl -fL --retry 3 --progress-bar -o "$zip" "$BASE_URL" && sha256sum "$zip" | cut -d ' ' -f 1) || got=failed
  if [[ $got != "$BASE_SHA256" ]]; then
    rm -f -- "$zip"
    rmdir -- "$DIR" 2>/dev/null || true # only if it is empty
    [[ $got == failed ]] && die "download failed: $BASE_URL"
    die "the download's SHA-256 is $got, expected $BASE_SHA256. Nothing was installed; try again later."
  fi
  say "Checked SHA-256. Extracting..."
  exclude=()
  [[ -f $DIR/Larp/options.ini ]] && exclude=(-x Larp/options.ini) # keep your edited copy
  unzip -q -o "$zip" -d "$DIR" "${exclude[@]}"
  rm -f -- "$zip"
  rm -f -- "$DIR/Larp/bin/larp.exe.larp-orig" # a new larp base: back up its larp.exe below
  printf 'base=%s\n' "$BASE_SHA256" > "$DIR/$MARKER"
fi

say "Checking the womm files..."
(cd -- "$PKG" && grep '  \./Larp/' SHA256SUMS | sha256sum -c --quiet --strict -) \
  || die "some womm files do not match the package's SHA256SUMS. Unpack the womm zip again."
L="$DIR/Larp"
if [[ ! -f $L/bin/larp.exe.larp-orig ]]; then
  cp -- "$L/bin/larp.exe" "$L/bin/larp.exe.larp-orig"
fi
cp -- "$PKG/Larp/bin/larp.exe" "$L/bin/larp.exe"
rm -rf -- "$L/bin/shader-replace" # womm's folder holds every name larp's does
cp -R -- "$PKG/Larp/bin/shader-replace" "$L/bin/shader-replace"
cp -- "$PKG/Larp/womm-play.sh" "$L/womm-play.sh"
chmod +x "$L/womm-play.sh"
for f in Larp/WOMM-BUILD.txt README.md LICENSE.txt THIRD-PARTY-NOTICES.txt; do
  if [[ -f $PKG/$f ]]; then cp -- "$PKG/$f" "$DIR/womm-$(basename -- "$f")"; fi
done
mkdir -p -- "$CONF_DIR"
printf '%s\n' "$DIR" > "$CONF_DIR/dir"
say "womm is in $L."

# Proton: larp's own detection (PROTONPATH wins).
# shellcheck disable=SC2016 # $1/$2 belong to the inner bash
proton=$(bash -c 'source "$1" && larp_find_proton' _ "$L/linux/common.sh" 2>/dev/null || true)
if [[ -z $proton ]]; then
  die "no Proton found. Install Proton Experimental (Steam) or GE-Proton11-16 or newer, or set PROTONPATH, then run this again."
fi
pname=${proton##*/}
# shellcheck disable=SC2016
if [[ $pname == "Proton - Experimental" ]] \
  || bash -c 'source "$1" && larp_ge_proton_fixed "$2"' _ "$L/linux/common.sh" "$pname"; then
  say "Proton: $proton"
else
  warn "larp will use $proton. larp needs Proton Experimental or GE-Proton11-16 or newer; older ones crash on some shaders. Set PROTONPATH to pick one."
fi

# 3. larp's setup (Proton prefix + d3dcompiler_47). It asks nothing.
if [[ $SETUP_ON -eq 1 ]]; then
  say "Running larp's setup (Proton prefix + d3dcompiler_47; the first time takes a few minutes)..."
  bash "$L/linux/setup.sh" || die "larp's setup failed. See above, then run: $L/linux/setup.sh"
else
  say "Skipped larp's setup. Run it once yourself: $L/linux/setup.sh"
fi

# 4. The game.
if [[ -z $GAME && -f $CONF_DIR/game ]]; then GAME=$(<"$CONF_DIR/game"); fi
while [[ -z $GAME || ! -e $GAME ]]; do
  [[ -z $GAME ]] || warn "not found: $GAME"
  [[ -t 0 ]] || die "pass the game's executable with --game /path/to/the-game-executable.exe"
  read -r -p "Path to the game's executable (the .exe or its folder): " GAME
  GAME=${GAME/#\~/$HOME}
done
GAME=$(realpath -- "$GAME")
printf '%s\n' "$GAME" > "$CONF_DIR/game"
say "Game: $GAME (saved in $CONF_DIR/game)"

# 5. Menu entry.
if [[ $DESKTOP_ON -eq 1 ]]; then
  if [[ "$L$GAME" == *[\"\`\$\\]* ]]; then
    warn "the paths contain \" \` \$ or \\, so no menu entry was made. Start womm from a terminal."
  else
    mkdir -p -- "$APPS_DIR"
    cat > "$DESKTOP" <<EOF
[Desktop Entry]
Type=Application
Name=womm
Comment=larp, tuned for one machine
Exec="${L//\%/%%}/womm-play.sh" "${GAME//\%/%%}"
Path=$L
Icon=applications-games
Terminal=false
Categories=Game;
EOF
    say "Menu entry: $DESKTOP"
  fi
fi

# 6. Next steps.
cat <<EOF

Done. To play:
  - pick "womm" in your application menu, or
  - run: "$L/womm-play.sh" "$GAME"

The first start compiles shaders for a long time (20-60 minutes) on a black or
landing screen. Let it finish once; later starts are fast.
Log: ~/.local/share/larp/play.log (read it before you share it: it can contain your user name).
To go back to larp's own build: copy $L/bin/larp.exe.larp-orig over $L/bin/larp.exe.
Run this script again to update; --uninstall removes womm (never your saves or caches).
EOF
