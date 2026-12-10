#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/UwUOcha/30S-niri.git}"
BRANCH="${BRANCH:-main}"
KEEP_BUILD_DIR="${KEEP_BUILD_DIR:-0}"

log() {
    printf '\033[1;34m==>\033[0m %s\n' "$*"
}

err() {
    printf '\033[1;31merror:\033[0m %s\n' "$*" >&2
    exit 1
}

if [[ "${EUID}" -eq 0 ]]; then
    err "Do not run this script as root. Run as your regular user (sudo will be prompted when needed)."
fi

if ! command -v pacman >/dev/null 2>&1 || ! command -v makepkg >/dev/null 2>&1; then
    err "This installer targets Arch-based distributions (Arch, CachyOS, EndeavourOS, etc.) with pacman and makepkg."
fi

if [[ -r /dev/tty ]]; then
    TTY_IN=/dev/tty
else
    TTY_IN=/dev/stdin
fi

log "Checking base build tools (git, base-devel)..."
missing_pkgs=()
command -v git >/dev/null 2>&1 || missing_pkgs+=(git)
pacman -Qq base-devel >/dev/null 2>&1 || missing_pkgs+=(base-devel)

if [[ ${#missing_pkgs[@]} -gt 0 ]]; then
    log "Installing missing prerequisites: ${missing_pkgs[*]}"
    sudo pacman -S --needed "${missing_pkgs[@]}" <"$TTY_IN"
fi

if [[ -n "${BUILD_DIR:-}" ]]; then
    WORKDIR="$BUILD_DIR"
    mkdir -p "$WORKDIR"
    CLEANUP=0
else
    WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/30S-niri-build.XXXXXX")"
    CLEANUP=1
fi

cleanup() {
    if [[ "$CLEANUP" -eq 1 && "$KEEP_BUILD_DIR" != "1" ]]; then
        rm -rf "$WORKDIR"
    fi
}
trap cleanup EXIT

log "Cloning 30S-niri (${BRANCH}) into ${WORKDIR}..."
git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$WORKDIR/30S-niri"

log "Building and installing 30s-niri via makepkg (optimized for your CPU)..."
cd "$WORKDIR/30S-niri/packaging/arch"
makepkg -si --needed <"$TTY_IN"

log "Done! 30s-niri is installed."
printf 'Log out and select "Niri" in your display manager, or launch it with: niri-session\n'
