#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

packages=(libvulkan-dev mesa-vulkan-drivers glslang-tools)
apt_options=(
    -o "APT::Keep-Downloaded-Packages=true"
    -o APT::Get::Always-Include-Phased-Updates=true
    -o APT::Update::Error-Mode=any
    -o Acquire::Retries=2
    -o Acquire::http::Timeout=30
    -o Acquire::https::Timeout=30
)
minimum_mesa=26.2.0

require_mesa_version() {
    local version=$1
    if ! dpkg --compare-versions "$version" ge "$minimum_mesa"; then
        echo "Vulkan qualification requires mesa-vulkan-drivers >= $minimum_mesa; found $version" >&2
        exit 1
    fi
}

# Resolve the cache against current release package indexes and the
# selected transitive upgrades.
if [[ "${1:-}" == '--cache-revision' ]]; then
    sudo apt-get "${apt_options[@]}" update >&2
    policy=$(apt-cache "${apt_options[@]}" policy "${packages[@]}")
    candidate=$(awk '/^mesa-vulkan-drivers:/ { found=1; next }
        found && /^  Candidate:/ { print $2; exit }' <<< "$policy")
    require_mesa_version "${candidate:-unknown}"
    plan=$(apt-get "${apt_options[@]}" -s install --no-install-recommends "${packages[@]}")
    {
        awk '/^[^ ]/ { package=$1 } /^  Candidate:/ { print package, $2 }' <<< "$policy"
        grep '^Inst ' <<< "$plan" || true
    } | sha256sum | cut -c 1-20
    exit 0
fi

# APT must download into its normal /var/cache/apt/archives directory so
# the unprivileged _apt sandbox can verify and fetch packages as designed.
# Only completed, authenticated .deb files move through the Actions cache.
# A stale or absent Actions cache simply falls back to normal APT.
cache_dir="${GITHUB_WORKSPACE:-$PWD}/.ci-cache/vulkan-apt/archives"
mkdir -p "$cache_dir"
shopt -s nullglob

apt_install() {
    sudo env DEBIAN_FRONTEND=noninteractive apt-get "${apt_options[@]}" install \
        -y -qq --no-install-recommends "$@" "${packages[@]}"
}

cached=("$cache_dir/"*.deb)
if (( ${#cached[@]} )); then
    # Ask APT to use its own cache, never install .deb files directly.
    sudo cp --update=none -- "${cached[@]}" /var/cache/apt/archives/
    if apt_install --no-download; then
        echo 'Installed Vulkan packages without network downloads'
    else
        echo 'Cached packages no longer satisfy current APT indexes'
        apt_install || {
            echo 'APT indexes are stale; refreshing the repositories'
            sudo apt-get "${apt_options[@]}" update
            apt_install
        }
    fi
else
    apt_install || {
        echo 'APT indexes are stale; refreshing the repositories'
        sudo apt-get "${apt_options[@]}" update
        apt_install
    }
fi

for package in "${packages[@]}"; do
    dpkg-query -W -f='${db:Status-Abbrev}' "$package" | grep -qx 'ii '
done
mesa_version=$(dpkg-query -W -f='${Version}' mesa-vulkan-drivers)
require_mesa_version "$mesa_version"
echo "Mesa Vulkan package: $mesa_version"
dpkg-query -W -f='${Package} ${Version}\n' "${packages[@]}"
test -f /usr/include/vulkan/vulkan.h
command -v glslangValidator >/dev/null

# apt-get keeps its completed archives; the copied files are ordinary
# runner-readable cache inputs (no root-owned lock or partial directory).
completed=(/var/cache/apt/archives/*.deb)
if (( ${#completed[@]} )); then
    cp -- "${completed[@]}" "$cache_dir/"
fi
echo "APT archive count: $(find "$cache_dir" -maxdepth 1 -type f -name '*.deb' | wc -l)"
