#!/usr/bin/env bash
# Archive selected results and check their checksum before unpacking.
set -euo pipefail

usage() {
    printf 'Usage: %s checksum ARCHIVE | pack ARCHIVE PATH... | unpack ARCHIVE DIRECTORY\n' "${0##*/}" >&2
    exit 2
}

hash_archive() (
    local path=$1 name=${1##*/}
    cd -- "$(dirname -- "$path")"
    if command -v sha256sum >/dev/null; then
        sha256sum "./$name"
    else
        shasum -a 256 "./$name"
    fi
)

check_archive() (
    local path=$1 name=${1##*/}
    cd -- "$(dirname -- "$path")"
    if command -v sha256sum >/dev/null; then
        sha256sum -c "./$name.sha256"
    else
        shasum -a 256 -c "./$name.sha256"
    fi
)

require_new() {
    if [[ -e $1 || -L $1 ]]; then
        printf 'Output already exists: %s\n' "$1" >&2
        exit 1
    fi
}

(( $# >= 2 )) || usage
mode=$1 archive=$2
shift 2
[[ $archive == *.tar.gz ]] || usage

case "$mode" in
    checksum)
        (( $# == 0 )) || usage
        [[ -s $archive ]] || { printf 'Archive is missing: %s\n' "$archive" >&2; exit 1; }
        hash_archive "$archive" > "$archive.sha256"
        ;;
    pack)
        (( $# > 0 )) || usage
        require_new "$archive"
        require_new "$archive.sha256"
        parent=$(dirname -- "$archive")
        name=${archive##*/}
        mkdir -p -- "$parent"
        scratch=$(mktemp -d "$parent/.pack-XXXXXXXX")
        trap 'rm -rf -- "$scratch"' EXIT
        tar -czf "$scratch/$name" -- "$@"
        hash_archive "$scratch/$name" > "$scratch/$name.sha256"
        mv -- "$scratch/$name" "$scratch/$name.sha256" "$parent/"
        printf '%s\n' "$archive" "$archive.sha256"
        ;;
    unpack)
        (( $# == 1 )) || usage
        require_new "$1"
        check_archive "$archive"
        parent=$(dirname -- "$1")
        mkdir -p -- "$parent"
        scratch=$(mktemp -d "$parent/.unpack-XXXXXXXX")
        trap 'rm -rf -- "$scratch"' EXIT
        tar -xzf "$archive" -C "$scratch"
        mv -- "$scratch" "$1"
        ;;
    *) usage ;;
esac
