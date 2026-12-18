set dotenv-load := false

default:
    @just --list

# Prepare development dependencies
setup:
    cargo fetch --locked

# Build all targets across default and all features
build:
    cargo build --all-targets --locked
    cargo build --all-targets --all-features --locked

# Run unit, integration, and doc tests across default and all features
test:
    cargo test --locked
    cargo test --all-features --locked

# Apply formatting
fmt:
    cargo fmt --all

# Fail on unformatted files without rewriting them
fmt-check:
    cargo fmt --all -- --check

# Run strict Clippy across default and all features
lint:
    cargo clippy --all-targets --locked -- -D warnings
    cargo clippy --all-targets --all-features --locked -- -D warnings

# Enforce 90% line coverage across all features
coverage:
    cargo llvm-cov --all-targets --all-features --locked --fail-under-lines 90

# Validate without modifying files
check: fmt-check lint test coverage

# Remove ignored, reinstallable outputs and expired scratch files
clean:
    #!/bin/sh
    set -eu
    git config --no-includes --file .cleanup --list >/dev/null
    targets=$(git config --no-includes --file .cleanup --get-all clean.path) || test "$?" -eq 1
    printf '%s\n' "$targets" | while IFS= read -r target; do
        case "$target" in
            '') continue ;;
            /*|../*|*/../*|*/..|..|.|./*|*/./*) exit 1 ;;
            */) [ -d "$target" ] && [ ! -L "${target%/}" ] || continue ;;
            *) [ -f "$target" ] && [ ! -L "$target" ] || continue ;;
        esac
        git --literal-pathspecs clean -fdX -- "$target"
    done
    if [ -d .tmp ] && [ ! -L .tmp ] && git check-ignore -q -- .tmp/; then
        find .tmp -xdev -mindepth 1 -maxdepth 1 -type f -mtime +0 -ctime +0 \
            -exec git --literal-pathspecs clean -fX -- {} +
    fi
