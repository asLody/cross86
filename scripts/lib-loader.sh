resolve_cross86_loader() {
    local repo_root="$1"
    local explicit="${2:-}"
    if [[ -n "$explicit" ]]; then
        printf '%s\n' "$explicit"
        return 0
    fi
    if [[ -n "${CROSS86_LOADER:-}" ]]; then
        printf '%s\n' "$CROSS86_LOADER"
        return 0
    fi
    local candidate
    for candidate in \
        "$repo_root/target/aarch64-unknown-linux-gnu/release/loader-linux" \
        "$repo_root/target/release/loader-linux"
    do
        if [[ -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    printf '%s\n' "$repo_root/target/aarch64-unknown-linux-gnu/release/loader-linux"
}
