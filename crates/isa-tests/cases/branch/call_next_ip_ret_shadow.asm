; Regression: `call $+5` (rel32 == 0, target == next_ip) inside a call/ret-shadow
; preserving (multiblock) region must record a per-callsite return stub in the
; shadow entry, not the raw host LR (X30).
;
; The internal `call sub` edge makes the region multiblock so the shadow fast
; path is active. In `sub`, `call .next` has target == next_ip; the following
; `ret` pops that exact return address, so the shadow pop matches (guest_delta
; == 0) and the hit branches to the stored host target. That target has to
; resume at ip_after_call (`.next`): the ret re-executes and returns to `main`.
; Storing X30 instead resumed at the wrong guest RIP (and left RSP un-popped).
;
; Covers: call_rel32_64 next-IP arm + emit_callret_shadow_ret_fastpath hit.

[init.reg]
rsp = 0x10001000

[init.map]
0x10000000 = rw, 8192

[expect.reg]
; Both the `call sub` and `call $+5` pushes must have been popped by the two
; logical returns; a stale host-LR target skips the second pop and leaves RSP
; 8 bytes low.
rsp = 0x10001000
rax = 0x1234

--------
    call sub            ; internal call edge -> multiblock region
    mov rax, 0x1234     ; reached only when sub returns to the correct RIP
    hlt
sub:
    call .next          ; call $+5: target == next_ip
.next:
    ret                 ; shadow hit must resume at .next, then ret to main
    hlt                 ; dead code; satisfies the terminal-hlt requirement
