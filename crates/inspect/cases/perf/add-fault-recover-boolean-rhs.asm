; SHA-512 round shape: an ADD's RHS is a short boolean expression, then its
; guest home is overwritten before the next memory operation can fault. The
; old RHS remains reconstructible from r8/r9/r10, so the hot ADD should not
; snapshot NZCV or AF solely for the later fault.

mov r15, r9
xor r15, r10
and r15, r8
xor r15, r10
add r12, r15
mov r15, rax
add r12, [rbp]
ret
