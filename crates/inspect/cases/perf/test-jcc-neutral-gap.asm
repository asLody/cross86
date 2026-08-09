bits 64
; x86 pattern: TEST reg,reg; flag-neutral instructions; JE/JNE.
; lowering goal: remove TEST and branch directly on the unchanged guest GPR.
test rax, rax
mov rdx, rcx
je .hit
xor r8d, r8d
.hit:
xor r9d, r9d
hlt
