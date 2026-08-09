bits 64
; x86 pattern: cmp reg,0; je/jne
; lowering goal: branch directly on the guest GPR with cbz/cbnz when flags are
; only needed by the adjacent branch.
cmp rax, 0
jne .hit
xor ecx, ecx
.hit:
xor edx, edx
hlt
