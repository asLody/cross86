; Test JMP rel8 instruction (direct branch).
; Covers: jmp_rel8_64
;
; JMP skips over a MOV instruction, verifying the branch is taken.

[init.reg]
rax = 0
rbx = 0

[expect.exit]
tag = branch

[expect.reg]
; MOV rax, 0xDEAD is skipped by JMP
rax = 0
; rbx is set before the JMP
rbx = 1

--------
mov rbx, 1
jmp .skip
mov rax, 0xDEAD
.skip:
