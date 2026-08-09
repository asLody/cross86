; Test multiblock forward Jcc skip (internal conditional branch).
; CMP + JE: condition true → skip INC → reach HLT.
; Branch target is within the block, so multiblock internalizes JE.
;
; Coverage: je_rel8_64

[init.reg]
rax = 5
rbx = 100
rcx = 0

[expect.reg]
rax = 5
rbx = 100
rcx = 1

--------
cmp rax, 5
je .skip
inc rbx
.skip:
inc rcx
hlt
