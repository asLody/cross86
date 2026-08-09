; Test multiblock if-else pattern (JE + JMP both internalized).
; CMP rax, 5: not equal → fallthrough (inc rbx) → JMP .end.
; Both JE and JMP target within the block before HLT.
;
; Coverage: je_rel8_64, jmp_rel8_64

[init.reg]
rax = 7
rbx = 0

[expect.reg]
rax = 7
rbx = 1

--------
cmp rax, 5
je .else
inc rbx
jmp .end
.else:
dec rbx
.end:
hlt
