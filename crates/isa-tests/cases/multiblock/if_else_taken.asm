; Test multiblock if-else with taken branch.
; CMP rax, 5: equal → JE taken → .else (dec rbx).
; Verifies the taken path of an internalized if-else.
;
; Coverage: je_rel8_64, jmp_rel8_64

[init.reg]
rax = 5
rbx = 10

[expect.reg]
rax = 5
rbx = 9

--------
cmp rax, 5
je .else
inc rbx
jmp .end
.else:
dec rbx
.end:
hlt
