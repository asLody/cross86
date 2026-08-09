--------
test rax, rax
jne cold
tail:
jmp rcx
cold:
cmp rax, 1
je tail
call rax
jmp tail
