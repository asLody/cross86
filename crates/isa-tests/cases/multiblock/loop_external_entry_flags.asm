; Reenter a compiled loop through an indirect jump with a different carry.

[init.reg]
rax = 0
rbx = 0
rcx = 2

[expect.reg]
rax = 1
rbx = 2
rcx = 0

--------
clc
.loop:
adc eax, 0
dec ecx
jnz .loop
inc ebx
cmp ebx, 1
jne .done
mov ecx, 1
stc
lea rdx, [rel .loop]
jmp rdx
.done:
hlt
