; Repeat the same load site after its first unaligned execution.

[init.reg]
rax = 0
rbx = 0x10000001
rcx = 2
rdx = 0

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000001 = 88 77 66 55 44 33 22 11

[expect.reg]
rax = 0x1122334455667788
rbx = 0x10000001
rcx = 0
rdx = 0x22446688aaccef10

--------
.again:
mov rax, rbx
mov rax, [rax]
add rdx, rax
dec ecx
jnz .again
hlt
