[init.reg]
rax = 0
rcx = 0x10000000
rdi = 0x10000020
r11 = 0
r12 = 0
r13 = 0x55
r14 = 0x10000080

[init.map]
0x10000000 = rw, 256

[init.mem]
0x10000000 = 40 00 00 10 00 00 00 00
0x10000020 = 22 22 22 22 22 22 22 22
0x10000028 = 55 00 00 00 00 00 00 00
0x10000080 = 11 11 11 11 11 11 11 11

[expect.reg]
rax = 0x1111111111111111
rdi = 0x10000020
r11 = 0x10000080
r12 = 0
r13 = 0x55
r14 = 0x10000080

--------
mov r11, r14
mov r14, rdi
mov r12, [rcx]
and rdi, -8
and r12d, 7
cmp [rdi + r12*8 + 8], r13
mov rdi, r14
mov r14, r11
jne done
mov rax, [r14]
done:
hlt
