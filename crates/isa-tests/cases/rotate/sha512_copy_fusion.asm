; Three-address folding across independent scalar SHA-512 round operations.

[init.reg]
r8  = 0x0000000000800000
rax = 0x0000000000000020
r9  = 0x0000000000000030
r10 = 0x0000000000000010
r12 = 1
r15 = 2

[expect.reg]
r12 = 3
r13 = 0x0000000000800001
r14 = 0x0000000000000021
r15 = 0

--------
mov r13, r8
add r12, r15
mov r14, rax
ror r13, 23
mov r15, r9
xor r13, r8
ror r14, 5
xor r15, r10
xor r14, rax
and r15, r8
hlt
