@block_budget 256,1

[init.reg]
rip = 0x500020000000
rax = 0x1111111111111111
rcx = 0
r11 = 0x2222222222222222
r13 = 0x3333333333333333

[expect.reg]
r11 = 0x1111111111111111
r13 = 0x2222222222222222
r15 = 0x2222222222222222

--------
mov r8, r11
xchg r13, r8
mov r12, rax
xchg r11, r12
mov rcx, 1
jrcxz .taken
mov r15, r12
hlt
.taken:
mov r15, 0xdead
hlt
