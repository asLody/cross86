[init.map]
0x10000000 = rw, 512

[init.mem]
0x10000020 = aa
0x10000030 = aa
0x10000040 = 10 20 30 40
0x10000050 = 10 20 31 40
0x10000060 = 41 42 00 43

[init.reg]
r15 = 0x10000000

[expect.reg]
r8 = 1
r9 = 0
r10 = 0
r11 = 1
r12 = 1
r13 = 0
r14 = 1
r15 = 0
rbx = 0x10000043
rbp = 0x10000053
rdx = 1
rsi = 0x10000043
rdi = 0x10000063
rcx = 7
--------
cld
mov rsi, r15
add rsi, 0x20
mov rdi, r15
add rdi, 0x30
cmpsb
setz r8b
setc r9b
movzx r8, r8b
movzx r9, r9b

mov rsi, r15
add rsi, 0x40
mov rdi, r15
add rdi, 0x50
mov rcx, 4
repe cmpsb
setz r10b
setc r11b
movzx r10, r10b
movzx r11, r11b
mov rbx, rsi
mov rbp, rdi
mov rdx, rcx

mov al, 0x42
mov rdi, r15
add rdi, 0x61
scasb
setz r12b
setc r13b
movzx r12, r12b
movzx r13, r13b

mov al, 0
mov rdi, r15
add rdi, 0x60
mov rcx, 10
repne scasb
setz r14b
setc r15b
movzx r14, r14b
movzx r15, r15b
hlt
