; In 64-bit mode, 67h changes REP string count from RCX to ECX.
; Covers a32 repe cmpsb and a32 repne scasb.

[init.map]
0x10008000 = rw, 4096
0x1000a000 = rw, 4096
0x1000c000 = rw, 4096

[init.mem]
0x10008ffe = aa
0x10008fff = aa
0x1000affe = aa
0x1000afff = aa
0x1000cffe = 41
0x1000cfff = 41

[init.reg]
r15 = 0x10008ffe
r14 = 0x1000affe
r13 = 0x1000cffe

[expect.reg]
r8  = 1
r9  = 0
r10 = 0
r11 = 0x10008fff
r14 = 0x1000afff
r12 = 0
rdx = 0
rbx = 0
rbp = 0x1000cfff

--------
cld

mov rcx, 0x0000000100000001
mov rsi, r15
mov rdi, r14
a32 repe cmpsb
mov r8d, 0
mov r9d, 0
setz r8b
setc r9b
mov r10, rcx
mov r11, rsi
mov r14, rdi

mov rcx, 0x0000000100000001
mov eax, 0x42
mov rdi, r13
a32 repne scasb
mov r12d, 0
mov edx, 0
setz r12b
setc dl
mov rbx, rcx
mov rbp, rdi

hlt
