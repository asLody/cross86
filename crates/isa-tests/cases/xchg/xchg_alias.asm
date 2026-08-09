; Test XCHG alias cases where the source register is also the plain-base address.
;
; Covers: xchg_rm64_r64, xchg_rm32_r32

[init.map]
0x700000100000 = rw, 4096

[init.mem]
0x700000100000 = 88 77 66 55 44 33 22 11
0x700000100008 = CC BB AA 99 78 56 34 12

[expect.reg]
rax = 0x0000000099AABBCC
rbx = 0x1122334455667788
rcx = 0x0000000099AABBCC
rdx = 0x1122334455667788
rsi = 0x000000000000005A
rdi = 0x0000000000001357
r8  = 0x000000009ABCDEF0

[expect.mem]
0x700000100000 = 00 00 10 00 00 70 00 00
0x700000100008 = 08 00 10 00 78 56 34 12

--------
mov rax, 0x700000100000
xchg qword [rax], rax
mov rbx, rax

mov rax, 0x700000100008
xchg dword [rax], eax
mov rcx, rax

mov rdx, 0x1122334455667788
xchg rdx, rdx

mov rsi, 0x5a
xchg sil, sil

mov rdi, 0x1357
xchg di, di

mov r8, 0x123456789abcdef0
xchg r8d, r8d

hlt
