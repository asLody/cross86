[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 88 77 66 55 44 33 22 11 DD CC BB AA 00 00 00 00 F0 DE BC 9A 78 56 34 12 22 22 22 22

[expect.reg]
rbx = 0x1122334455667788
rcx = 0x00000000AABBCCDD
rax = 0x0000000022222222
r8  = 0x0FEDCBA987654321
r9  = 1
r11 = 0

[expect.mem]
0x10000000 = 8D 77 66 55 44 33 22 11 ED CC BB AA 00 00 00 00 21 43 65 87 A9 CB ED 0F 22 22 22 22
--------
mov rbx, 5
lock xadd qword [rdi], rbx

mov ecx, 0x10
lock xadd dword [rdi + 8], ecx

mov rax, 0x123456789ABCDEF0
mov r8,  0x0FEDCBA987654321
xor r9d, r9d
lock cmpxchg qword [rdi + 16], r8
setz r9b

mov eax, 0x11111111
mov r10d, 0x33333333
xor r11d, r11d
lock cmpxchg dword [rdi + 24], r10d
setz r11b
hlt
