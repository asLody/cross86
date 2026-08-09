[init.reg]
rdi = 0x10000000
rsi = 1
rax = 0
r8 = 0
r9 = 0
r10 = 0

[init.map]
0x10000000 = rw, 256

[init.mem]
0x10000003 = 78 56 34 12
0x10000008 = ef cd ab 89 67 45 23 01
0x10000021 = 88 77 66 55 44 33 22 11
0x10000045 = 11 00 ff ee dd cc bb aa

[expect.reg]
rax = 0x0123456789abcdef
r8 = 0x1122334455667788
r9 = 0x0000000012345678
r10 = 0xaabbccddeeff0011

[expect.mem]
0x10000000 = ef cd ab 89 67 45 23 01
0x10000031 = 88 77 66 55 44 33 22 11
0x10000055 = 44 33 22 11 00 00 00 00
0x10000067 = 78 56 34 12
0x1000006f = dd cc bb aa
--------
mov rax, [rdi + 8]
mov r8, [rdi + 0x21]
mov r9d, [rdi + 3]
mov r10, [rdi + rsi*4 + 0x41]
mov [rdi], rax
mov [rdi + 0x31], r8
mov qword [rdi + 0x55], 0x11223344
mov [rdi + 0x67], r9d
mov dword [rdi + 0x6f], 0xaabbccdd
hlt
