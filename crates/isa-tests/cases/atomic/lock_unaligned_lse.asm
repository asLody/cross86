[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 00 00 00 88 77 66 55 44 33 22 11 00 00 04 03 02 01 00 00 00 00 88 77 66 55

[expect.reg]
rax = 0x55667788
rcx = 0xdeadbeef
rdx = 0x01020304
r8 = 0x1122334455667788

[expect.mem]
0x10000000 = 00 00 00 8D 77 66 55 44 33 22 11 00 00 DD CC BB AA 00 00 00 00 EF BE AD DE
--------
mov rax, 5
lock xadd qword [rdi + 3], rax
mov r8, rax

mov edx, 0xaabbccdd
xchg dword [rdi + 13], edx

mov eax, 0x55667788
mov ecx, 0xdeadbeef
lock cmpxchg dword [rdi + 21], ecx
hlt
