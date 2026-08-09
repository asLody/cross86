; Covers: rdfsbase_r32, rdfsbase_r64, rdgsbase_r32, rdgsbase_r64,
;         wrfsbase_r32, wrfsbase_r64, wrgsbase_r32, wrgsbase_r64

[init.reg]
rdi = 0x10000000
fs_base = 0x0000123456789abc
gs_base = 0x000056789abcdeff

[init.map]
0x10000000 = rw, 4096

[expect.reg]
rdi = 0x10000000
fs_base = 0x0000000089abcdef
gs_base = 0x0000000013579bdf

[expect.mem]
0x10000000 = bc 9a 78 56 34 12 00 00
0x10000008 = bc 9a 78 56 00 00 00 00
0x10000010 = ff de bc 9a 78 56 00 00
0x10000018 = ff de bc 9a 00 00 00 00
0x10000020 = 33 33 22 22 11 11 00 00
0x10000028 = 66 66 55 55 44 44 00 00
0x10000030 = ef cd ab 89 00 00 00 00
0x10000038 = df 9b 57 13 00 00 00 00
0x10000040 = 00 00 00 00 00 00 00 00
0x10000048 = 00 00 00 00 00 00 00 00

--------
mov eax, 5
cmp eax, 7
pushfq
pop rbx
rdfsbase rax
pushfq
pop rcx
xor rcx, rbx
mov [rdi + 0x00], rax
mov [rdi + 0x40], rcx

rdfsbase ecx
mov [rdi + 0x08], rcx

rdgsbase rdx
mov [rdi + 0x10], rdx

rdgsbase r8d
mov [rdi + 0x18], r8

mov eax, 5
cmp eax, 7
pushfq
pop rbx
mov r9, 0x0000111122223333
wrfsbase r9
pushfq
pop rcx
xor rcx, rbx
rdfsbase r10
mov [rdi + 0x20], r10
mov [rdi + 0x48], rcx

mov r11, 0x0000444455556666
wrgsbase r11
rdgsbase r12
mov [rdi + 0x28], r12

mov r13d, 0x89abcdef
wrfsbase r13d
rdfsbase r14
mov [rdi + 0x30], r14

mov r15d, 0x13579bdf
wrgsbase r15d
rdgsbase rax
mov [rdi + 0x38], rax

hlt
