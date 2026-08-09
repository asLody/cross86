[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 10 00 00 00 00 00 00 00 F0 F0 F0 F0 00 00 00 00

[expect.reg]
r8 = 0
r9 = 0
r10 = 0
r11 = 0
r12 = 0
r13 = 0
r14 = 0
r15 = 1
rax = 0
rbx = 1
rcx = 0
rdx = 1

[expect.mem]
0x10000000 = 12 00 00 00 00 00 00 00 00 00 00 00
--------
mov rbx, 5
mov rcx, 3

lock add qword [rdi], rbx
setc r8b
setz r9b
seto r10b
setp r11b

lock sub qword [rdi], rcx
setc r12b
setz r13b
seto r14b
setp r15b

mov edx, 0x0F0F0F0F
lock and dword [rdi + 8], edx
setc al
setz bl
seto cl
setp dl

movzx rax, al
movzx rbx, bl
movzx rcx, cl
movzx rdx, dl

mov esi, 3
lock or dword [rdi + 8], esi
lock xor dword [rdi + 8], esi
hlt
