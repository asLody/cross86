[init.map]
0x700000200000 = rw, 4096

[init.mem]
0x700000200000 = 00 00 00 00 00 00 00 00
0x700000200008 = 78 56 34 12 00 00 00 00

[expect.reg]
r8 = 1
r9 = 1

[expect.mem]
0x700000200000 = 00 00 20 00 00 70 00 00
0x700000200008 = 70 56 14 12 00 00 00 00

--------
xor r8d, r8d
mov rax, 0x700000200000
mov rbx, rax
lock or qword [rax], rax
cmp rax, rbx
sete r8b
mov rcx, [rbx]
cmp rcx, rbx
sete bl
and r8b, bl

xor r9d, r9d
mov rax, 0x700000200008
mov ebx, eax
lock xor dword [rax], eax
cmp eax, ebx
sete r9b
mov ecx, [rax]
mov edx, 0x12345678
xor edx, ebx
cmp ecx, edx
sete bl
and r9b, bl

hlt
