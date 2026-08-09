[init.reg]
r14 = 0x700000000000

[init.map]
0x700000000000 = rw, 4096

[init.mem]
0x700000000000 = 10 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 11 22 33 44 55 66 77 88

[expect.reg]
r8  = 1
r9  = 1
r10 = 1
r11 = 1
r12 = 1
--------
mov rax, r14
mov rbx, rax
lock xadd qword [rax], rax
mov rcx, [rbx]
mov rdx, rbx
add rdx, 0x10
xor r8d, r8d
cmp rax, 0x10
setz r8b
cmp rcx, rdx
sete bl
and r8b, bl

mov rax, r14
mov rbx, rax
mov [rax + 8], rax
mov rdx, 0x2222333344445555
xor r9d, r9d
lock cmpxchg qword [rax + 8], rdx
setz r9b
mov rcx, [rbx + 8]
mov rdx, 0x2222333344445555
cmp rcx, rdx
sete bl
and r9b, bl

mov rax, r14
mov rbx, rax
mov rcx, 0x6666777788889999
xor r10d, r10d
lock cmpxchg qword [rax + 16], rcx
setnz r10b
mov rbx, 0x8877665544332211
cmp rax, rbx
sete bl
and r10b, bl
mov rcx, [r14 + 16]
mov rdx, 0x8877665544332211
cmp rcx, rdx
sete bl
and r10b, bl

mov rax, r14
xor r11d, r11d
lock cmpxchg qword [rax], rax
setnz r11b
mov rdx, r14
add rdx, 0x10
cmp rax, rdx
sete bl
and r11b, bl
mov rcx, [r14]
cmp rcx, rdx
sete bl
and r11b, bl

mov rax, r14
xor r12d, r12d
lock cmpxchg dword [rax], eax
setnz r12b
mov edx, r14d
add edx, 0x10
cmp eax, edx
sete bl
and r12b, bl
mov ecx, [r14]
cmp ecx, edx
sete bl
and r12b, bl
hlt
