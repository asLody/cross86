; Zero upper halves permit a narrow divide; a nonzero upper half must not.
[init.reg]
rax = 0x12345678ffffffff
rbx = 0xabcdef0100000003

[expect.reg]
r8 = 0x55555555
r9 = 0
r10 = 0
r11 = 0xffffffff
r12 = 0x80000000
r13 = 1
--------
xor edx, edx
div ebx
mov r8, rax
mov r9, rdx

mov eax, 0xffffffff
mov rbx, 0x100000000
xor edx, edx
div rbx
mov r10, rax
mov r11, rdx

mov eax, 1
mov edx, 1
mov ebx, 2
div ebx
mov r12, rax
mov r13, rdx
hlt
