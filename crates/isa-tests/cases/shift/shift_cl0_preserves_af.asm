[init.reg]
rcx = 0

[expect.reg]
rbx = 0x10
r8 = 0x10
r9 = 0x10
--------
mov eax, 0x0f
add eax, 1
shl eax, cl
pushfq
pop rbx
and ebx, 0x10
mov eax, 0x0f
add eax, 1
shr eax, cl
pushfq
pop r8
and r8d, 0x10
mov eax, 0x0f
add eax, 1
sar eax, cl
pushfq
pop r9
and r9d, 0x10
hlt
