; Reduced from the Python loop30m block at guest 0x5e7f20..0x5e8342.
; This keeps the backward conditional branch at 0x5e82bf as an internal edge.

.L_loop_top:
cmp ebx, esi
jnl .L_exit
movsxd rax, r8d
lea rcx, [rax + rax * 4]
shl rcx, 3
mov r10d, [rdx + rcx]
cmp r10d, 0x24
jz .L_exit
cmp r10d, 0x23
jng .L_mid
cmp r10d, 0x4c
jz .L_exit
jg .L_exit
cmp r10d, 0x28
jz .L_exit
.L_mid:
lea rax, [rax + rax * 4]
lea ebx, [r8 + 1]
lea r13, [rdx + rax * 8]
mov ecx, [r13]
mov edi, [r13 + 4]
cmp ecx, 0x3d
jz .L_exit
cmp ecx, 0x53
jne .L_loop_top
xchg r8d, ebx
.L_exit:
hlt
