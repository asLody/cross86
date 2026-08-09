features = RCPC RCPC2
--------
mov rax, [rdi]
mov [rsi], rbx
mov rax, [rdi + 8]
mov [rsi + 16], rcx
mov eax, [rdi]
mov [rsi], edx
movzx ecx, byte [rdi + 0x10]
movzx edx, word [rdi + 0x10]
mov [rsi + 0x10], cl
mov [rsi + 0x10], dx
movzx ecx, byte [rdi + rax + 0x1f]
movzx edx, word [rdi + rax + 8]
mov r8d, [rdi + rax + 0x10]
mov r9, [rdi + rax + 0x20]
mov [rsi + rax + 4], cl
mov [rsi + rax + 8], dx
mov [rsi + rax + 0x10], r8d
mov [rsi + rax + 0x20], r9
hlt
