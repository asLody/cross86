bits = 64

--------
mov rax, rdi
add rax, rsi
mov r10, rax
lahf
seto cl
ret

--------
mov r10, r8
or r10, r9
ret

--------
mov eax, edi
xor eax, esi
ret
