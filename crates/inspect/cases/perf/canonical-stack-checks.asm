--------
bits 64
push rax
push rbx
call target
pop rbx
pop rax
ret

target:
add rax, rbx
ret
