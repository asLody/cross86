; Reduced from the Python loop100m computed-goto tail at 0x571444.
; Unlike computed-goto-neg-cf-tail.asm, the jump-table entries deliberately
; point outside this inspect snippet so target-side flag kills cannot be proven.
mov [r13 + 0x38], rbx
mov rax, [r14 + 0x18]
add rbx, 4
test al, al
jne slow_path
mov eax, r15d
neg eax
cdqe
lea rbx, [rbx + rax * 2]
movzx eax, word [rbx]
movzx ecx, ah
mov r11d, eax
movzx eax, al
movsxd r15, ecx
jmp qword [rax*8 + target_table]
slow_path:
ret
align 8
target_table:
times 256 dq 0x700000000000
