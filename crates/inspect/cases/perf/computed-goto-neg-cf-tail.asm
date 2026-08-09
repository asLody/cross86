--------
; Reduced from a Python eval computed-goto tail with a local NEG before dispatch.
; The NEG result feeds address generation, but its flags should not be published
; when all read-only jump-table targets kill carried arithmetic flags first.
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
dq target0
dq target1
times 254 dq target0
target0:
test eax, eax
ret
target1:
test eax, eax
ret
