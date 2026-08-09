--------
; Reduced from a Python eval computed-goto tail.
; The stack-pointer update does not feed the dispatch target, but it leaves
; inverted CF state that currently forces a repair before the indirect jump ABI.
movzx eax, word [rbx]
sub r12, 8
movzx esi, ah
mov r11d, eax
movzx eax, al
movsxd r15, esi
jmp qword [rax*8 + target_table]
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
