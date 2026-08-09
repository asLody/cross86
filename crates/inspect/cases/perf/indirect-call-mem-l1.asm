--------
; Reduced from a Python hot block with repeated call *mem / call *reg sites.
; The hot path should keep the cached indirect-call hit compact: push guest
; return, push call/ret shadow entry, probe target cache, then BLR.
mov rax, [rel target_slot]
mov rdi, rbx
call qword [rax + 0x18]
test rax, rax
jne done
add rbx, rax
done:
hlt
align 8
target_slot:
dq target_table
align 8
target_table:
dq 0
dq 0
dq 0
dq callee
callee:
ret
