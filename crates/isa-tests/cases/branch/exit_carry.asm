; Both external edges must publish canonical carry after a logical test.
@block_budget 256,1

[expect.reg]
r8 = 0
r9 = 0

--------
mov eax, 1
mov ecx, 2
test rax, rcx
jne unexpected
setc r8b
jmp check_taken
unexpected:
mov r8, 2
check_taken:
mov eax, 1
mov ecx, 1
test rax, rcx
jne taken
mov r9, 2
jmp end
taken:
setc r9b
end:
hlt
