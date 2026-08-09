--------
; Extracted from tools/perf-targets/dealloc_indirect_jmp_shape.S dealloc_shape.
endbr64
mov rax, [rdi+8]
mov rcx, [rax+0x30]
mov rax, [r12]
test rax, rax
jne hooked
tail:
jmp rcx
hooked:
cmp rax, 0x61c140
je tail
push rbp
mov esi, 1
mov rbp, rsp
sub rsp, 0x10
mov rdx, [r12+8]
mov [rbp-0x10], rcx
mov [rbp-0x8], rdi
call rax
mov rcx, [rbp-0x10]
mov rdi, [rbp-0x8]
leave
jmp rcx
