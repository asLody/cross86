; Two paths produce the same ADD-backed PF/AF recipe before a shared store.
; The join must keep {rsi, rdx} lazy for fault recovery instead of publishing
; PF/AF into x8/x9 on the hot linear edge.

test rcx, rcx
jne alternate
add rsi, rdx
mov [rax+rsi+0x20], r12
mov [rax+rsi+0x28], r14

join:
mov [rbx+0x18], r8
movdqu xmm0, [rax+0x10]
add qword [rbx+0x10], 1
xor eax, eax
ret

alternate:
add rsi, rdx
mov [rax+rsi+0x20], r12
mov [rax+rsi+0x28], r14
jmp join
