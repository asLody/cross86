--------
; CPython dealloc-style fast path:
; load an indirect target, test a hook pointer, cold-branch if present, then
; jump through the loaded target on the hot fallthrough.
mov rdi, object
mov rax, [rdi + 8]
mov rcx, [rax + 0x30]
mov rax, [rel runtime_hook]
test rax, rax
jne hooked
tail:
jmp rcx
hooked:
cmp rax, 0x61c140
je tail
call rax
jmp tail
align 8
runtime_hook:
dq 0
object:
dq 0
dq type_obj
type_obj:
times 0x30 db 0
dq target
target:
ret
