--------
; Branch-state minimal case: flags produced before an indirect call must
; survive through a callee that immediately returns and be visible to the
; post-call consumer.
xor rax, rax
sub rax, 1
mov rcx, trampoline
call rcx
jmp consumer
trampoline:
ret
consumer:
lahf
seto cl
setb dl
mov [rsi], rax
mov [rsi + 8], cl
mov [rsi + 9], dl
hlt
