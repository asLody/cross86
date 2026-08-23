; Reduced from branch-state-crosscheck hidden-cf-behind-kill/arith-flags.
; The entry at target writes CF with STC, then reaches a CF consumer only
; through a non-linear successor.
xor rax, rax
sub rax, 1
js target
jmp done
target:
stc
jmp deeper
deeper:
lahf
seto cl
setb dl
mov [rsi], rax
mov [rsi+8], cl
mov [rsi+9], dl
jmp done
done:
nop
