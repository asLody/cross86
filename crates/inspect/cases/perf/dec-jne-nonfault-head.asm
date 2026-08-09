; Same loop shape as dec-jne-fault-head, but the backedge target is not
; faultable. This isolates checkpoint-edge flag repair from fault pc-map
; recovery constraints.

mov r12d, 30000000
loop:
nop
dec r12d
jnz loop
xor edi, edi
mov eax, 60
syscall
