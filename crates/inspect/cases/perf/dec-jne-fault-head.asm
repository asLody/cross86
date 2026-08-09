; Backedge target starts with a faultable store. The DEC/JNE backedge should
; reveal whether fault-time PF/AF publication forces extra taken-edge work.

lea rbx, [rel slot]
mov r12d, 30000000
mov r13d, 0x1234
loop:
mov [rbx], r13
dec r12d
jnz loop
xor edi, edi
mov eax, 60
syscall

slot:
dq 0
