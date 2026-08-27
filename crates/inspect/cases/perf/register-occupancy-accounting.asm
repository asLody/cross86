--------
bits 64
; Long dependent chains exercise per-instruction register occupancy tracking.
%rep 32
add rax, rbx
adc rcx, rdx
xor rsi, rdi
ror r8, cl
%endrep
ret
