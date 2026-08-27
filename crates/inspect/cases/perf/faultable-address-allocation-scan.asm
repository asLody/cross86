--------
bits 64
; Each address value remains speculative until the same-source load retires.
; Allocation must inspect only that source, not rescan the preceding block.
%rep 64
add rax, [rsi + rdi*8 + 0x40]
%endrep
ret
