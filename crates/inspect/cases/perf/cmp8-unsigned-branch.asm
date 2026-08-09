; Byte compares whose consumers read only CF/ZF (ja/jb/je and friends) can
; run on zero-extended operands with a plain CMP: borrow and equality match
; 8-bit semantics, and the shift-by-24 form is only needed when SF/OF are
; demanded. FSE/HUF bitstream loops in zstd hit this shape repeatedly.

cmp al, 0xc
ja over1
add rbx, 1
over1:
cmp ah, 0x40
jb over2
add rcx, 1
over2:
cmp byte [rdi], 0x20
je over3
add rdx, 1
over3:
cmp al, 0x10
jg over4
add rsi, 1
over4:
ret
