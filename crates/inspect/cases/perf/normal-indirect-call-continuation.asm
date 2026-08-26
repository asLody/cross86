--------
bits 64
; A normal returning indirect CALL keeps its continuation in the superblock.
call rax
inc ebx
ret
