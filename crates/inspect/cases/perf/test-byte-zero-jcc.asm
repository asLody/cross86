bits 64
; x86 pattern: test byte-reg,byte-reg; je/jne
; lowering goal: when flags are only needed by the adjacent branch, test the
; byte mask directly and branch on NZCV instead of computing byte SF.
test al, al
jne .hit
xor ecx, ecx
.hit:
xor edx, edx
hlt
