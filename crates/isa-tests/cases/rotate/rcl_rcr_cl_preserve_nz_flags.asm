; Covers nonzero CL-count through-carry rotates preserving ZF/SF.

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[expect.reg]
rdi = 0x10000000

[expect.mem]
0x10000000 = 01 00 1c 00 01 c1

--------
; ZF=1, SF=0 must survive a nonzero RCL count.
xor eax, eax
stc
mov r11b, 0x91
mov ecx, 4
rcl r11b, cl
setz byte [rdi + 0]
sets byte [rdi + 1]
mov byte [rdi + 2], r11b

; ZF=0, SF=1 must survive a nonzero RCR count.
mov eax, 0x80000000
or eax, eax
clc
mov r10b, 0x3c
mov ecx, 5
rcr r10b, cl
setz byte [rdi + 3]
sets byte [rdi + 4]
mov byte [rdi + 5], r10b
hlt
