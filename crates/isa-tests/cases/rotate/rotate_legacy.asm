; Test newly added rotate-through-carry plus 8-bit / 16-bit rotate forms.
; Executes representative semantics and keeps the full width/count matrix in
; dead code for decode coverage.

@exit trap

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 01 00 00 80 00 00 00 00 34 12

[expect.reg]
rax = 0x8000000000000000
rbx = 0x0000000000000001
rcx = 0x000000000000C000
rdx = 0x0000000000000003
rsi = 0x0000000000000006

[expect.mem]
0x10000000 = 80
0x10000002 = 01 00

--------
stc
mov bl, 0x80
rcl bl, 1

mov cx, 0x8001
rcr cx, 1

stc
mov edx, 1
rcl edx, 1

stc
mov rax, 1
rcr rax, 1

mov si, 0x0003
rol si, 1

ror byte [rdi], 1
rol word [rdi + 2], 1

hlt

; Dead code coverage for the rest of the rotate family.
mov cl, 1
rol bl, 2
rol bl, 1
rol bl, cl
ror bl, 2
ror bl, 1
ror bl, cl
rol word [rdi + 8], 2
rol word [rdi + 8], 1
rol word [rdi + 8], cl
ror word [rdi + 8], 2
ror word [rdi + 8], 1
ror word [rdi + 8], cl
rcl bl, 2
rcl bl, 1
rcl bl, cl
rcr bl, 2
rcr bl, 1
rcr bl, cl
rcl word [rdi + 8], 2
rcl word [rdi + 8], 1
rcl word [rdi + 8], cl
rcr word [rdi + 8], 2
rcr word [rdi + 8], 1
rcr word [rdi + 8], cl
rcl edx, 2
rcl edx, 1
rcl edx, cl
rcr edx, 2
rcr edx, 1
rcr edx, cl
rcl rax, 2
rcl rax, 1
rcl rax, cl
rcr rax, 2
rcr rax, 1
rcr rax, cl
