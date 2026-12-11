; Legacy FS/GS segment-stack compatibility coverage in x86 mode.
; Covers:
;   pushw/pushd fs/gs
;   popw/popd fs/gs

@guest_mode x86
@stack

[init.reg]
rdi = 0x10010000
rsp = 0x10001000
fs = 0x5555
gs = 0x6666

[init.map]
0x10010000 = rw, 4096

[expect.reg]
rsp = 0x0000000010001000
fs = 0x0000000000009999
gs = 0x000000000000bbbb
rbx = 0x0000000012345678
rcx = 0x000000009abcdef0

[expect.mem]
0x10010000 =
  66 66 55 55
  66 66 00 00 55 55 00 00

--------
o16 push fs
o16 push gs
mov eax, [esp]
mov [edi + 0x00], eax
add esp, 4

push fs
push gs
mov eax, [esp]
mov [edi + 0x04], eax
mov eax, [esp + 4]
mov [edi + 0x08], eax
add esp, 8

push dword 0x00007777
pop fs
o16 push word 0x9999
o16 pop fs

push dword 0x0000aaaa
pop gs
o16 push word 0xbbbb
o16 pop gs

mov ebx, 0x12345678
mov ecx, 0x9ABCDEF0

hlt
