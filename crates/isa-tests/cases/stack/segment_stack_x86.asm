; Legacy segment-stack compatibility coverage in x86 mode.
; Covers:
;   pushw/pushd es/cs/ss/ds
;   popw/popd es/ss/ds
; Also verifies POP SS resumes execution through a fallthrough block break.

@guest_mode x86
@stack

[init.reg]
rdi = 0x10010000
rsp = 0x10001000
es = 0x1111
cs = 0x2222
ss = 0x3333
ds = 0x4444

[init.map]
0x10010000 = rw, 4096

[expect.reg]
rsp = 0x0000000010001000
es = 0x0000000000006666
cs = 0x0000000000002222
ss = 0x0000000000008888
ds = 0x000000000000aaaa
rbx = 0x0000000012345678
rcx = 0x000000009abcdef0

[expect.mem]
0x10010000 =
  44 44 33 33 22 22 11 11
  44 44 00 00 33 33 00 00 22 22 00 00 11 11 00 00

--------
o16 push es
o16 push cs
o16 push ss
o16 push ds
mov eax, [esp]
mov [edi + 0x00], eax
mov eax, [esp + 4]
mov [edi + 0x04], eax
add esp, 8

push es
push cs
push ss
push ds
mov eax, [esp]
mov [edi + 0x08], eax
mov eax, [esp + 4]
mov [edi + 0x0C], eax
mov eax, [esp + 8]
mov [edi + 0x10], eax
mov eax, [esp + 12]
mov [edi + 0x14], eax
add esp, 16

push dword 0x00005555
pop es
o16 push word 0x6666
o16 pop es

push dword 0x00007777
pop ss
mov ebx, 0x12345678

o16 push word 0x8888
o16 pop ss
mov ecx, 0x9ABCDEF0

push dword 0x00009999
pop ds
o16 push word 0xAAAA
o16 pop ds

hlt
