; Test JCXZ in x86 mode.
; Covers both iced encodings:
;   - o16 jcxz rel8 -> jcxz_rel8_16
;   - jcxz rel8     -> jcxz_rel8_32
; Verifies taken/not-taken behavior, CX-only testing, ECX preservation, and
; flag preservation.

@guest_mode x86
@stack

[init.reg]
rip = 0x00001000
rdi = 0x10010000
rsp = 0x10001000
rflags = 0x202

[init.map]
0x10010000 = rw, 4096

[expect.mem]
0x10010000 = 01 00 00 00 00 00 AA AA 90 08 04 00 00 00 01 00 BB BB 45 00 05 00 00 00 00 00 CC CC 90 08 08 00 00 00 01 00 DD DD 45 00

--------
; o16 form: taken when CX == 0, flags preserved.
mov al, 0x7F
add al, 0x01
mov ecx, 0xAAAA0000
mov eax, 1
o16 jcxz .taken16
mov eax, 2
.taken16:
mov [edi + 0x00], eax
mov [edi + 0x04], ecx
pushfd
pop edx
and edx, 0x8D5
mov [edi + 0x08], dx

; o16 form: fall through when CX != 0, flags preserved.
mov al, 0x01
sub al, 0x01
stc
mov ecx, 0xBBBB0001
mov eax, 3
o16 jcxz .done16
mov eax, 4
.done16:
mov [edi + 0x0A], eax
mov [edi + 0x0E], ecx
pushfd
pop edx
and edx, 0x8D5
mov [edi + 0x12], dx

; default form: taken when CX == 0, flags preserved.
mov al, 0x7F
add al, 0x01
mov ecx, 0xCCCC0000
mov eax, 5
jcxz .taken32
mov eax, 6
.taken32:
mov [edi + 0x14], eax
mov [edi + 0x18], ecx
pushfd
pop edx
and edx, 0x8D5
mov [edi + 0x1C], dx

; default form: fall through when CX != 0, flags preserved.
mov al, 0x01
sub al, 0x01
stc
mov ecx, 0xDDDD0001
mov eax, 7
jcxz .done32
mov eax, 8
.done32:
mov [edi + 0x1E], eax
mov [edi + 0x22], ecx
pushfd
pop edx
and edx, 0x8D5
mov [edi + 0x26], dx

hlt
