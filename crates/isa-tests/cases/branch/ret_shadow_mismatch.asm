; A RET whose guest target does not match the translated call shadow stack
; must discard the stale shadow state before using the indirect target cache.
; Repeating the mismatch used to advance the host shadow pointer through its
; sentinel page and eventually fault on the upper guard page.
;
; Covers: retnq shadow mismatch recovery.

[init.reg]
rsp = 0x10001000

[init.map]
0x10000000 = rw, 8192

[expect.reg]
rsp = 0x10001000
rcx = 0
rax = 0x1234

--------
    mov ecx, 300
.loop:
    lea rax, [rel .returned]
    push rax
    ret
.returned:
    dec ecx
    jnz .loop
    mov eax, 0x1234
    hlt
