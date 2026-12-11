; Segment-selector moves preserve the visible selector. FS/GS writes terminate
; the block so the frontend can resolve the corresponding effective base.
;
; Covers: mov Sreg,r32 mov r32,Sreg

@guest_mode x86
@stack

[init.reg]
rip = 0x4000

[expect.reg]
rax = 0x63

--------
    mov eax, 0x63
    mov gs, eax
    mov eax, gs
    hlt
