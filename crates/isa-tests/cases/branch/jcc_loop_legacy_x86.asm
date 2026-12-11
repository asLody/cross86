; Test legacy Jcc/LOOP/JCXZ decode coverage in 32-bit guest mode.
; Executes a single 16-bit Jcc and keeps the full legacy matrix in dead code.

@guest_mode x86
@exit trap

--------
hlt

%macro JCC_PAIR 1
o16 %1 short %%s16
%%s16:
o16 %1 near %%n16
%%n16:
%1 short %%s32
%%s32:
%1 near %%n32
%%n32:
%endmacro

%macro LOOP_PAIR 1
o16 %1 %%o16_ecx
%%o16_ecx:
%1 %%o32_ecx
%%o32_ecx:
a16 o16 %1 %%o16_cx
%%o16_cx:
a16 %1 %%o32_cx
%%o32_cx:
%endmacro

JCC_PAIR jo
JCC_PAIR jno
JCC_PAIR jb
JCC_PAIR jae
JCC_PAIR je
JCC_PAIR jne
JCC_PAIR jbe
JCC_PAIR ja
JCC_PAIR js
JCC_PAIR jns
JCC_PAIR jp
JCC_PAIR jnp
JCC_PAIR jl
JCC_PAIR jge
JCC_PAIR jle
JCC_PAIR jg

LOOP_PAIR loop
LOOP_PAIR loope
LOOP_PAIR loopne
o16 jecxz .jecxz16_cov
.jecxz16_cov:
jecxz .jecxz32_cov
.jecxz32_cov:
o16 jcxz .jcxz16_cov
.jcxz16_cov:
jcxz .jcxz32_cov
.jcxz32_cov:
