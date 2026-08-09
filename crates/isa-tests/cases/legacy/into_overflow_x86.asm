; Test INTO in x86 mode when OF=1.
; The instruction must trap with #OF.

@guest_mode x86

[init.reg]
rflags = 0xA02

[expect.fault]
signal = sigsegv
trap = of
si_code = kernel
error_code = 0
rip = 0

--------
into
