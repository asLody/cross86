use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::ffi::c_void;
use core::hint::spin_loop;
use core::mem::size_of;
use core::ptr::NonNull;
use core::str;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use runtime::context::{Gpr, GuestContext};

use runtime::frontend::GuestMode;

use crate::{LinuxHostEnvironment, LinuxProcess, abi, hostcalls};

const GDB_ENV_PREFIX: &[u8] = b"CROSS86_GDB=";
const GDB_ONCE_ENV_PREFIX: &[u8] = b"CROSS86_GDB_ONCE=";
const PACKET_LIMIT: usize = 0x4000;
const AF_INET: i32 = 2;
const SOCK_STREAM: i32 = 1;
const INADDR_ANY: u32 = 0;
const INADDR_LOOPBACK: u32 = 0x7f00_0001;
const SIGTRAP: u8 = 5;
const MSG_OOB: i32 = 0x1;
const DEBUG_READER_STACK_BYTES: usize = 64 * 1024;
const DEBUG_READER_GUARD_BYTES: usize = 4096;
const DEBUG_READER_POLL_MS: i32 = 50;
const DEBUG_READER_PARKED: u32 = 0;
const DEBUG_READER_ARMED: u32 = 1;
const DEBUG_READER_READING: u32 = 2;
const DEBUG_READER_SHUTDOWN: u32 = 3;
const DEBUG_READER_CLONE_FLAGS: usize = abi::CLONE_VM
    | abi::CLONE_FS
    | abi::CLONE_FILES
    | abi::CLONE_SIGHAND
    | abi::CLONE_SYSVSEM
    | abi::CLONE_THREAD;

const TARGET_XML: &str = r#"<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target>
  <architecture>i386:x86-64</architecture>
  <osabi>GNU/Linux</osabi>
  <feature name="org.gnu.gdb.i386.core">
    <flags id="i386_eflags" size="4">
      <field name="CF" start="0" end="0"/>
      <field name="PF" start="2" end="2"/>
      <field name="AF" start="4" end="4"/>
      <field name="ZF" start="6" end="6"/>
      <field name="SF" start="7" end="7"/>
      <field name="TF" start="8" end="8"/>
      <field name="IF" start="9" end="9"/>
      <field name="DF" start="10" end="10"/>
      <field name="OF" start="11" end="11"/>
      <field name="NT" start="14" end="14"/>
      <field name="RF" start="16" end="16"/>
      <field name="VM" start="17" end="17"/>
      <field name="AC" start="18" end="18"/>
      <field name="VIF" start="19" end="19"/>
      <field name="VIP" start="20" end="20"/>
      <field name="ID" start="21" end="21"/>
    </flags>
    <reg name="rax" bitsize="64" type="int64" regnum="0"/>
    <reg name="rbx" bitsize="64" type="int64"/>
    <reg name="rcx" bitsize="64" type="int64"/>
    <reg name="rdx" bitsize="64" type="int64"/>
    <reg name="rsi" bitsize="64" type="int64"/>
    <reg name="rdi" bitsize="64" type="int64"/>
    <reg name="rbp" bitsize="64" type="data_ptr"/>
    <reg name="rsp" bitsize="64" type="data_ptr"/>
    <reg name="r8" bitsize="64" type="int64"/>
    <reg name="r9" bitsize="64" type="int64"/>
    <reg name="r10" bitsize="64" type="int64"/>
    <reg name="r11" bitsize="64" type="int64"/>
    <reg name="r12" bitsize="64" type="int64"/>
    <reg name="r13" bitsize="64" type="int64"/>
    <reg name="r14" bitsize="64" type="int64"/>
    <reg name="r15" bitsize="64" type="int64"/>
    <reg name="rip" bitsize="64" type="code_ptr"/>
    <reg name="eflags" bitsize="32" type="i386_eflags"/>
    <reg name="cs" bitsize="32" type="int32"/>
    <reg name="ss" bitsize="32" type="int32"/>
    <reg name="ds" bitsize="32" type="int32"/>
    <reg name="es" bitsize="32" type="int32"/>
    <reg name="fs" bitsize="32" type="int32"/>
    <reg name="gs" bitsize="32" type="int32"/>
    <reg name="st0" bitsize="80" type="i387_ext"/>
    <reg name="st1" bitsize="80" type="i387_ext"/>
    <reg name="st2" bitsize="80" type="i387_ext"/>
    <reg name="st3" bitsize="80" type="i387_ext"/>
    <reg name="st4" bitsize="80" type="i387_ext"/>
    <reg name="st5" bitsize="80" type="i387_ext"/>
    <reg name="st6" bitsize="80" type="i387_ext"/>
    <reg name="st7" bitsize="80" type="i387_ext"/>
    <reg name="fctrl" bitsize="32" type="int" group="float"/>
    <reg name="fstat" bitsize="32" type="int" group="float"/>
    <reg name="ftag" bitsize="32" type="int" group="float"/>
    <reg name="fiseg" bitsize="32" type="int" group="float"/>
    <reg name="fioff" bitsize="32" type="int" group="float"/>
    <reg name="foseg" bitsize="32" type="int" group="float"/>
    <reg name="fooff" bitsize="32" type="int" group="float"/>
    <reg name="fop" bitsize="32" type="int" group="float"/>
  </feature>
  <feature name="org.gnu.gdb.i386.sse">
    <vector id="v4f" type="ieee_single" count="4"/>
    <vector id="v2d" type="ieee_double" count="2"/>
    <vector id="v16i8" type="int8" count="16"/>
    <vector id="v8i16" type="int16" count="8"/>
    <vector id="v4i32" type="int32" count="4"/>
    <vector id="v2i64" type="int64" count="2"/>
    <union id="vec128">
      <field name="v4_float" type="v4f"/>
      <field name="v2_double" type="v2d"/>
      <field name="v16_int8" type="v16i8"/>
      <field name="v8_int16" type="v8i16"/>
      <field name="v4_int32" type="v4i32"/>
      <field name="v2_int64" type="v2i64"/>
      <field name="uint128" type="uint128"/>
    </union>
    <flags id="i386_mxcsr" size="4">
      <field name="IE" start="0" end="0"/>
      <field name="DE" start="1" end="1"/>
      <field name="ZE" start="2" end="2"/>
      <field name="OE" start="3" end="3"/>
      <field name="UE" start="4" end="4"/>
      <field name="PE" start="5" end="5"/>
      <field name="DAZ" start="6" end="6"/>
      <field name="IM" start="7" end="7"/>
      <field name="DM" start="8" end="8"/>
      <field name="ZM" start="9" end="9"/>
      <field name="OM" start="10" end="10"/>
      <field name="UM" start="11" end="11"/>
      <field name="PM" start="12" end="12"/>
      <field name="FZ" start="15" end="15"/>
    </flags>
    <reg name="xmm0" bitsize="128" type="vec128" regnum="40"/>
    <reg name="xmm1" bitsize="128" type="vec128"/>
    <reg name="xmm2" bitsize="128" type="vec128"/>
    <reg name="xmm3" bitsize="128" type="vec128"/>
    <reg name="xmm4" bitsize="128" type="vec128"/>
    <reg name="xmm5" bitsize="128" type="vec128"/>
    <reg name="xmm6" bitsize="128" type="vec128"/>
    <reg name="xmm7" bitsize="128" type="vec128"/>
    <reg name="xmm8" bitsize="128" type="vec128"/>
    <reg name="xmm9" bitsize="128" type="vec128"/>
    <reg name="xmm10" bitsize="128" type="vec128"/>
    <reg name="xmm11" bitsize="128" type="vec128"/>
    <reg name="xmm12" bitsize="128" type="vec128"/>
    <reg name="xmm13" bitsize="128" type="vec128"/>
    <reg name="xmm14" bitsize="128" type="vec128"/>
    <reg name="xmm15" bitsize="128" type="vec128"/>
    <reg name="mxcsr" bitsize="32" type="i386_mxcsr" group="vector"/>
  </feature>
  <feature name="org.gnu.gdb.i386.linux">
    <reg name="orig_rax" bitsize="64" type="int" regnum="57"/>
  </feature>
</target>"#;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum DebuggerStop {
    Entry,
    Breakpoint,
    SingleStep,
    Signal(u8),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum DebuggerResume {
    Continue,
    Step,
    Detach,
    Kill,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct DebuggerLaunch {
    endpoint: Option<DebugEndpoint>,
    frontend_argv_len: usize,
}

impl DebuggerLaunch {
    pub(crate) fn from_environment(
        environment: &LinuxHostEnvironment,
        base_frontend_argv_len: usize,
    ) -> Self {
        let mut launch = Self {
            endpoint: endpoint_from_env(environment),
            frontend_argv_len: base_frontend_argv_len,
        };

        let argv = environment.argv();
        let mut index = base_frontend_argv_len;
        while index < argv.len() {
            match argv[index].as_slice() {
                b"--gdb" => {
                    let Some(value) = argv.get(index + 1) else {
                        break;
                    };
                    launch.endpoint = parse_endpoint(value);
                    index += 2;
                }
                arg if arg.starts_with(b"--gdb=") => {
                    launch.endpoint = parse_endpoint(&arg[b"--gdb=".len()..]);
                    index += 1;
                }
                b"--wait-for-debugger" => {
                    index += 1;
                }
                _ => break,
            }
        }
        launch.frontend_argv_len = index;
        launch
    }

    pub(crate) const fn frontend_argv_len(&self) -> usize {
        self.frontend_argv_len
    }

    pub(crate) const fn enabled(&self) -> bool {
        self.endpoint.is_some()
    }

    pub(crate) fn attach(self) -> Option<DebugSession> {
        let endpoint = self.endpoint?;
        match DebugSession::listen(endpoint) {
            Ok(session) => Some(session),
            Err(_) => None,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct DebugEndpoint {
    bind_addr: u32,
    port: u16,
}

pub(crate) struct DebugSession {
    fd: i32,
    no_ack: bool,
    interrupt_reader: Option<DebugInterruptReader>,
}

struct DebugInterruptReader {
    control: NonNull<DebugInterruptControl>,
    stack_base: *mut c_void,
    stack_len: usize,
}

struct DebugInterruptControl {
    fd: i32,
    state: AtomicU32,
    tid: AtomicU64,
    process: LinuxProcess,
}

impl DebugSession {
    fn listen(endpoint: DebugEndpoint) -> Result<Self, i32> {
        let listener = hostcalls::socket(AF_INET, SOCK_STREAM, 0)?;
        let addr = SockAddrIn::new(endpoint.bind_addr, endpoint.port);
        if let Err(errno) = hostcalls::bind(
            listener,
            (&addr as *const SockAddrIn).cast::<c_void>(),
            size_of::<SockAddrIn>() as u32,
        ) {
            hostcalls::close_quietly(listener);
            return Err(errno);
        }
        if let Err(errno) = hostcalls::listen(listener, 1) {
            hostcalls::close_quietly(listener);
            return Err(errno);
        }

        let fd = loop {
            match hostcalls::accept(listener, core::ptr::null_mut(), core::ptr::null_mut()) {
                Ok(fd) => break fd,
                Err(abi::EINTR) => continue,
                Err(errno) => {
                    hostcalls::close_quietly(listener);
                    return Err(errno);
                }
            }
        };
        hostcalls::close_quietly(listener);
        Ok(Self {
            fd,
            no_ack: false,
            interrupt_reader: None,
        })
    }

    pub(crate) fn stop(
        &mut self,
        process: &LinuxProcess,
        guest: &mut GuestContext,
        tid: u64,
        stop: DebuggerStop,
    ) -> DebuggerResume {
        self.disarm_interrupt_reader();
        let signal = match stop {
            DebuggerStop::Entry | DebuggerStop::Breakpoint | DebuggerStop::SingleStep => SIGTRAP,
            DebuggerStop::Signal(signal) => signal,
        };
        let mut pending_stop = if matches!(stop, DebuggerStop::Entry) {
            Some(signal)
        } else {
            self.send_packet(&stop_reply(signal));
            None
        };
        loop {
            let Some(packet) = self.read_packet() else {
                return DebuggerResume::Detach;
            };
            if !self.no_ack {
                let _ = hostcalls::write_all(self.fd, b"+");
            }
            match self.handle_packet(process, guest, tid, &packet, pending_stop.take()) {
                PacketAction::Reply(reply) => self.send_packet(&reply),
                PacketAction::SetNoAck => {
                    self.send_packet(b"OK");
                    self.no_ack = true;
                }
                PacketAction::Continue => {
                    self.arm_interrupt_reader(process, tid);
                    return DebuggerResume::Continue;
                }
                PacketAction::Step => {
                    self.arm_interrupt_reader(process, tid);
                    return DebuggerResume::Step;
                }
                PacketAction::Detach => {
                    self.send_packet(b"OK");
                    self.shutdown_interrupt_reader();
                    return DebuggerResume::Detach;
                }
                PacketAction::Kill => {
                    self.shutdown_interrupt_reader();
                    return DebuggerResume::Kill;
                }
            }
        }
    }

    fn arm_interrupt_reader(&mut self, process: &LinuxProcess, tid: u64) {
        if self.interrupt_reader.is_none() {
            match DebugInterruptReader::start(self.fd, process.clone()) {
                Ok(reader) => self.interrupt_reader = Some(reader),
                Err(_) => return,
            }
        }
        if let Some(reader) = &self.interrupt_reader {
            reader.arm(tid);
        }
    }

    fn disarm_interrupt_reader(&self) {
        if let Some(reader) = &self.interrupt_reader {
            reader.disarm();
        }
    }

    fn shutdown_interrupt_reader(&mut self) {
        if let Some(reader) = self.interrupt_reader.take() {
            reader.shutdown();
        }
    }

    fn handle_packet(
        &mut self,
        process: &LinuxProcess,
        guest: &mut GuestContext,
        tid: u64,
        packet: &[u8],
        pending_stop: Option<u8>,
    ) -> PacketAction {
        match packet {
            b"?" => PacketAction::Reply(stop_reply(pending_stop.unwrap_or(SIGTRAP))),
            b"g" => PacketAction::Reply(read_all_regs(guest)),
            b"D" => PacketAction::Detach,
            b"k" => PacketAction::Kill,
            packet if packet.first() == Some(&b'c') => {
                resume_at(guest, &packet[1..], PacketAction::Continue)
            }
            packet if packet.first() == Some(&b's') => {
                resume_at(guest, &packet[1..], PacketAction::Step)
            }
            packet if packet == b"vCont;s" || packet.starts_with(b"vCont;s:") => PacketAction::Step,
            packet
                if packet == b"vCont;c"
                    || packet.starts_with(b"vCont;c:")
                    || packet.starts_with(b"vCont;C") =>
            {
                PacketAction::Continue
            }
            packet if packet.starts_with(b"qSupported") => PacketAction::Reply(
                b"PacketSize=4000;QStartNoAckMode+;vContSupported+;qRcmd+;qXfer:features:read+;qXfer:auxv:read+;qXfer:threads:read+".to_vec(),
            ),
            b"QStartNoAckMode" => PacketAction::SetNoAck,
            b"vCont?" => PacketAction::Reply(b"vCont;c;C;s".to_vec()),
            b"qAttached" => PacketAction::Reply(b"1".to_vec()),
            b"qC" => PacketAction::Reply(thread_reply(b"QC", tid)),
            packet if packet.starts_with(b"qRcmd,") => {
                self.handle_monitor_command(process, guest, &packet[b"qRcmd,".len()..])
            }
            b"qfThreadInfo" => PacketAction::Reply(thread_list_reply(process)),
            b"qsThreadInfo" => PacketAction::Reply(b"l".to_vec()),
            b"qOffsets" => PacketAction::Reply(b"Text=0;Data=0;Bss=0".to_vec()),
            b"qHostInfo" => PacketAction::Reply(
                b"triple:x86_64-unknown-linux-gnu;endian:little;ptrsize:8;".to_vec(),
            ),
            b"qProcessInfo" => PacketAction::Reply(thread_reply(b"pid:", self_pid_for_debug(tid))),
            packet if packet.starts_with(b"H") => {
                PacketAction::Reply(select_thread(process, tid, packet))
            }
            packet if packet.starts_with(b"T") => PacketAction::Reply(thread_alive(process, packet)),
            packet if packet.starts_with(b"qThreadExtraInfo,") => {
                PacketAction::Reply(thread_extra_info(process, packet))
            }
            packet if packet.starts_with(b"p") => PacketAction::Reply(read_one_reg(guest, packet)),
            packet if packet.starts_with(b"P") => PacketAction::Reply(write_one_reg(guest, packet)),
            packet if packet.starts_with(b"m") => PacketAction::Reply(read_memory(process, packet)),
            packet if packet.starts_with(b"M") => {
                PacketAction::Reply(write_memory(process, packet))
            }
            packet if packet.starts_with(b"Z0,") => {
                PacketAction::Reply(set_breakpoint(process, packet))
            }
            packet if packet.starts_with(b"z0,") => {
                PacketAction::Reply(clear_breakpoint(process, packet))
            }
            packet if packet.starts_with(b"qXfer:features:read:target.xml:") => {
                PacketAction::Reply(read_target_xml(packet))
            }
            packet if packet.starts_with(b"qXfer:auxv:read::") => {
                PacketAction::Reply(read_auxv(process, packet))
            }
            packet if packet.starts_with(b"qXfer:threads:read::") => {
                PacketAction::Reply(read_threads(process, packet))
            }
            packet if packet.starts_with(b"qRegisterInfo") => {
                PacketAction::Reply(read_register_info(packet))
            }
            _ => PacketAction::Reply(Vec::new()),
        }
    }

    fn read_packet(&mut self) -> Option<Vec<u8>> {
        let mut byte = [0_u8; 1];
        loop {
            match read_byte(self.fd, &mut byte) {
                Ok(()) if byte[0] == b'$' => break,
                Ok(()) if byte[0] == 0x03 => return Some(b"?".to_vec()),
                Ok(()) => {}
                Err(_) => return None,
            }
        }

        let mut payload = Vec::new();
        loop {
            match read_byte(self.fd, &mut byte) {
                Ok(()) if byte[0] == b'#' => break,
                Ok(()) => {
                    if payload.len() >= PACKET_LIMIT {
                        return None;
                    }
                    payload.push(byte[0]);
                }
                Err(_) => return None,
            }
        }
        let mut checksum = [0_u8; 2];
        read_byte(self.fd, &mut checksum[..1]).ok()?;
        read_byte(self.fd, &mut checksum[1..]).ok()?;
        let observed = parse_hex_byte(checksum[0], checksum[1])?;
        let expected = payload
            .iter()
            .copied()
            .fold(0_u8, |sum, byte| sum.wrapping_add(byte));
        (observed == expected).then_some(payload)
    }

    fn send_packet(&self, payload: &[u8]) {
        let checksum = payload
            .iter()
            .copied()
            .fold(0_u8, |sum, byte| sum.wrapping_add(byte));
        let mut out = Vec::with_capacity(payload.len() + 4);
        out.push(b'$');
        out.extend_from_slice(payload);
        out.push(b'#');
        push_hex_byte(&mut out, checksum);
        let _ = hostcalls::write_all(self.fd, &out);
    }

    fn handle_monitor_command(
        &mut self,
        process: &LinuxProcess,
        guest: &GuestContext,
        encoded: &[u8],
    ) -> PacketAction {
        let Some(bytes) = parse_hex_bytes(encoded) else {
            return PacketAction::Reply(b"E22".to_vec());
        };
        let Ok(command) = str::from_utf8(&bytes) else {
            return PacketAction::Reply(b"E22".to_vec());
        };
        let reply = run_monitor_command(process, guest, command.trim());
        self.send_console_text(&reply);
        PacketAction::Reply(b"OK".to_vec())
    }

    fn send_console_text(&self, text: &str) {
        const CHUNK: usize = 512;
        for chunk in text.as_bytes().chunks(CHUNK) {
            let mut out = Vec::with_capacity(1 + chunk.len() * 2);
            out.push(b'O');
            push_hex_bytes(&mut out, chunk);
            self.send_packet(&out);
        }
    }
}

impl Drop for DebugSession {
    fn drop(&mut self) {
        self.shutdown_interrupt_reader();
        hostcalls::close_quietly(self.fd);
    }
}

impl DebugInterruptReader {
    fn start(fd: i32, process: LinuxProcess) -> Result<Self, i32> {
        let stack_len = DEBUG_READER_GUARD_BYTES + DEBUG_READER_STACK_BYTES;
        let stack_base = hostcalls::mmap(
            core::ptr::null_mut(),
            stack_len,
            abi::PROT_READ | abi::PROT_WRITE,
            abi::MAP_PRIVATE | abi::MAP_ANON,
            -1,
            0,
        )?;
        if let Err(errno) =
            hostcalls::mprotect(stack_base, DEBUG_READER_GUARD_BYTES, abi::PROT_NONE)
        {
            let _ = hostcalls::munmap(stack_base, stack_len);
            return Err(errno);
        }

        let control = Box::into_raw(Box::new(DebugInterruptControl {
            fd,
            state: AtomicU32::new(DEBUG_READER_PARKED),
            tid: AtomicU64::new(0),
            process,
        }));
        let stack_top = (stack_base as usize + stack_len) as *mut c_void;
        let spawn_result = unsafe {
            hostcalls::spawn_host_thread(
                DEBUG_READER_CLONE_FLAGS,
                stack_top,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                debug_interrupt_reader_entry,
                control.cast::<c_void>(),
            )
        };
        if let Err(errno) = spawn_result {
            unsafe {
                drop(Box::from_raw(control));
            }
            let _ = hostcalls::munmap(stack_base, stack_len);
            return Err(errno);
        }

        Ok(Self {
            control: NonNull::new(control).expect("debug interrupt control is non-null"),
            stack_base,
            stack_len,
        })
    }

    fn arm(&self, tid: u64) {
        let control = unsafe { self.control.as_ref() };
        control.tid.store(tid, Ordering::Release);
        control.state.store(DEBUG_READER_ARMED, Ordering::Release);
    }

    fn disarm(&self) {
        let control = unsafe { self.control.as_ref() };
        loop {
            match control.state.load(Ordering::Acquire) {
                DEBUG_READER_PARKED | DEBUG_READER_SHUTDOWN => {
                    control.tid.store(0, Ordering::Release);
                    return;
                }
                DEBUG_READER_ARMED => {
                    if control
                        .state
                        .compare_exchange(
                            DEBUG_READER_ARMED,
                            DEBUG_READER_PARKED,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        control.tid.store(0, Ordering::Release);
                        return;
                    }
                }
                DEBUG_READER_READING => spin_loop(),
                _ => return,
            }
        }
    }

    fn shutdown(self) {
        let control = unsafe { self.control.as_ref() };
        control
            .state
            .store(DEBUG_READER_SHUTDOWN, Ordering::Release);
        control.tid.store(0, Ordering::Release);
        // The low-level clone thread exits by itself on the next short poll.
        // Keep its tiny debug-only stack/control allocation alive until process
        // teardown; freeing it without a join would race the reader thread.
        let _ = self.stack_base;
        let _ = self.stack_len;
    }
}

unsafe extern "C" fn debug_interrupt_reader_entry(arg: *mut c_void) -> ! {
    let control = unsafe { &*arg.cast::<DebugInterruptControl>() };
    loop {
        match control.state.load(Ordering::Acquire) {
            DEBUG_READER_SHUTDOWN => hostcalls::exit_thread(0),
            DEBUG_READER_PARKED => {
                sleep_debug_reader();
            }
            DEBUG_READER_ARMED => {
                poll_debug_interrupt(control);
            }
            DEBUG_READER_READING => {
                spin_loop();
            }
            _ => hostcalls::exit_thread(0),
        }
    }
}

fn sleep_debug_reader() {
    let _ = hostcalls::poll(core::ptr::null_mut(), 0, DEBUG_READER_POLL_MS);
}

fn poll_debug_interrupt(control: &DebugInterruptControl) {
    let mut poll_fd = abi::HostPollFd {
        fd: control.fd,
        events: abi::POLLIN | abi::POLLPRI | abi::POLLERR | abi::POLLHUP | abi::POLLNVAL,
        revents: 0,
    };
    match hostcalls::poll(&mut poll_fd, 1, DEBUG_READER_POLL_MS) {
        Ok(ready) if ready > 0 => {}
        Ok(_) | Err(abi::EINTR) => return,
        Err(_) => {
            control
                .state
                .store(DEBUG_READER_SHUTDOWN, Ordering::Release);
            return;
        }
    }

    if control
        .state
        .compare_exchange(
            DEBUG_READER_ARMED,
            DEBUG_READER_READING,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_err()
    {
        return;
    }

    let byte = if (poll_fd.revents & abi::POLLPRI) != 0 {
        read_oob_byte(control.fd)
    } else {
        read_regular_byte(control.fd)
    };
    match byte {
        Ok(0x03) => {
            control.process.request_debug_interrupt();
            interrupt_guest(control);
            control.state.store(DEBUG_READER_PARKED, Ordering::Release);
        }
        Ok(_) => {
            control.state.store(DEBUG_READER_ARMED, Ordering::Release);
        }
        Err(_) => {
            control
                .state
                .store(DEBUG_READER_SHUTDOWN, Ordering::Release);
        }
    }
}

fn read_regular_byte(fd: i32) -> Result<u8, i32> {
    let mut byte = [0_u8; 1];
    read_byte(fd, &mut byte)?;
    Ok(byte[0])
}

fn read_oob_byte(fd: i32) -> Result<u8, i32> {
    let mut byte = [0_u8; 1];
    loop {
        match hostcalls::recvfrom(
            fd,
            byte.as_mut_ptr(),
            byte.len(),
            MSG_OOB,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ) {
            Ok(1) => return Ok(byte[0]),
            Ok(_) => return Err(abi::EIO),
            Err(abi::EINTR) => continue,
            Err(errno) => return Err(errno),
        }
    }
}

fn interrupt_guest(control: &DebugInterruptControl) {
    let tid = control.tid.load(Ordering::Acquire);
    if tid != 0 {
        let _ = hostcalls::tgkill(hostcalls::getpid(), tid, abi::SIGBUS);
    }
}

enum PacketAction {
    Reply(Vec<u8>),
    SetNoAck,
    Continue,
    Step,
    Detach,
    Kill,
}

#[repr(C)]
struct SockAddrIn {
    family: u16,
    port: u16,
    addr: u32,
    zero: [u8; 8],
}

impl SockAddrIn {
    const fn new(addr: u32, port: u16) -> Self {
        Self {
            family: AF_INET as u16,
            port: port.to_be(),
            addr: addr.to_be(),
            zero: [0; 8],
        }
    }
}

fn endpoint_from_env(environment: &LinuxHostEnvironment) -> Option<DebugEndpoint> {
    environment.envp().iter().find_map(|entry| {
        entry
            .strip_prefix(GDB_ENV_PREFIX)
            .or_else(|| entry.strip_prefix(GDB_ONCE_ENV_PREFIX))
            .and_then(parse_endpoint)
    })
}

fn parse_endpoint(value: &[u8]) -> Option<DebugEndpoint> {
    let Some(colon) = value.iter().rposition(|byte| *byte == b':') else {
        let port = parse_decimal_u16(value)?;
        return (port != 0).then_some(DebugEndpoint {
            bind_addr: INADDR_LOOPBACK,
            port,
        });
    };
    let (host, port) = value.split_at(colon);
    let addr = match host {
        b"" | b"127.0.0.1" | b"localhost" => INADDR_LOOPBACK,
        b"0.0.0.0" | b"*" => INADDR_ANY,
        _ => return None,
    };
    let port = parse_decimal_u16(port.strip_prefix(b":")?)?;
    (port != 0).then_some(DebugEndpoint {
        bind_addr: addr,
        port,
    })
}

fn parse_decimal_u16(bytes: &[u8]) -> Option<u16> {
    let mut value = 0_u32;
    for byte in bytes.iter().copied() {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(u32::from(byte - b'0'))?;
    }
    u16::try_from(value).ok()
}

fn read_byte(fd: i32, byte: &mut [u8]) -> Result<(), i32> {
    loop {
        match hostcalls::read(fd, byte) {
            Ok(1) => return Ok(()),
            Ok(_) => return Err(abi::EIO),
            Err(abi::EINTR) => continue,
            Err(errno) => return Err(errno),
        }
    }
}

fn stop_reply(signal: u8) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(b'S');
    push_hex_byte(&mut out, signal);
    out
}

fn resume_at(guest: &mut GuestContext, addr: &[u8], action: PacketAction) -> PacketAction {
    if addr.is_empty() {
        return action;
    }
    let Some(rip) = parse_hex_u64(addr) else {
        return PacketAction::Reply(b"E22".to_vec());
    };
    guest.rip = rip;
    action
}

fn thread_reply(prefix: &[u8], tid: u64) -> Vec<u8> {
    let mut out = prefix.to_vec();
    push_hex_u64(&mut out, tid);
    out
}

fn thread_list_reply(process: &LinuxProcess) -> Vec<u8> {
    let tids = process.thread_ids();
    if tids.is_empty() {
        return b"l".to_vec();
    }
    let mut out = Vec::new();
    out.push(b'm');
    for (index, tid) in tids.into_iter().enumerate() {
        if index != 0 {
            out.push(b',');
        }
        push_hex_u64(&mut out, tid);
    }
    out
}

fn select_thread(process: &LinuxProcess, current_tid: u64, packet: &[u8]) -> Vec<u8> {
    let Some(selection) = parse_thread_selection(packet.get(2..).unwrap_or_default()) else {
        return b"E22".to_vec();
    };
    match selection {
        ThreadSelection::Any => b"OK".to_vec(),
        ThreadSelection::Tid(tid) if tid == current_tid && process.has_thread(tid) => {
            b"OK".to_vec()
        }
        ThreadSelection::Tid(_) => b"E22".to_vec(),
    }
}

fn thread_alive(process: &LinuxProcess, packet: &[u8]) -> Vec<u8> {
    let Some(ThreadSelection::Tid(tid)) = parse_thread_selection(&packet[1..]) else {
        return b"E22".to_vec();
    };
    if process.has_thread(tid) {
        b"OK".to_vec()
    } else {
        b"E22".to_vec()
    }
}

fn thread_extra_info(process: &LinuxProcess, packet: &[u8]) -> Vec<u8> {
    let Some(ThreadSelection::Tid(tid)) =
        parse_thread_selection(&packet[b"qThreadExtraInfo,".len()..])
    else {
        return b"E22".to_vec();
    };
    if !process.has_thread(tid) {
        return b"E22".to_vec();
    }
    let text = format!("cross86 thread {tid}");
    let mut out = Vec::with_capacity(text.len() * 2);
    push_hex_bytes(&mut out, text.as_bytes());
    out
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ThreadSelection {
    Any,
    Tid(u64),
}

fn parse_thread_selection(bytes: &[u8]) -> Option<ThreadSelection> {
    match bytes {
        b"" | b"0" | b"-1" => Some(ThreadSelection::Any),
        [b'p', rest @ ..] | [b'P', rest @ ..] => {
            let dot = rest.iter().position(|byte| *byte == b'.')?;
            let tid = parse_hex_u64(&rest[dot + 1..])?;
            Some(ThreadSelection::Tid(tid))
        }
        _ => parse_hex_u64(bytes).map(ThreadSelection::Tid),
    }
}

fn self_pid_for_debug(fallback: u64) -> u64 {
    let pid = hostcalls::getpid();
    if pid == 0 { fallback } else { pid }
}

fn read_all_regs(guest: &GuestContext) -> Vec<u8> {
    let mut out = Vec::new();
    for index in GDB_REGS {
        append_reg_hex(&mut out, guest, index);
    }
    out
}

fn read_one_reg(guest: &GuestContext, packet: &[u8]) -> Vec<u8> {
    let Some(index) = parse_hex_usize(&packet[1..]) else {
        return b"E22".to_vec();
    };
    if !reg_index_valid(index) {
        return b"xxxxxxxx".to_vec();
    }
    let mut out = Vec::new();
    append_reg_hex(&mut out, guest, index);
    out
}

fn write_one_reg(guest: &mut GuestContext, packet: &[u8]) -> Vec<u8> {
    let Some(eq) = packet.iter().position(|byte| *byte == b'=') else {
        return b"E22".to_vec();
    };
    let Some(index) = parse_hex_usize(&packet[1..eq]) else {
        return b"E22".to_vec();
    };
    if !reg_index_valid(index) {
        return b"E22".to_vec();
    }
    let Some(value) = parse_le_hex_u64(&packet[eq + 1..]) else {
        return b"E22".to_vec();
    };
    write_reg_value(guest, index, value);
    b"OK".to_vec()
}

fn read_memory(process: &LinuxProcess, packet: &[u8]) -> Vec<u8> {
    let Some((addr, len)) = parse_addr_len(&packet[1..]) else {
        return b"E22".to_vec();
    };
    if len > PACKET_LIMIT / 2 {
        return b"E22".to_vec();
    }
    let mut bytes = alloc::vec![0_u8; len];
    if process.read_memory(addr, &mut bytes).is_err() {
        return b"E14".to_vec();
    }
    let mut out = Vec::with_capacity(len * 2);
    for byte in bytes {
        push_hex_byte(&mut out, byte);
    }
    out
}

fn write_memory(process: &LinuxProcess, packet: &[u8]) -> Vec<u8> {
    let Some(colon) = packet.iter().position(|byte| *byte == b':') else {
        return b"E22".to_vec();
    };
    let Some((addr, len)) = parse_addr_len(&packet[1..colon]) else {
        return b"E22".to_vec();
    };
    let data = &packet[colon + 1..];
    if data.len() != len * 2 {
        return b"E22".to_vec();
    }
    let Some(bytes) = parse_hex_bytes(data) else {
        return b"E22".to_vec();
    };
    if process.write_memory(addr, &bytes).is_err() {
        return b"E14".to_vec();
    }
    b"OK".to_vec()
}

fn set_breakpoint(process: &LinuxProcess, packet: &[u8]) -> Vec<u8> {
    let Some((addr, _kind)) = parse_breakpoint(packet) else {
        return b"E22".to_vec();
    };
    process.set_debug_breakpoint(addr);
    b"OK".to_vec()
}

fn clear_breakpoint(process: &LinuxProcess, packet: &[u8]) -> Vec<u8> {
    let Some((addr, _kind)) = parse_breakpoint(packet) else {
        return b"E22".to_vec();
    };
    process.clear_debug_breakpoint(addr);
    b"OK".to_vec()
}

fn parse_breakpoint(packet: &[u8]) -> Option<(u64, usize)> {
    let mut fields = packet.split(|byte| *byte == b',');
    fields.next()?;
    let addr = parse_hex_u64(fields.next()?)?;
    let kind = parse_hex_usize(fields.next()?)?;
    Some((addr, kind))
}

fn read_target_xml(packet: &[u8]) -> Vec<u8> {
    let Some(range) = xfer_range(packet, b"qXfer:features:read:target.xml:") else {
        return b"E22".to_vec();
    };
    read_xfer_slice(TARGET_XML.as_bytes(), range)
}

fn read_auxv(process: &LinuxProcess, packet: &[u8]) -> Vec<u8> {
    let Some(range) = xfer_range(packet, b"qXfer:auxv:read::") else {
        return b"E22".to_vec();
    };
    let mut bytes = Vec::new();
    let word_size = match process.guest_mode() {
        GuestMode::X86 => 4,
        GuestMode::X86_64 => 8,
    };
    for entry in process.initial_auxv() {
        push_guest_word(&mut bytes, entry.key, word_size);
        push_guest_word(&mut bytes, entry.value, word_size);
    }
    push_guest_word(&mut bytes, 0, word_size);
    push_guest_word(&mut bytes, 0, word_size);
    read_xfer_slice(&bytes, range)
}

fn read_threads(process: &LinuxProcess, packet: &[u8]) -> Vec<u8> {
    let Some(range) = xfer_range(packet, b"qXfer:threads:read::") else {
        return b"E22".to_vec();
    };
    let tids = process.thread_ids();
    let mut xml = Vec::new();
    xml.extend_from_slice(b"<threads>\n");
    for tid in tids {
        xml.extend_from_slice(format!("<thread id=\"{tid:x}\"/>\n").as_bytes());
    }
    xml.extend_from_slice(b"</threads>\n");
    read_xfer_slice(&xml, range)
}

fn run_monitor_command(process: &LinuxProcess, guest: &GuestContext, command: &str) -> String {
    let mut parts = command.split_whitespace();
    match parts.next().unwrap_or_default() {
        "" | "help" => monitor_help(),
        "cmdline" => monitor_cmdline(process),
        "modules" => monitor_modules(process, parts.next()),
        "wine-break" | "wbreak" => monitor_wine_break(process, parts),
        "where" => monitor_where(process, parts.next()),
        "breaks" => monitor_breaks(process),
        "regs" => monitor_regs(guest),
        other => format!("unknown monitor command '{other}'\n{}", monitor_help()),
    }
}

fn monitor_help() -> String {
    concat!(
        "cross86 monitor commands:\n",
        "  cmdline                       print the current guest argv\n",
        "  modules [filter]              list named guest mappings\n",
        "  wine-break <module>+<rva>     set a breakpoint at Wine PE module RVA\n",
        "  wine-break <module> <rva>     same, with separated arguments\n",
        "  where <addr>                  resolve a guest address to mapping+offset\n",
        "  breaks                        list cross86 guest breakpoints\n",
        "  regs                          print core guest registers\n",
    )
    .to_string()
}

fn monitor_cmdline(process: &LinuxProcess) -> String {
    let argv = process.cmdline();
    if argv.is_empty() {
        return "empty cmdline\n".to_string();
    }
    let mut out = String::new();
    for (index, arg) in argv.iter().enumerate() {
        out.push_str(format!("{index}: {}\n", String::from_utf8_lossy(arg)).as_str());
    }
    out
}

fn monitor_modules(process: &LinuxProcess, filter: Option<&str>) -> String {
    const LIMIT: usize = 120;
    let mut out = String::new();
    let filter = filter.unwrap_or_default();
    let mut shown = 0_usize;
    for region in process.regions() {
        let Some(name) = region.name.as_deref() else {
            continue;
        };
        if !filter.is_empty() && !ascii_contains(name, filter) {
            continue;
        }
        if filter.is_empty() && shown >= LIMIT {
            out.push_str("... pass a filter to narrow the module list\n");
            break;
        }
        out.push_str(
            format!(
                "{:#018x}-{:#018x} off={:#x} perms={:?} {}\n",
                region.guest_start, region.guest_end, region.file_offset, region.perms, name
            )
            .as_str(),
        );
        shown += 1;
    }
    if shown == 0 {
        out.push_str("no matching named mappings\n");
    }
    out
}

fn monitor_wine_break<'a>(
    process: &LinuxProcess,
    mut parts: impl Iterator<Item = &'a str>,
) -> String {
    let Some(first) = parts.next() else {
        return "usage: monitor wine-break <module>+<rva>\n".to_string();
    };
    let (module, rva_text) = if let Some((module, rva)) = split_module_rva(first) {
        (module, rva)
    } else {
        let Some(rva) = parts.next() else {
            return "usage: monitor wine-break <module> <rva>\n".to_string();
        };
        (first, rva)
    };
    let Some(rva) = parse_number(rva_text) else {
        return format!("invalid RVA '{rva_text}'\n");
    };
    if let Some(resolved) = process.resolve_module_rva(module, rva) {
        process.set_debug_breakpoint(resolved.addr);
        return format!(
            "breakpoint set: {}+{:#x} => {:#x} ({} base {:#x}, {} mappings)\n",
            module, rva, resolved.addr, resolved.name, resolved.base, resolved.mapping_count
        );
    }
    process.set_pending_module_breakpoint(module.to_string(), rva);
    format!("pending breakpoint set: {}+{:#x}\n", module, rva)
}

fn monitor_where(process: &LinuxProcess, addr: Option<&str>) -> String {
    let Some(addr_text) = addr else {
        return "usage: monitor where <addr>\n".to_string();
    };
    let Some(addr) = parse_number(addr_text) else {
        return format!("invalid address '{addr_text}'\n");
    };
    for region in process.regions() {
        if addr < region.guest_start || addr >= region.guest_end {
            continue;
        }
        let name = region.name.as_deref().unwrap_or("<anonymous>");
        return format!(
            "{:#x} => {}+{:#x} mapping {:#x}-{:#x} file_off={:#x} perms={:?}\n",
            addr,
            name,
            addr - region.guest_start + region.file_offset,
            region.guest_start,
            region.guest_end,
            region.file_offset,
            region.perms
        );
    }
    format!("{addr:#x} is not mapped\n")
}

fn monitor_breaks(process: &LinuxProcess) -> String {
    let mut breakpoints = process.debug_breakpoints();
    breakpoints.sort_unstable();
    let mut pending = process.pending_module_breakpoints();
    pending.sort_unstable();
    if breakpoints.is_empty() && pending.is_empty() {
        return "no cross86 guest breakpoints\n".to_string();
    }
    let mut out = String::new();
    for addr in breakpoints {
        out.push_str(format!("{addr:#x}\n").as_str());
    }
    for breakpoint in pending {
        out.push_str(format!("pending {}+{:#x}\n", breakpoint.module, breakpoint.rva).as_str());
    }
    out
}

fn monitor_regs(guest: &GuestContext) -> String {
    format!(
        concat!(
            "rip={:#x} rsp={:#x} rbp={:#x} rax={:#x} rbx={:#x}\n",
            "rcx={:#x} rdx={:#x} rsi={:#x} rdi={:#x}\n",
            "r8={:#x} r9={:#x} r10={:#x} r11={:#x}\n",
            "r12={:#x} r13={:#x} r14={:#x} r15={:#x} rflags={:#x}\n"
        ),
        guest.rip,
        guest.gpr[Gpr::Rsp.index()],
        guest.gpr[Gpr::Rbp.index()],
        guest.gpr[Gpr::Rax.index()],
        guest.gpr[Gpr::Rbx.index()],
        guest.gpr[Gpr::Rcx.index()],
        guest.gpr[Gpr::Rdx.index()],
        guest.gpr[Gpr::Rsi.index()],
        guest.gpr[Gpr::Rdi.index()],
        guest.gpr[Gpr::R8.index()],
        guest.gpr[Gpr::R9.index()],
        guest.gpr[Gpr::R10.index()],
        guest.gpr[Gpr::R11.index()],
        guest.gpr[Gpr::R12.index()],
        guest.gpr[Gpr::R13.index()],
        guest.gpr[Gpr::R14.index()],
        guest.gpr[Gpr::R15.index()],
        guest.reconstruct_rflags(),
    )
}

fn ascii_contains(haystack: &str, needle: &str) -> bool {
    haystack
        .to_ascii_lowercase()
        .contains(needle.to_ascii_lowercase().as_str())
}

fn split_module_rva(value: &str) -> Option<(&str, &str)> {
    let split = value.rfind(['+', '!'])?;
    let (module, rest) = value.split_at(split);
    let rva = rest.get(1..)?;
    (!module.is_empty() && !rva.is_empty()).then_some((module, rva))
}

fn parse_number(value: &str) -> Option<u64> {
    let value = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
        .unwrap_or(value);
    parse_hex_u64(value.as_bytes())
}

fn xfer_range(packet: &[u8], prefix: &[u8]) -> Option<(usize, usize)> {
    let (offset, len) = parse_addr_len(packet.strip_prefix(prefix)?)?;
    Some((usize::try_from(offset).ok()?, len))
}

fn read_xfer_slice(bytes: &[u8], (offset, len): (usize, usize)) -> Vec<u8> {
    if offset >= bytes.len() {
        return b"l".to_vec();
    }
    let end = offset.saturating_add(len).min(bytes.len());
    let mut out = Vec::with_capacity(end - offset + 1);
    out.push(if end == bytes.len() { b'l' } else { b'm' });
    out.extend_from_slice(&bytes[offset..end]);
    out
}

fn push_guest_word(out: &mut Vec<u8>, value: u64, word_size: usize) {
    match word_size {
        4 => out.extend_from_slice(&(value as u32).to_le_bytes()),
        _ => out.extend_from_slice(&value.to_le_bytes()),
    }
}

fn read_register_info(packet: &[u8]) -> Vec<u8> {
    let Some(index) = parse_decimal_usize(&packet[b"qRegisterInfo".len()..]) else {
        return b"E22".to_vec();
    };
    register_info(index).unwrap_or_else(|| b"E45".to_vec())
}

const ST0_REG: usize = 24;
const FCTRL_REG: usize = 32;
const XMM0_REG: usize = 40;
const MXCSR_REG: usize = 56;
const ORIG_RAX_REG: usize = 57;
const GDB_REGS: core::ops::Range<usize> = 0..58;

fn reg_index_valid(index: usize) -> bool {
    GDB_REGS.contains(&index)
}

fn append_reg_hex(out: &mut Vec<u8>, guest: &GuestContext, index: usize) {
    if (ST0_REG..FCTRL_REG).contains(&index) {
        push_x87_ext80(out, guest, index - ST0_REG);
        return;
    }
    if (XMM0_REG..MXCSR_REG).contains(&index) {
        push_hex_bytes(out, &guest.xmm[index - XMM0_REG]);
        return;
    }
    match reg_value(guest, index) {
        RegValue::U64(value) => push_le_hex_u64(out, value),
        RegValue::U32(value) => push_le_hex_u32(out, value),
    }
}

fn reg_value(guest: &GuestContext, index: usize) -> RegValue {
    match index {
        0 => RegValue::U64(guest.gpr[Gpr::Rax.index()]),
        1 => RegValue::U64(guest.gpr[Gpr::Rbx.index()]),
        2 => RegValue::U64(guest.gpr[Gpr::Rcx.index()]),
        3 => RegValue::U64(guest.gpr[Gpr::Rdx.index()]),
        4 => RegValue::U64(guest.gpr[Gpr::Rsi.index()]),
        5 => RegValue::U64(guest.gpr[Gpr::Rdi.index()]),
        6 => RegValue::U64(guest.gpr[Gpr::Rbp.index()]),
        7 => RegValue::U64(guest.gpr[Gpr::Rsp.index()]),
        8 => RegValue::U64(guest.gpr[Gpr::R8.index()]),
        9 => RegValue::U64(guest.gpr[Gpr::R9.index()]),
        10 => RegValue::U64(guest.gpr[Gpr::R10.index()]),
        11 => RegValue::U64(guest.gpr[Gpr::R11.index()]),
        12 => RegValue::U64(guest.gpr[Gpr::R12.index()]),
        13 => RegValue::U64(guest.gpr[Gpr::R13.index()]),
        14 => RegValue::U64(guest.gpr[Gpr::R14.index()]),
        15 => RegValue::U64(guest.gpr[Gpr::R15.index()]),
        16 => RegValue::U64(guest.rip),
        17 => RegValue::U32(guest.reconstruct_rflags() as u32),
        18 => RegValue::U32(u32::from(guest.cs)),
        19 => RegValue::U32(u32::from(guest.ss)),
        20 => RegValue::U32(u32::from(guest.ds)),
        21 => RegValue::U32(u32::from(guest.es)),
        22 => RegValue::U32(u32::from(guest.fs)),
        23 => RegValue::U32(u32::from(guest.gs)),
        32 => RegValue::U32(u32::from(guest.fp_control)),
        33 => RegValue::U32(u32::from(guest.fp_status)),
        34 => RegValue::U32(u32::from(guest.x87_tag_abridged)),
        35 | 36 | 37 | 38 | 39 => RegValue::U32(0),
        56 => RegValue::U32(guest.mxcsr),
        57 => RegValue::U64(u64::MAX),
        _ => RegValue::U32(0),
    }
}

fn write_reg_value(guest: &mut GuestContext, index: usize, value: u64) {
    match index {
        0 => guest.gpr[Gpr::Rax.index()] = value,
        1 => guest.gpr[Gpr::Rbx.index()] = value,
        2 => guest.gpr[Gpr::Rcx.index()] = value,
        3 => guest.gpr[Gpr::Rdx.index()] = value,
        4 => guest.gpr[Gpr::Rsi.index()] = value,
        5 => guest.gpr[Gpr::Rdi.index()] = value,
        6 => guest.gpr[Gpr::Rbp.index()] = value,
        7 => guest.gpr[Gpr::Rsp.index()] = value,
        8 => guest.gpr[Gpr::R8.index()] = value,
        9 => guest.gpr[Gpr::R9.index()] = value,
        10 => guest.gpr[Gpr::R10.index()] = value,
        11 => guest.gpr[Gpr::R11.index()] = value,
        12 => guest.gpr[Gpr::R12.index()] = value,
        13 => guest.gpr[Gpr::R13.index()] = value,
        14 => guest.gpr[Gpr::R14.index()] = value,
        15 => guest.gpr[Gpr::R15.index()] = value,
        16 => guest.rip = value,
        17 => guest.set_rflags(value),
        18 => guest.cs = value as u16,
        19 => guest.ss = value as u16,
        20 => guest.ds = value as u16,
        21 => guest.es = value as u16,
        22 => guest.fs = value as u16,
        23 => guest.gs = value as u16,
        32 => guest.fp_control = value as u16,
        33 => guest.fp_status = value as u16,
        34 => guest.x87_tag_abridged = value as u8,
        56 => guest.set_mxcsr(value as u32),
        _ => {}
    }
}

fn push_x87_ext80(out: &mut Vec<u8>, guest: &GuestContext, logical_slot: usize) {
    let slot = (usize::from(guest.x87_top) + logical_slot) & 7;
    if (guest.x87_precise_valid & (1 << slot)) == 0 {
        push_zero_bytes(out, 10);
        return;
    }
    push_le_hex_u64(out, guest.x87_precise_signif[slot]);
    push_le_hex_u16(out, guest.x87_precise_signexp[slot]);
}

enum RegValue {
    U64(u64),
    U32(u32),
}

fn register_info(index: usize) -> Option<Vec<u8>> {
    const REGS: [&str; 24] = [
        "name:rax;bitsize:64;offset:0;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:rbx;bitsize:64;offset:8;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:rcx;bitsize:64;offset:16;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:rdx;bitsize:64;offset:24;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:rsi;bitsize:64;offset:32;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:rdi;bitsize:64;offset:40;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:rbp;bitsize:64;offset:48;encoding:uint;format:hex;set:General Purpose Registers;generic:fp;",
        "name:rsp;bitsize:64;offset:56;encoding:uint;format:hex;set:General Purpose Registers;generic:sp;",
        "name:r8;bitsize:64;offset:64;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:r9;bitsize:64;offset:72;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:r10;bitsize:64;offset:80;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:r11;bitsize:64;offset:88;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:r12;bitsize:64;offset:96;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:r13;bitsize:64;offset:104;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:r14;bitsize:64;offset:112;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:r15;bitsize:64;offset:120;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:rip;bitsize:64;offset:128;encoding:uint;format:hex;set:General Purpose Registers;generic:pc;",
        "name:eflags;bitsize:32;offset:136;encoding:uint;format:hex;set:General Purpose Registers;generic:flags;",
        "name:cs;bitsize:32;offset:140;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:ss;bitsize:32;offset:144;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:ds;bitsize:32;offset:148;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:es;bitsize:32;offset:152;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:fs;bitsize:32;offset:156;encoding:uint;format:hex;set:General Purpose Registers;",
        "name:gs;bitsize:32;offset:160;encoding:uint;format:hex;set:General Purpose Registers;",
    ];
    if let Some(info) = REGS.get(index) {
        return Some(info.as_bytes().to_vec());
    }
    if (ST0_REG..FCTRL_REG).contains(&index) {
        return Some(
            format!(
                "name:st{};bitsize:80;offset:{};encoding:uint;format:hex;set:Float Registers;",
                index - ST0_REG,
                register_offset(index)?
            )
            .into_bytes(),
        );
    }
    if (FCTRL_REG..XMM0_REG).contains(&index) {
        const NAMES: [&str; 8] = [
            "fctrl", "fstat", "ftag", "fiseg", "fioff", "foseg", "fooff", "fop",
        ];
        return Some(
            format!(
                "name:{};bitsize:32;offset:{};encoding:uint;format:hex;set:Float Registers;",
                NAMES[index - FCTRL_REG],
                register_offset(index)?
            )
            .into_bytes(),
        );
    }
    if (XMM0_REG..MXCSR_REG).contains(&index) {
        return Some(
            format!(
                "name:xmm{};bitsize:128;offset:{};encoding:vector;format:vector-uint8;set:Vector Registers;",
                index - XMM0_REG,
                register_offset(index)?
            )
            .into_bytes(),
        );
    }
    match index {
        MXCSR_REG => Some(
            format!(
                "name:mxcsr;bitsize:32;offset:{};encoding:uint;format:hex;set:Vector Registers;",
                register_offset(index)?
            )
            .into_bytes(),
        ),
        ORIG_RAX_REG => Some(
            format!(
                "name:orig_rax;bitsize:64;offset:{};encoding:uint;format:hex;set:General Purpose Registers;",
                register_offset(index)?
            )
            .into_bytes(),
        ),
        _ => None,
    }
}

fn register_offset(index: usize) -> Option<usize> {
    match index {
        0..=15 => Some(index * 8),
        16 => Some(128),
        17 => Some(136),
        18..=23 => Some(140 + (index - 18) * 4),
        24..=31 => Some(164 + (index - 24) * 10),
        32..=39 => Some(244 + (index - 32) * 4),
        40..=55 => Some(276 + (index - 40) * 16),
        56 => Some(532),
        57 => Some(536),
        _ => None,
    }
}

fn parse_addr_len(bytes: &[u8]) -> Option<(u64, usize)> {
    let comma = bytes.iter().position(|byte| *byte == b',')?;
    let addr = parse_hex_u64(&bytes[..comma])?;
    let len = parse_hex_usize(&bytes[comma + 1..])?;
    Some((addr, len))
}

fn parse_hex_u64(bytes: &[u8]) -> Option<u64> {
    let mut value = 0_u64;
    for byte in bytes.iter().copied() {
        value = value
            .checked_mul(16)?
            .checked_add(hex_value(byte)? as u64)?;
    }
    Some(value)
}

fn parse_hex_usize(bytes: &[u8]) -> Option<usize> {
    usize::try_from(parse_hex_u64(bytes)?).ok()
}

fn parse_decimal_usize(bytes: &[u8]) -> Option<usize> {
    let mut value = 0_usize;
    for byte in bytes.iter().copied() {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value
            .checked_mul(10)?
            .checked_add(usize::from(byte - b'0'))?;
    }
    Some(value)
}

fn parse_le_hex_u64(bytes: &[u8]) -> Option<u64> {
    let parsed = parse_hex_bytes(bytes)?;
    let mut value = 0_u64;
    for (index, byte) in parsed.into_iter().take(8).enumerate() {
        value |= u64::from(byte) << (index * 8);
    }
    Some(value)
}

fn parse_hex_bytes(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        out.push(parse_hex_byte(pair[0], pair[1])?);
    }
    Some(out)
}

fn parse_hex_byte(hi: u8, lo: u8) -> Option<u8> {
    Some((hex_value(hi)? << 4) | hex_value(lo)?)
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn push_le_hex_u64(out: &mut Vec<u8>, value: u64) {
    for byte in value.to_le_bytes() {
        push_hex_byte(out, byte);
    }
}

fn push_le_hex_u32(out: &mut Vec<u8>, value: u32) {
    for byte in value.to_le_bytes() {
        push_hex_byte(out, byte);
    }
}

fn push_le_hex_u16(out: &mut Vec<u8>, value: u16) {
    for byte in value.to_le_bytes() {
        push_hex_byte(out, byte);
    }
}

fn push_hex_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    for byte in bytes {
        push_hex_byte(out, *byte);
    }
}

fn push_zero_bytes(out: &mut Vec<u8>, count: usize) {
    for _ in 0..count {
        out.extend_from_slice(b"00");
    }
}

fn push_hex_u64(out: &mut Vec<u8>, value: u64) {
    if value == 0 {
        out.push(b'0');
        return;
    }
    let mut started = false;
    for shift in (0..16).rev() {
        let nibble = ((value >> (shift * 4)) & 0xf) as u8;
        if nibble != 0 || started {
            started = true;
            out.push(hex_digit(nibble));
        }
    }
}

fn push_hex_byte(out: &mut Vec<u8>, value: u8) {
    out.push(hex_digit(value >> 4));
    out.push(hex_digit(value & 0xf));
}

fn hex_digit(value: u8) -> u8 {
    match value {
        0..=9 => b'0' + value,
        _ => b'a' + (value - 10),
    }
}
