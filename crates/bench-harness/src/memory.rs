#![cfg_attr(not(unix), allow(dead_code))]

/// Peak resident set size measured for the current process.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeakRss {
    pub kilobytes: u64,
    pub label: &'static str,
}

/// Peak RSS for the current process via `getrusage`.
#[cfg(unix)]
pub fn current_peak_rss() -> Option<PeakRss> {
    // SAFETY: libc_rusage is fully initialized by getrusage on success.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    if rc != 0 {
        return None;
    }
    let kb = ru_maxrss_kb(&usage);
    Some(PeakRss {
        kilobytes: kb,
        label: "measured",
    })
}

#[cfg(not(unix))]
pub fn current_peak_rss() -> Option<PeakRss> {
    None
}

#[cfg(target_os = "linux")]
fn ru_maxrss_kb(usage: &libc::rusage) -> u64 {
    usage.ru_maxrss as u64
}

#[cfg(target_os = "macos")]
fn ru_maxrss_kb(usage: &libc::rusage) -> u64 {
    (usage.ru_maxrss as u64) / 1024
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
fn ru_maxrss_kb(usage: &libc::rusage) -> u64 {
    usage.ru_maxrss as u64
}

#[cfg(unix)]
mod libc {
    #[repr(C)]
    pub struct rusage {
        pub ru_utime: timeval,
        pub ru_stime: timeval,
        pub ru_maxrss: RlimT,
        pub ru_ixrss: RlimT,
        pub ru_idrss: RlimT,
        pub ru_isrss: RlimT,
        pub ru_minflt: RlimT,
        pub ru_majflt: RlimT,
        pub ru_nswap: RlimT,
        pub ru_inblock: RlimT,
        pub ru_oublock: RlimT,
        pub ru_msgsnd: RlimT,
        pub ru_msgrcv: RlimT,
        pub ru_nsignals: RlimT,
        pub ru_nvcsw: RlimT,
        pub ru_nivcsw: RlimT,
    }

    #[repr(C)]
    pub struct timeval {
        pub tv_sec: i64,
        pub tv_usec: i64,
    }

    pub type RlimT = i64;

    extern "C" {
        pub fn getrusage(who: i32, usage: *mut rusage) -> i32;
    }

    pub const RUSAGE_SELF: i32 = 0;
}
