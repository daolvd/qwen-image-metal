use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

pub const MAX_FOOTPRINT: u64 = 6_000_000_000;
pub const MAX_RSS: u64 = 6_000_000_000;
pub const MAX_POST_FREE: u64 = 200 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
pub struct Memory {
    pub footprint: u64,
    pub rss: u64,
    pub peak_footprint: u64,
    pub peak_rss: u64,
}

unsafe extern "C" {
    fn qwen_read_memory(out: *mut Memory) -> i32;
    fn qwen_release_heap();
}

pub fn snapshot() -> Result<Memory> {
    let mut memory = Memory::default();
    let status = unsafe { qwen_read_memory(&mut memory) };
    ensure!(status == 0, "Mach task_info failed ({status})");
    Ok(memory)
}

#[derive(Debug, Deserialize, Serialize)]
pub struct PhaseMemory {
    pub peak_footprint: u64,
    pub peak_rss: u64,
    pub post_free: u64,
    pub seconds: f64,
}

pub fn with_metal_pool<T>(
    phase: &str,
    run: impl FnOnce() -> Result<T>,
) -> Result<(T, PhaseMemory)> {
    let start = Instant::now();
    let before = snapshot()?;
    let (stop, signal) = mpsc::channel::<()>();
    let sampler = thread::spawn(move || -> Result<(u64, u64)> {
        let (mut footprint, mut rss) = (before.footprint, before.rss);
        loop {
            let sample = snapshot()?;
            footprint = footprint.max(sample.footprint);
            rss = rss.max(sample.rss);
            if signal.recv_timeout(Duration::from_millis(20))
                != Err(mpsc::RecvTimeoutError::Timeout)
            {
                return Ok((footprint, rss));
            }
        }
    });
    let result = objc2::rc::autoreleasepool(|_| run());
    unsafe { qwen_release_heap() }
    let after = snapshot();
    drop(stop);
    let (sampled_footprint, sampled_rss) = sampler
        .join()
        .map_err(|_| anyhow::anyhow!("memory sampler panicked"))??;
    let after = after?;
    let peak = PhaseMemory {
        peak_footprint: if after.peak_footprint > before.peak_footprint {
            sampled_footprint.max(after.peak_footprint)
        } else {
            sampled_footprint.max(after.footprint)
        },
        peak_rss: if after.peak_rss > before.peak_rss {
            sampled_rss.max(after.peak_rss)
        } else {
            sampled_rss.max(after.rss)
        },
        post_free: after.footprint,
        seconds: start.elapsed().as_secs_f64(),
    };
    eprintln!(
        "[MEM] {phase} peak footprint {} B | peak RSS {} B | post-free {} B | {:.3} s",
        peak.peak_footprint, peak.peak_rss, peak.post_free, peak.seconds
    );
    Ok((result?, peak))
}

pub fn bench() -> Result<()> {
    with_metal_pool("bench-mem", || {
        let mut pages = vec![0u8; 64 * 1024 * 1024];
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        for page in pages.chunks_mut(page_size) {
            page[0] = 1;
        }
        std::hint::black_box(&pages);
        let sample = snapshot()?;
        println!(
            "footprint={} rss={} peak_footprint={} peak_rss={}",
            sample.footprint, sample.rss, sample.peak_footprint, sample.peak_rss
        );
        Ok(())
    })?;
    Ok(())
}
